"""Chapter 34: compare a continuous run with a checkpointed run."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from src.numpy_gpt.train import read_config
from src.torch_gpt.train import fit


# region state_compare
def require_equal(a, b, path):
    """Compare loaded values and report the path of the first difference."""
    if type(a) is type(b):
        if isinstance(a, torch.Tensor):
            if a.dtype == b.dtype and torch.equal(a, b):
                return
        elif isinstance(a, dict) and a.keys() == b.keys():
            for key, value in a.items():
                require_equal(value, b[key], f"{path}.{key}")
            return
        elif isinstance(a, (list, tuple)) and len(a) == len(b):
            for index, (left, right) in enumerate(zip(a, b)):
                require_equal(left, right, f"{path}[{index}]")
            return
        elif not isinstance(a, (dict, list, tuple)) and a == b:
            return
    raise ValueError(f"Checkpoint or log differs at {path}")
# endregion state_compare


# region resume_experiment
def experiment(config_path="configs/larger.json", split_step=150, final_step=180, *, generate=True):
    if not 0 < split_step < final_step:
        raise ValueError("Require 0 < split step < final step")
    config = read_config(config_path, final_step)
    # Include the split boundary in the continuous validation logs even for a short run.
    if split_step % config.log_every:
        config = replace(config, log_every=split_step)

    def run(config, path, *, resume=False):
        rows = []
        start = perf_counter()
        fit(config, path, sdpa=True, resume=resume, report=lambda line: rows.append(json.loads(line)))
        return rows, perf_counter() - start

    def load(path):
        return torch.load(path, weights_only=True, map_location="cpu")

    with TemporaryDirectory(prefix="torch-resume-lab-") as directory:
        continuous = Path(directory) / "continuous.pt"
        split = Path(directory) / "split.pt"
        full_rows, full_time = run(config, continuous)
        before_rows, first_time = run(replace(config, steps=split_step), split)
        boundary = load(split)
        if boundary["step"] != split_step:
            raise ValueError("Checkpoint step does not match the split boundary")
        rng = np.random.default_rng()
        rng.bit_generator.state = json.loads(boundary["rng"])
        next_indices = rng.integers(len(config.corpus().train), size=config.batch_size).tolist()
        after_rows, resumed_time = run(config, split, resume=True)

        # The first line after resume re-evaluates the checkpoint before any update.
        require_equal(before_rows[-1], after_rows[0], "resume.first_validation")
        split_rows = before_rows + after_rows[1:]
        require_equal(full_rows, split_rows, "training_logs")
        full_state, split_state = load(continuous), load(split)
        require_equal(full_state, split_state, "checkpoint")
        require_equal(final_step, split_state["step"], "final_step")
        optimizer_steps = sorted({int(slot["step"]) for slot in split_state["optimizer"]["state"].values()})
        require_equal([final_step], optimizer_steps, "optimizer_steps")
        prompt = "今早我"
        generated = None
        if generate:
            generated = subprocess.check_output(
                [sys.executable, "-m", "src.torch_gpt.train", "generate", "--checkpoint", str(split),
                 "--prompt", prompt, "--top-k", "8", "--seed", "42"], text=True).strip()
    return {"split_step": split_step, "final_step": final_step,
            "training_targets_per_update": config.batch_size * config.context,
            "checkpoint_validation": before_rows[-1], "first_resume_log": after_rows[0],
            "next_training_window_indices": next_indices, "continuous_log": full_rows,
            "resumed_log": after_rows, "same_state": list(full_state),
            "optimizer_steps": optimizer_steps,
            "settings": split_state["settings"],
            "seconds": {"continuous": full_time, "before_resume": first_time, "resume": resumed_time},
            "prompt": prompt, "generation": generated}
# endregion resume_experiment


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/larger.json")
    parser.add_argument("--split-step", type=int, default=150)
    parser.add_argument("--final-step", type=int, default=180)
    parser.add_argument("--skip-generation", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(experiment(args.config, args.split_step, args.final_step,
                                generate=not args.skip_generation), ensure_ascii=False, indent=2))
