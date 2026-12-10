"""Chapter 33: find the first forward discrepancy across NumPy and PyTorch."""

import json
from unittest.mock import patch

import numpy as np
import torch

from src.numpy_gpt import model as numpy_model
from src.torch_gpt import model as torch_model


ATOL = 1e-11
BAD_SITE = "block.0.norm1"
BAD_EPSILON = 1e-3


# region capture
def capture(framework, owner, forward, layers, *, wrong_epsilon=False):
    """Record the actual inputs and outputs of every LayerNorm call."""
    names = [f"block.{i}.norm{j}" for i in range(layers) for j in (1, 2)] + ["final"]
    layer_norm = owner.layer_norm
    trace = {}

    def array(tensor):
        return tensor.data.copy() if framework == "numpy" else tensor.detach().cpu().numpy().copy()

    def record(x, *args, **kwargs):
        name = names[len(trace) // 2]
        trace[f"{name}.input"] = array(x)
        if wrong_epsilon and name == BAD_SITE:
            # Torch's positional arguments are shape, gain, bias and epsilon.
            args = (*args[:3], BAD_EPSILON)
        result = layer_norm(x, *args, **kwargs)
        trace[f"{name}.output"] = array(result)
        return result

    with patch.object(owner, "layer_norm", record):
        logits = forward()
    if len(trace) != 2 * len(names):
        raise ValueError("The LayerNorm calls do not match the expected forward order")
    trace["logits"] = array(logits)
    return trace
# endregion capture


# region compare
def compare(reference, candidate):
    if list(reference) != list(candidate):
        raise ValueError("Trace stages do not match")
    rows = []
    for stage, expected in reference.items():
        actual = candidate[stage]
        if (actual.shape != expected.shape or not np.isfinite(expected).all()
                or not np.isfinite(actual).all()):
            raise ValueError(f"{stage}: invalid shape or nonfinite values")
        delta = np.abs(actual - expected)
        index = tuple(map(int, np.unravel_index(delta.argmax(), delta.shape)))
        rows.append({"stage": stage, "shape": list(actual.shape), "index": list(index),
                     "numpy": float(expected[index]), "torch": float(actual[index]),
                     "max_abs": float(delta[index])})
    return {"stages": rows, "first_mismatch": next((row for row in rows if row["max_abs"] > ATOL), None)}


@torch.no_grad()
def layer_trace():
    cfg = numpy_model.Config(vocab=8)
    reference = numpy_model.GPT(cfg)
    replica = torch_model.TorchGPT(cfg)
    replica.import_numpy(reference.state_dict())
    ids = np.array([[0, 1, 2, 3], [4, 1, 6, 7]])
    t_ids = torch.from_numpy(ids)
    expected = capture("numpy", numpy_model, lambda: reference.forward(ids, track=False), cfg.layers)
    aligned = capture("torch", torch_model.F, lambda: replica(t_ids), cfg.layers)
    faulty = capture("torch", torch_model.F, lambda: replica(t_ids), cfg.layers, wrong_epsilon=True)
    control = compare(expected, aligned)
    perturbation = compare(expected, faulty)
    first = perturbation["first_mismatch"]
    if control["first_mismatch"] is not None or first is None or first["stage"] != f"{BAD_SITE}.output":
        raise ValueError("The injected epsilon error did not first appear at the intended LayerNorm")
    b, t, c = first["index"]
    row = expected[f"{BAD_SITE}.input"][b, t]
    centered = row - row.mean()
    variance = float((centered ** 2).mean())
    # This fixture has gain 1 and bias 0, so the normalized value is this quotient.
    normal = float(centered[c] / np.sqrt(variance + 1e-5))
    changed = float(centered[c] / np.sqrt(variance + BAD_EPSILON))
    np.testing.assert_allclose([normal, changed], [first["numpy"], first["torch"]], rtol=0, atol=ATOL)
    return {"atol": ATOL, "aligned": control, "wrong_epsilon": BAD_EPSILON, "faulty": perturbation,
            "worksheet": {"input_row": row.tolist(), "mean": float(row.mean()), "variance": variance,
                          "channel": c, "normal": normal, "changed": changed}}
# endregion compare


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(layer_trace(), indent=2))
