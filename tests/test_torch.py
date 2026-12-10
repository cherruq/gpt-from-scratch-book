from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")
torch.set_num_threads(1)

from examples.torch_alignment import align
from examples.torch_layer_trace import layer_trace
from examples.torch_resume_lab import experiment as resume_experiment, require_equal
from examples.torch_runtime import amp_report
from src.numpy_gpt.model import Config
from src.numpy_gpt.train import TrainingConfig
from src.torch_gpt.model import TorchGPT
from src.torch_gpt.train import fit


def test_reference_alignment():
    errors = align()
    for key in ("logits_max_abs", "loss_abs", "gradient_max_abs", "update_max_abs"):
        assert errors[key] < errors["gradient_floor"]


def test_sdpa_optimization_matches_reference():
    config = Config(vocab=8)
    explicit, optimized = TorchGPT(config), TorchGPT(config, sdpa=True)
    ids = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]])
    torch.testing.assert_close(explicit(ids), optimized(ids), atol=1e-12, rtol=1e-10)


def test_cpu_autocast_keeps_loss_gradients_and_optimizer_in_fp32():
    report = amp_report()
    assert report["logits_dtype"] == "torch.bfloat16"
    for key in ("loss_dtype", "gradient_dtype", "weights_dtype"):
        assert report[key] == "torch.float32"
    assert abs(report["nll_fp32"] - report["nll_autocast"]) < 0.002
    assert max(report["logits_max_abs"], report["gradient_max_abs"],
               report["weights_max_abs_after_step"]) < 0.01


def test_torch_resume(tmp_path):
    config = TrainingConfig(steps=3, log_every=3)
    checkpoint = tmp_path / "partial.pt"
    silent = lambda _: None
    fit(replace(config, steps=1), checkpoint, report=silent)
    actual = fit(config, checkpoint, resume=True, report=silent)
    expected = fit(config, tmp_path / "full.pt", report=silent)
    for (_, a), (_, b) in zip(actual.named_weights(), expected.named_weights(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_epsilon_trace_locates_first_layernorm_and_recomputes_bad_coordinate():
    result = layer_trace()
    assert len(result["aligned"]["stages"]) == 11
    assert result["aligned"]["first_mismatch"] is None
    assert result["faulty"]["stages"][0]["max_abs"] == 0
    mismatch = result["faulty"]["first_mismatch"]
    assert mismatch["stage"] == "block.0.norm1.output"
    assert mismatch["index"] == [1, 2, 2]
    assert mismatch["max_abs"] == pytest.approx(0.9926148618)
    assert result["worksheet"]["normal"] == pytest.approx(mismatch["numpy"])
    assert result["worksheet"]["changed"] == pytest.approx(mismatch["torch"])


def test_resume_lab_validates_all_state_and_resume_log():
    result = resume_experiment("configs/quick.json", 2, 3, generate=False)
    assert result["first_resume_log"] == result["checkpoint_validation"]
    assert result["first_resume_log"]["step"] == 2
    assert result["resumed_log"][-1] == result["continuous_log"][-1]
    assert result["optimizer_steps"] == [3]
    assert set(result["same_state"]) == {"parameters", "optimizer", "rng", "tokenizer", "settings", "step"}


def test_resume_state_comparison_reports_a_changed_adamw_moment():
    before = {"state": {0: {"exp_avg": torch.zeros(2)}}}
    after = {"state": {0: {"exp_avg": torch.ones(2)}}}
    with pytest.raises(ValueError, match=r"optimizer\.state\.0\.exp_avg"):
        require_equal(before, after, "optimizer")
