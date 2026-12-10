import json
from math import log
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from examples import two_position_check as lab


def test_full_two_position_trace():
    result = lab.verify(lab.reference_trace)
    assert result["checked"] == 22
    assert result["max_abs_error"] <= lab.ATOL
    trace = result["trace"]
    np.testing.assert_allclose(trace["weights"], [[[[1, 0], [1/4, 3/4]]]], atol=lab.ATOL)
    np.testing.assert_allclose(trace["target_probs"], [[1/7, 2/7]], atol=lab.ATOL)
    assert trace["nll"] == pytest.approx((log(7) + log(7/2)) / 2, abs=lab.ATOL)


def test_cli_reports_first_stage_when_causal_mask_is_missing():
    run = subprocess.run([sys.executable, "-m", "examples.two_position_check", "--demo-unmasked"],
                         cwd=Path(lab.__file__).resolve().parents[1], capture_output=True, text=True)
    assert run.returncode == 1
    assert run.stdout == ""
    assert run.stderr.startswith("FAIL weights(0, 0, 0, 0): expected 1, got 0.75")


def test_standalone_reader_adapter_can_return_only_the_requested_prefix(tmp_path):
    shutil.copy(lab.__file__, tmp_path / "two_position_check.py")
    (tmp_path / "reader_trace.py").write_text(
        '''def trace(config, state, ids, targets):
    token_rows = state["token"][ids]
    position_rows = state["position"][:ids.shape[1]]
    return {
        "token_rows": token_rows,
        "position_rows": position_rows,
        "embedding": token_rows + position_rows,
    }
''', encoding="utf-8")
    command = [sys.executable, "two_position_check.py", "--candidate", "reader_trace:trace"]
    run = subprocess.run([*command, "--through", "embedding"],
                         cwd=tmp_path, capture_output=True, text=True, check=True)
    result = json.loads(run.stdout)
    assert list(result["trace"]) == ["token_rows", "position_rows", "embedding"]
    assert result["checked"] == 3
    assert result["max_abs_error"] == 0
    run = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert run.returncode == 1
    assert run.stderr.strip() == "FAIL norm1: missing output"


@pytest.mark.parametrize(("transform", "message"), [
    (lambda value: value[0], "expected shape"),
    (lambda value: np.full_like(value, np.nan), "expected finite real numbers"),
])
def test_malformed_stage_is_rejected(transform, message):
    def trace(*args):
        values = lab.worksheet()
        values["embedding"] = transform(values["embedding"])
        return values

    with pytest.raises(lab.TraceMismatch, match=f"embedding: {message}"):
        lab.verify(trace, through="embedding")
