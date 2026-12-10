from math import log

import numpy as np
import pytest

from examples.shared_gpt_sample import ATOL, experiment, stable_sigmoid


@pytest.fixture(scope="module")
def sample():
    return experiment()


def test_broadcast_axes_have_the_same_shape_but_changed_coordinates(sample):
    x = np.array([[[1, 0, -1], [0, 1, -1], [-1, 1, 0]]])
    np.testing.assert_array_equal(sample["embedding"], x)
    result = sample["broadcast"]
    np.testing.assert_allclose(result["linear"], [[[0, -1, 0], [0, -1, 1], [0, 0, 1]]], atol=ATOL, rtol=0)
    np.testing.assert_allclose(result["channels"], [[[1, -1, -1], [1, -1, 0], [1, 0, 0]]], atol=ATOL, rtol=0)
    np.testing.assert_allclose(result["positions"], [[[1, 0, 1], [0, -1, 1], [-1, -1, 0]]], atol=ATOL, rtol=0)
    assert result["changed_elements"] == 6


def test_nonorthogonal_basis_round_trip_and_transpose_control(sample):
    result = sample["basis"]
    np.testing.assert_array_equal(result["inverse"], [[1, -1, 0], [0, 1, 0], [0, 0, 1]])
    np.testing.assert_array_equal(result["weight"], [[2, -2, 1], [1, -1, 1], [1, 0, 0]])
    np.testing.assert_array_equal(result["bias"], [1, -1, -1])
    np.testing.assert_allclose(result["input"], [[[1, -1, -1], [0, 1, -1], [-1, 2, 0]]], atol=ATOL, rtol=0)
    np.testing.assert_allclose(result["output"], [[[1, -2, -1], [1, -2, 0], [1, -1, 0]]], atol=ATOL, rtol=0)
    np.testing.assert_allclose(result["restored"], sample["broadcast"]["channels"], atol=ATOL, rtol=0)
    np.testing.assert_allclose(result["using_transpose"], [[[2, -1, 0], [3, -1, 1], [2, 0, 0]]], atol=ATOL, rtol=0)


def test_ffn_biases_activations_and_residual(sample):
    result = sample["ffn"]
    pos = 0.8411919906082768
    neg = -0.1588080093917232
    np.testing.assert_allclose(result["gelu"], [[[pos, neg, neg], [pos, neg, 0], [pos, 0, 0]]], atol=ATOL, rtol=0)
    np.testing.assert_allclose(result["down_linear"],
                               [[[neg - 1, 1, -neg], [-1, pos, -neg], [-pos, pos, 0]]], atol=ATOL, rtol=0)
    np.testing.assert_allclose(result["output"], [[[neg, 0, -neg], [0, neg, -neg], [-neg, neg, 0]]], atol=ATOL, rtol=0)
    np.testing.assert_allclose(result["residual"], [[[pos, 0, -pos], [0, pos, -pos], [-pos, pos, 0]]], atol=ATOL, rtol=0)
    with np.errstate(over="raise"):
        np.testing.assert_allclose(stable_sigmoid([-1000, -1, 0, 1, 1000]),
                                   [0, 0.2689414213699951, 0.5, 0.7310585786300049, 1], atol=ATOL, rtol=0)


def test_probability_checked_against_closed_form(sample):
    np.testing.assert_array_equal(sample["inputs"], [[0, 1, 2]])
    np.testing.assert_array_equal(sample["targets"], [[1, 2, 1]])
    sequence = sample["sequence"]
    np.testing.assert_allclose(sequence["logits"],
                               log(2) * np.array([[[2, 1, -1], [1, 2, 1], [-1, 1, 2]]]), atol=ATOL, rtol=0)
    np.testing.assert_allclose(sequence["rows"], [[[8/13, 4/13, 1/13], [1/4, 1/2, 1/4],
                                                    [1/13, 4/13, 8/13]]], atol=ATOL, rtol=0)
    np.testing.assert_allclose(sequence["selected"], [[4/13, 1/4, 4/13]], atol=ATOL, rtol=0)
    np.testing.assert_allclose(sequence["log_selected"], [[log(4/13), log(1/4), log(4/13)]], atol=ATOL, rtol=0)
    assert sequence["probability"] == pytest.approx(4/169, abs=ATOL, rel=0)
    assert sequence["log_probability"] == pytest.approx(log(4) - 2*log(13), abs=ATOL, rel=0)
    assert sequence["mean_nll"] == pytest.approx(-log(4/169) / 3, abs=ATOL, rel=0)


def test_replacement_tokens_change_every_stage_consistently(sample):
    replacement = experiment((0, 2, 1, 2))
    for stage, field in (("broadcast", "channels"), ("basis", "restored"), ("ffn", "residual"),
                         ("sequence", "rows")):
        np.testing.assert_allclose(replacement[stage][field], sample[stage][field][:, [0, 2, 1]], atol=ATOL, rtol=0)
    np.testing.assert_allclose(replacement["sequence"]["selected"], [[1/13, 4/13, 1/4]], atol=ATOL, rtol=0)
    assert replacement["sequence"]["probability"] == pytest.approx(1/169, abs=ATOL, rel=0)


@pytest.mark.parametrize("tokens", [(0, 1, 2), (0, 1, 3, 2), (0, 1.5, 2, 1)])
def test_bad_records_are_rejected(tokens):
    with pytest.raises(ValueError, match="four integer IDs"):
        experiment(tokens)
