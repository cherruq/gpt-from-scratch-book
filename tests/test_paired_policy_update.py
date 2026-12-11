from math import log

import numpy as np
import pytest

from examples.paired_policy_update import experiment


def test_token_scoring_uses_the_correct_prefix_for_the_shared_second_token():
    report = experiment()
    for name, token_probs in (
        ("current", [[3/4, 2/3], [1/4, 1/2]]),
        ("old", [[1/2, 3/4], [1/2, 1/4]]),
        ("reference", [[1/2, 1/2], [1/2, 1/2]]),
    ):
        logs = np.log(token_probs)
        np.testing.assert_allclose(report[name]["token_log_probs"][[0, 2]], logs, atol=1e-12, rtol=0)
        np.testing.assert_allclose(report[name]["sequence_log_probs"][[0, 2]], logs.sum(axis=-1),
                                   atol=1e-12, rtol=0)
    np.testing.assert_allclose(report["old_ratio"][[0, 2]], [4/3, 1], atol=1e-12, rtol=0)
    np.testing.assert_allclose(report["ppo_terms"], [1.2, -1], atol=1e-12, rtol=0)


def test_dpo_update_and_kl_regularized_optimum():
    report = experiment()
    np.testing.assert_allclose(report["gradient"], [[-1/6, 1/6], [-1/18, 1/18], [1/12, -1/12]],
                               atol=1e-12, rtol=0)
    assert report["difference_error"] < 1e-10
    assert report["loss_before"] == pytest.approx(log(1.5), abs=1e-12, rel=0)
    assert report["loss_after"] == pytest.approx(0.36200573245338474, abs=1e-12, rel=0)
    assert report["after_margin"] > report["before_margin"]
    np.testing.assert_allclose(report["updated"]["sequence_probs"][[0, 2]],
                               [0.5352406551001118, 0.10184382526828026], atol=1e-12, rtol=0)
    assert report["rlhf"]["kl"] == pytest.approx(log(2) / 4, abs=1e-12, rel=0)
    assert report["rlhf"]["objective"] == pytest.approx(3 * log(2) / 8, abs=1e-12, rel=0)
    assert report["rlhf"]["partition"] == pytest.approx(7/4, abs=1e-12, rel=0)
    np.testing.assert_allclose(report["rlhf"]["optimal"], [4/7, 1/7, 1/7, 1/7], atol=1e-12, rtol=0)
