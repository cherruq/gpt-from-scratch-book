from math import log

import numpy as np
import pytest

from examples.heldout_combinations import audit_splits, experiment, split_combinations


def test_split_audits_inputs_even_if_labels_differ():
    splits = split_combinations()
    duplicate = splits["train"][0].copy()
    duplicate[-1] = 12 if duplicate[-1] == 11 else 11
    splits["unseen_pair"] = np.vstack((splits["unseen_pair"], duplicate))
    with pytest.raises(ValueError, match="share a full or input window"):
        audit_splits(splits)


def test_heldout_combinations_keep_the_vocab_and_change_the_pairs():
    splits = split_combinations()
    train_ids = set(splits["train"].ravel())
    assert train_ids == set(range(13))
    result = experiment()
    for counts in result["overlap"].values():
        assert counts["input_windows"] == counts["full_windows"] == 0
    assert result["overlap"]["train/unseen_pair"]["first_two_ids"] == 0
    assert result["overlap"]["train/seen_pair_new_filler"]["first_two_ids"] == 8
    for name, count in (("train", 8), ("seen_pair_new_filler", 8), ("unseen_pair", 16)):
        scores = result["metrics"][name]
        assert all(s["target_count"] == count * 4 and s["last_count"] == count for s in scores.values())
        assert scores["unigram"]["last_nll"] == pytest.approx(log(9))
        assert scores["bigram"]["last_nll"] == pytest.approx(log(21 / 5))
        assert scores["bigram"]["last_accuracy"] == 0.5
    unseen = result["metrics"]["unseen_pair"]["gpt"]
    assert unseen["last_accuracy"] == 14 / 16
    assert unseen["last_nll"] == pytest.approx(0.759118404, abs=1e-7)
