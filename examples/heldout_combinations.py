"""Chapter 32: evaluate seen and unseen combinations without shared windows."""

import argparse
from itertools import combinations
import json

import numpy as np

from src.math_basics.language import bigram, unigram
from src.numpy_gpt.data import split_targets, windows
from src.numpy_gpt.model import Config, GPT
from src.numpy_gpt.optim import AdamW
from src.numpy_gpt.train import train_step


VOCAB = 13
CONTEXT = 4


# region splits
def split_combinations():
    records = {"train": [], "seen_pair_new_filler": [], "unseen_pair": []}
    for start in range(4):
        for middle in range(4, 8):
            offset = (middle - 4 - start) % 4
            for filler in (8, 9):
                if offset >= 2:
                    split = "unseen_pair"
                elif filler == 8 + offset:
                    split = "train"
                else:
                    split = "seen_pair_new_filler"
                records[split].append([start, middle, filler, 10, 11 + start % 2])
    return {name: windows(rows, CONTEXT) for name, rows in records.items()}


def audit_splits(splits):
    audit = {}
    for (left, a), (right, b) in combinations(splits.items(), 2):
        audit[f"{left}/{right}"] = {
            "full_windows": len(set(map(tuple, a)) & set(map(tuple, b))),
            "input_windows": len(set(map(tuple, a[:, :-1])) & set(map(tuple, b[:, :-1]))),
            "first_two_ids": len(set(map(tuple, a[:, :2])) & set(map(tuple, b[:, :2]))),
        }
    if any(counts["full_windows"] or counts["input_windows"] for counts in audit.values()):
        raise ValueError("The splits share a full or input window")
    if (audit["train/unseen_pair"]["first_two_ids"] != 0
            or audit["train/seen_pair_new_filler"]["first_two_ids"] != len(splits["train"])):
        raise ValueError("The split does not match the intended pair holdout")
    return audit
# endregion splits


# region metrics
def metrics(log_probs, targets):
    observed = np.take_along_axis(log_probs, targets[..., None], axis=-1)[..., 0]
    correct = log_probs.argmax(axis=-1) == targets
    return {"target_count": targets.size, "nll": float(-observed.mean()),
            "accuracy": float(correct.mean()), "last_count": len(targets),
            "last_nll": float(-observed[:, -1].mean()), "last_accuracy": float(correct[:, -1].mean())}


def experiment(seed=42, steps=160):
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    splits = split_combinations()
    overlap = audit_splits(splits)
    train = splits["train"]
    unigrams = unigram(train, VOCAB)
    bigrams = bigram(train, VOCAB)
    model = GPT(Config(VOCAB, CONTEXT, channels=16, heads=4, hidden=32, layers=2), seed=seed)
    optimizer = AdamW(model.parameters, lr=0.01)
    for _ in range(steps):
        train_step(model, optimizer, train)

    scores = {}
    for name, rows in splits.items():
        ids, targets = split_targets(rows)
        logits = model.forward(ids, track=False).data
        shifted = logits - logits.max(axis=-1, keepdims=True)
        scores[name] = {
            "unigram": metrics(np.broadcast_to(np.log(unigrams), logits.shape), targets),
            "bigram": metrics(np.log(bigrams[ids]), targets),
            "gpt": metrics(shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True)), targets),
        }
    return {"seed": seed, "steps": steps, "overlap": overlap, "metrics": scores}
# endregion metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=160)
    args = parser.parse_args()
    print(json.dumps(experiment(args.seed, args.steps), indent=2))
