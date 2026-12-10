"""Recompute the two-position worksheet or check a reader's trace."""

import argparse
from importlib import import_module
import json
from math import log, pi, sqrt, tanh

import numpy as np


ATOL = 1e-12


class TraceMismatch(Exception):
    pass


# region worksheet_fixture
def fixture():
    config = dict(vocab=3, context=2, channels=2, heads=1, hidden=2, layers=1)
    ids = np.array([[0, 1]])
    targets = np.array([[1, 2]])
    identity = np.eye(2)
    eps = 1e-5
    state = {
        "token": np.array([[1., 0.], [0., 1.], [1., 1.]]),
        "position": np.array([[0., -1.], [-1., 0.]]),
        "final.gain": np.full(2, sqrt(9 + eps) * log(2) / 3),
        "final.bias": np.zeros(2),
    }
    for name, gain in (("norm1", sqrt(1 + eps)), ("norm2", sqrt(4 + eps) / 2)):
        state[f"block.0.{name}.gain"] = np.full(2, gain)
        state[f"block.0.{name}.bias"] = np.zeros(2)
    weights = {
        "q": identity * (sqrt(2) * log(3) / 4), "k": identity, "v": identity * (4 / 3),
        "out": identity, "up": identity, "down": np.array([[1., -1.], [-1., 1.]]),
    }
    for name, weight in weights.items():
        state[f"block.0.{name}.weight"] = weight
        state[f"block.0.{name}.bias"] = np.array([-1/3, 1/3]) if name == "v" else np.zeros(2)
    return config, state, ids, targets
# endregion worksheet_fixture


def worksheet():
    """Closed-form results from chapter 28, independent of the model."""
    def antisymmetric(scale):
        return np.array([[[scale, -scale], [-scale, scale]]], dtype=np.float64)

    a = log(3) / 2
    positive_gelu = (1 + tanh(sqrt(2 / pi) * (1 + 0.044715))) / 2
    negative_gelu = positive_gelu - 1
    return {
        "token_rows": np.array([[[1., 0.], [0., 1.]]]),
        "position_rows": np.array([[0., -1.], [-1., 0.]]),
        "embedding": antisymmetric(1),
        "norm1": antisymmetric(1),
        "q": antisymmetric(sqrt(2) * log(3) / 4)[:, None],
        "k": antisymmetric(1)[:, None],
        "v": np.array([[[[1., -1.], [-5/3, 5/3]]]]),
        "scores": antisymmetric(a)[:, None],
        "weights": np.array([[[[1., 0.], [1/4, 3/4]]]]),
        "mixed": antisymmetric(1)[:, None],
        "attention_out": antisymmetric(1),
        "residual1": antisymmetric(2),
        "norm2": antisymmetric(1),
        "ffn_pre": antisymmetric(1),
        "ffn_gelu": np.array([[[positive_gelu, negative_gelu], [negative_gelu, positive_gelu]]]),
        "ffn_out": antisymmetric(1),
        "block_out": antisymmetric(3),
        "final_norm": antisymmetric(log(2)),
        "logits": np.array([[[log(2), -log(2), 0.], [-log(2), log(2), 0.]]]),
        "target_probs": np.array([[1/7, 2/7]]),
        "token_nll": np.array([[log(7), log(7/2)]]),
        "nll": np.array(log(7 / sqrt(2))),
    }


# region reference_trace
def reference_trace(config, state, ids, targets, *, unmasked=False):
    from src.autograd.tensor import Tensor
    from src.numpy_gpt.model import (Config, GPT, attention_weights, causal_mask, cross_entropy,
                                     gelu, layer_norm, merge_heads, softmax, split_heads)

    model = GPT(Config(**config))
    model.load_state_dict(state)
    p = {name: Tensor(array) for name, array in state.items()}
    positions = np.arange(ids.shape[1])

    def linear(x, name):
        return x @ p[f"block.0.{name}.weight"] + p[f"block.0.{name}.bias"]

    def norm(x, name):
        return layer_norm(x, p[f"{name}.gain"], p[f"{name}.bias"])

    token = p["token"][ids]
    pos = p["position"][positions]
    x = token + pos
    z = norm(x, "block.0.norm1")
    q, k, v = (split_heads(linear(z, name), config["heads"]) for name in ("q", "k", "v"))
    scores = (q @ k.transpose(0, 1, 3, 2)) / sqrt(q.shape[-1])
    weights = attention_weights(q, k, None if unmasked else causal_mask(positions))
    mixed = weights @ v
    attention_out = linear(merge_heads(mixed), "out")
    u = x + attention_out
    z2 = norm(u, "block.0.norm2")
    pre = linear(z2, "up")
    activated = gelu(pre)
    ffn_out = linear(activated, "down")
    y = u + ffn_out
    final = norm(y, "final")
    logits = final @ p["token"].transpose(1, 0)
    target_probs = np.take_along_axis(softmax(logits).data, targets[..., None], axis=-1)[..., 0]

    if not unmasked:
        observed = {}
        full = model.forward(ids, track=False, observer=observed.__setitem__)
        for direct, traced in ((observed["embedding"], x.data),
                               (observed["block.0.attention"], weights.data),
                               (observed["block.0"], y.data), (full.data, logits.data)):
            np.testing.assert_allclose(direct, traced, rtol=0, atol=ATOL)

    nodes = (token, pos, x, z, q, k, v, scores, weights, mixed, attention_out, u,
             z2, pre, activated, ffn_out, y, final, logits)
    names = ("token_rows", "position_rows", "embedding", "norm1", "q", "k", "v", "scores", "weights",
             "mixed", "attention_out", "residual1", "norm2", "ffn_pre", "ffn_gelu", "ffn_out",
             "block_out", "final_norm", "logits")
    return {**{name: node.data for name, node in zip(names, nodes, strict=True)},
            "target_probs": target_probs, "token_nll": -np.log(target_probs),
            "nll": cross_entropy(logits, targets).data}
# endregion reference_trace


# region verify_trace
def verify(trace, *, through="nll"):
    expected = worksheet()
    if through not in expected:
        raise ValueError(f"Unknown stage: {through}")
    observed = trace(*fixture())
    errors = {}
    for stage, target in expected.items():
        if stage not in observed:
            raise TraceMismatch(f"{stage}: missing output")
        actual = np.asarray(observed[stage])
        if actual.shape != target.shape:
            raise TraceMismatch(f"{stage}: expected shape {target.shape}, got {actual.shape}")
        if actual.dtype.kind not in "iuf" or not np.all(np.isfinite(actual)):
            raise TraceMismatch(f"{stage}: expected finite real numbers")
        difference = np.abs(actual - target)
        error = float(difference.max())
        if error > ATOL:
            index = np.unravel_index(difference.argmax(), target.shape)
            index = tuple(map(int, index))
            raise TraceMismatch(
                f"{stage}{index}: expected {target[index]:.12g}, got {actual[index]:.12g}, "
                f"absolute error {error:.3g}"
            )
        errors[stage] = error
        if stage == through:
            break
    return {"through": through, "checked": len(errors), "max_abs_error": max(errors.values()),
            "trace": {stage: np.asarray(observed[stage]).tolist() for stage in errors}}
# endregion verify_trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", choices=worksheet(), default="nll")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--candidate", metavar="MODULE:FUNCTION")
    source.add_argument("--demo-unmasked", action="store_true")
    args = parser.parse_args()
    trace = reference_trace
    if args.demo_unmasked:
        def trace(config, state, ids, targets):
            return reference_trace(config, state, ids, targets, unmasked=True)
    elif args.candidate:
        module, separator, name = args.candidate.partition(":")
        if not separator or not module or not name:
            parser.error("Use --candidate MODULE:FUNCTION")
        trace = getattr(import_module(module), name)
    try:
        result = verify(trace, through=args.through)
    except TraceMismatch as error:
        parser.exit(1, f"FAIL {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
