"""Chapters 02, 05, 06 and 09: follow one three-position GPT example."""

import argparse
import json
from math import log, pi, sqrt, tanh

import numpy as np

from src.autograd.tensor import Tensor
from src.numpy_gpt.model import Config, GPT, cross_entropy, gelu, layer_norm, softmax


ATOL = 1e-12
DEFAULT_TOKENS = (0, 1, 2, 1)


# region setup
def fixture():
    model = GPT(Config(vocab=3, context=3, channels=3, heads=1, hidden=3, layers=1))
    state = {name: np.zeros_like(values) for name, values in model.state_dict().items()}
    r0, r1, r2 = np.array([[1., 0., -1.], [0., 1., -1.], [-1., 1., 0.]])
    g_plus = (1 + tanh(sqrt(2 / pi) * (1 + 0.044715))) / 2
    eps = 1e-5
    state.update({
        "token": np.stack((r0, r1, r2)),
        "block.0.norm1.gain": np.ones(3),
        "block.0.norm2.gain": np.full(3, sqrt(2 / 3 + eps)),
        "block.0.up.weight": np.array([[1., 0., 0.], [1., 0., 1.], [1., 1., 0.]]),
        "block.0.up.bias": np.array([1., 0., -1.]),
        "block.0.down.weight": np.stack((r2, r1 - r2, r0 - r1)),
        "block.0.down.bias": -r2,
        "final.gain": np.full(3, log(2) * sqrt(g_plus ** 2 * 2 / 3 + eps) / g_plus),
    })
    model.load_state_dict(state)
    return model, state, g_plus
# endregion setup


# region broadcast
def broadcast(x, weight, bias):
    linear = x @ weight
    channels = linear + bias
    positions = linear + bias[None, :, None]
    manual = np.empty_like(linear)
    wrong = np.empty_like(linear)
    for b, t, j in np.ndindex(linear.shape):
        term = sum(x[b, t, k] * weight[k, j] for k in range(x.shape[-1]))
        manual[b, t, j] = term + bias[j]
        wrong[b, t, j] = term + bias[t]
    np.testing.assert_allclose(channels, manual, atol=ATOL, rtol=0)
    np.testing.assert_allclose(positions, wrong, atol=ATOL, rtol=0)
    return {"linear": linear, "channels": channels, "positions": positions,
            "changed_elements": int(np.count_nonzero(np.abs(channels - positions) > ATOL))}
# endregion broadcast


# region change_basis
def change_basis(x, weight, bias, projected):
    basis = np.array([[1., 1., 0.], [0., 1., 0.], [0., 0., 1.]])
    inverse = np.linalg.inv(basis)
    new_x = x @ inverse
    new_weight = basis @ weight @ inverse
    new_bias = bias @ inverse
    new_y = new_x @ new_weight + new_bias
    restored = new_y @ basis
    wrong = ((x @ basis.T) @ new_weight + new_bias) @ basis
    np.testing.assert_allclose(restored, projected, atol=ATOL, rtol=0)
    return {"basis": basis, "inverse": inverse, "input": new_x, "weight": new_weight,
            "bias": new_bias, "output": new_y, "restored": restored, "using_transpose": wrong}
# endregion change_basis


# region ffn
def stable_sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    z = np.exp(-np.abs(x))
    return np.where(x >= 0, 1 / (1 + z), z / (1 + z))


def biased_ffn(x, pre, state, g_plus):
    hidden = gelu(Tensor(pre)).data
    weight, bias = state["block.0.down.weight"], state["block.0.down.bias"]
    down_linear = hidden @ weight
    output = down_linear + bias
    residual = x + output
    samples = np.array([-1000., -1., 0., 1., 1000.])
    with np.errstate(over="raise"):
        sigmoid = stable_sigmoid(samples)
    np.testing.assert_allclose(output, (g_plus - 1) * x, atol=ATOL, rtol=0)
    return {"gelu": hidden, "down_linear": down_linear, "output": output, "residual": residual,
            "sigmoid_inputs": samples, "sigmoid": sigmoid}
# endregion ffn


# region sequence_probability
def sequence_probability(model, inputs, targets, logits):
    probabilities = softmax(logits).data
    prefix_logits = np.stack([model.forward(inputs[:, :t], track=False).data[:, -1]
                              for t in range(1, inputs.shape[1] + 1)], axis=1)
    np.testing.assert_allclose(prefix_logits, logits.data, atol=ATOL, rtol=0)
    # Axis -1 is the vocabulary. Select one target from each row before reducing time.
    selected = np.take_along_axis(probabilities, targets[..., None], axis=-1)[..., 0]
    log_selected = np.log(selected)
    log_probability = float(log_selected.sum(axis=-1)[0])
    probability = float(selected.prod(axis=-1)[0])
    nll = float(cross_entropy(logits, targets).data)
    np.testing.assert_allclose(log_probability, -targets.size * nll, atol=ATOL, rtol=0)
    np.testing.assert_allclose(np.exp(log_probability), probability, atol=ATOL, rtol=0)
    return {"logits": logits.data, "rows": probabilities, "selected": selected,
            "log_selected": log_selected, "probability": probability,
            "log_probability": log_probability, "mean_nll": nll}
# endregion sequence_probability


def experiment(tokens=DEFAULT_TOKENS):
    tokens = np.asarray(tokens)
    if tokens.shape != (4,) or tokens.dtype.kind not in "iu" or not np.all((0 <= tokens) & (tokens <= 2)):
        raise ValueError("Supply exactly four integer IDs between 0 and 2")
    inputs, targets = tokens[None, :-1], tokens[None, 1:]
    model, state, g_plus = fixture()
    observed = {}
    logits = model.forward(inputs, track=False, observer=observed.__setitem__)
    x = layer_norm(Tensor(observed["embedding"]), Tensor(state["block.0.norm2.gain"]),
                   Tensor(state["block.0.norm2.bias"])).data
    np.testing.assert_allclose(x, state["token"][inputs], atol=ATOL, rtol=0)
    bias = broadcast(x, state["block.0.up.weight"], state["block.0.up.bias"])
    basis = change_basis(x, state["block.0.up.weight"], state["block.0.up.bias"], bias["channels"])
    ffn = biased_ffn(x, bias["channels"], state, g_plus)
    np.testing.assert_allclose(ffn["residual"], observed["block.0"], atol=ATOL, rtol=0)
    np.testing.assert_allclose(logits.data, log(2) * (x @ state["token"].T), atol=ATOL, rtol=0)
    sequence = sequence_probability(model, inputs, targets, logits)
    return {"tokens": tokens, "inputs": inputs, "targets": targets, "embedding": observed["embedding"],
            "broadcast": bias, "basis": basis, "ffn": ffn, "sequence": sequence}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", nargs=4, type=int, choices=(0, 1, 2), default=DEFAULT_TOKENS,
                        metavar="ID")
    args = parser.parse_args()
    print(json.dumps(experiment(args.tokens), default=lambda array: array.tolist(), indent=2))
