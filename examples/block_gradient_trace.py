"""Chapters 26–27: a two-position block with explicit residual gradients."""

import json

import numpy as np

from examples.attention_labs import gelu_prime
from src.autograd.tensor import Tensor
from src.math_basics.normalization import norm_vjp
from src.numpy_gpt.model import attention, causal_mask, gelu, layer_norm


EPSILON = 0.75
UPSTREAM = np.array([[1., 2.], [3., 1.]])
CAUSAL_AVERAGE = np.array([[1., 0.], [.5, .5]])


def fixture():
    return {
        "x": np.eye(2), "value": np.array([[1., 1.], [0., 0.]]),
        "up_weight": np.array([[1., 0.], [0., 0.]]), "up_bias": np.array([0., 1.]),
        "down_weight": np.array([[1., -1.], [0., 1.]]), "down_bias": np.array([1., -1.]),
        "ln1_gain": np.full(2, 2.), "ln1_bias": np.zeros(2),
        "ln2_gain": np.full(2, 2.), "ln2_bias": np.zeros(2),
    }


# region forward
def forward(p, *, post_norm):
    def norm(x, i):
        return layer_norm(x, p[f"ln{i}_gain"], p[f"ln{i}_bias"], eps=EPSILON)

    x = p["x"]
    attention_input = x if post_norm else norm(x, 1)
    values = attention_input @ p["value"]
    zeros = Tensor(np.zeros((1, 1, 2, 2)))
    mixed = attention(zeros, zeros, values[None, None], causal_mask(np.arange(2)))[0, 0]
    first_sum = x + mixed
    ffn_input = norm(first_sum, 1 if post_norm else 2)
    pre = ffn_input @ p["up_weight"] + p["up_bias"]
    hidden = gelu(pre)
    ffn_output = hidden @ p["down_weight"] + p["down_bias"]
    second_sum = (ffn_input if post_norm else first_sum) + ffn_output
    y = norm(second_sum, 2) if post_norm else second_sum
    return {"attention_input": attention_input, "values": values, "attention": mixed,
            "first_sum": first_sum, "ffn_input": ffn_input, "pre": pre,
            "hidden": hidden, "ffn_output": ffn_output, "second_sum": second_sum, "y": y}
# endregion forward


# region ff_vjp
def ffn_backward(p, nodes, g):
    hidden_grad = g @ p["down_weight"].T
    pre_grad = hidden_grad * gelu_prime(nodes["pre"])
    return {
        "down_weight": nodes["hidden"].T @ g, "down_bias": g.sum(axis=0),
        "up_weight": nodes["ffn_input"].T @ pre_grad, "up_bias": pre_grad.sum(axis=0),
    }, pre_grad @ p["up_weight"].T, pre_grad
# endregion ff_vjp


# region residual_vjp
def backward(p, nodes, *, post_norm):
    gradients = {}

    def norm_grad(x, i, g):
        dx, dg, db = norm_vjp(x, p[f"ln{i}_gain"], g, eps=EPSILON)
        gradients[f"ln{i}_gain"] = dg
        gradients[f"ln{i}_bias"] = db
        return dx

    ffn_skip = norm_grad(nodes["second_sum"], 2, UPSTREAM) if post_norm else UPSTREAM
    ffn_params, ffn_branch, pre_grad = ffn_backward(p, nodes, ffn_skip)
    gradients.update(ffn_params)
    if not post_norm:
        ffn_branch = norm_grad(nodes["first_sum"], 2, ffn_branch)
    first_grad = ffn_skip + ffn_branch
    attention_skip = norm_grad(nodes["first_sum"], 1, first_grad) if post_norm else first_grad

    value_grad = CAUSAL_AVERAGE.T @ attention_skip
    gradients["value"] = nodes["attention_input"].T @ value_grad
    attention_branch = value_grad @ p["value"].T
    if not post_norm:
        attention_branch = norm_grad(p["x"], 1, attention_branch)
    gradients["x"] = attention_skip + attention_branch
    paths = {"pre_grad": pre_grad, "ffn_skip": ffn_skip, "ffn_branch": ffn_branch,
             "attention_skip": attention_skip, "attention_branch": attention_branch}
    return gradients, paths
# endregion residual_vjp


def experiment():
    report = {}
    for name, post_norm in (("pre_norm", False), ("post_norm", True)):
        arrays = fixture()
        parameters = {key: Tensor(value, requires_grad=True) for key, value in arrays.items()}
        traced = forward(parameters, post_norm=post_norm)
        traced["y"].backward(UPSTREAM)
        nodes = {key: tensor.data for key, tensor in traced.items()}
        np.testing.assert_allclose(nodes["attention"], CAUSAL_AVERAGE @ nodes["values"], rtol=0, atol=1e-12)
        gradients, paths = backward(arrays, nodes, post_norm=post_norm)

        def objective():
            values = {key: Tensor(value) for key, value in arrays.items()}
            return float(np.sum(forward(values, post_norm=post_norm)["y"].data * UPSTREAM))

        errors = {}
        for key, value in arrays.items():
            np.testing.assert_allclose(gradients[key], parameters[key].grad, rtol=0, atol=1e-12)
            numeric = np.empty_like(value)
            step = 1e-5
            for idx in np.ndindex(value.shape):
                start = value[idx]
                try:
                    value[idx] = start + step
                    plus = objective()
                    value[idx] = start - step
                    minus = objective()
                finally:
                    value[idx] = start
                numeric[idx] = (plus - minus) / (2 * step)
            np.testing.assert_allclose(gradients[key], numeric, rtol=0, atol=2e-9, err_msg=key)
            errors[key] = float(np.max(np.abs(gradients[key] - numeric)))
        report[name] = {"forward": nodes, "paths": paths, "gradients": gradients,
                        "differenced": sum(value.size for value in arrays.values()),
                        "difference_errors": errors}
    return report


if __name__ == "__main__":
    print(json.dumps(experiment(), default=lambda value: value.tolist(), indent=2))
