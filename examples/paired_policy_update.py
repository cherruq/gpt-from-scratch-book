"""Chapter 38: score two autoregressive completions and take one DPO step."""

import json
from math import log

import numpy as np

from src.modern.post_training import dpo_loss


ANSWERS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
CONTEXTS = np.column_stack((np.zeros(4, dtype=int), ANSWERS[:, 0] + 1))
CHOSEN, REJECTED = 0, 2
BETA = 0.5
LEARNING_RATE = 0.6


# region token_scoring
def score_answers(logits):
    shifted = logits - logits.max(axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    token_log_probs = log_probs[CONTEXTS, ANSWERS]
    sequence_log_probs = token_log_probs.sum(axis=-1)
    return {"conditionals": np.exp(log_probs), "token_log_probs": token_log_probs,
            "sequence_log_probs": sequence_log_probs, "sequence_probs": np.exp(sequence_log_probs)}
# endregion token_scoring


def margin(scores):
    log_probs = scores["sequence_log_probs"]
    return log_probs[CHOSEN] - log_probs[REJECTED]


# region policy_step
def step_gradient(scores, ref_margin):
    probabilities = scores["conditionals"]
    grad_margin = np.zeros_like(probabilities)
    for answer, sign in ((CHOSEN, 1), (REJECTED, -1)):
        for row, token in zip(CONTEXTS[answer], ANSWERS[answer], strict=True):
            grad_margin[row] += sign * (np.eye(2)[token] - probabilities[row])
    scaled_margin = BETA * (margin(scores) - ref_margin)
    slope = -BETA * np.exp(-np.logaddexp(0, scaled_margin))
    return slope * grad_margin
# endregion policy_step


# region kl_example
def rl_objective(scores, reference):
    log_ratio = scores["sequence_log_probs"] - reference["sequence_log_probs"]
    p, q = scores["sequence_probs"], reference["sequence_probs"]
    kl = float(p @ log_ratio)
    reward = np.array([log(2), 0., 0., 0.])
    unnormalized = q * np.exp(reward / BETA)
    partition = unnormalized.sum()
    optimal = unnormalized / partition
    objective = float(p @ reward - BETA * kl)
    rewritten = float(BETA * (np.log(partition) - p @ (scores["sequence_log_probs"] - np.log(optimal))))
    np.testing.assert_allclose(objective, rewritten, rtol=0, atol=1e-12)
    return {"kl": kl, "reward": reward, "objective": objective, "partition": partition,
            "optimal": optimal, "maximum": BETA * np.log(partition)}
# endregion kl_example


def experiment():
    reference = score_answers(np.zeros((3, 2)))
    old = score_answers(np.log([[.5, .5], [.75, .25], [.25, .75]]))
    logits = np.log([[.75, .25], [2/3, 1/3], [.5, .5]])
    before = score_answers(logits)
    ref_margin = margin(reference)

    def loss(values):
        return float(dpo_loss(margin(score_answers(values)), ref_margin, beta=BETA))

    gradient = step_gradient(before, ref_margin)
    numeric = np.empty_like(logits)
    h = 1e-5
    for index in np.ndindex(logits.shape):
        unit = np.zeros_like(logits)
        unit[index] = h
        numeric[index] = (loss(logits + unit) - loss(logits - unit)) / (2 * h)
    np.testing.assert_allclose(gradient, numeric, rtol=0, atol=1e-10)
    updated = logits - LEARNING_RATE * gradient
    after = score_answers(updated)
    for policy in (reference, old, before, after):
        np.testing.assert_allclose(policy["sequence_probs"].sum(), 1, rtol=0, atol=1e-12)
    if not loss(updated) < loss(logits):
        raise ValueError("DPO step failed to decrease the loss")
    ratio = np.exp(before["sequence_log_probs"] - old["sequence_log_probs"])
    preference = [CHOSEN, REJECTED]
    advantage = np.array([1., -1.])
    ppo = np.minimum(ratio[preference] * advantage, np.clip(ratio[preference], .8, 1.2) * advantage)
    return {"beta": BETA, "learning_rate": LEARNING_RATE, "reference": reference, "old": old,
            "current": before, "updated": after, "old_ratio": ratio, "ppo_terms": ppo,
            "before_margin": margin(before) - ref_margin, "after_margin": margin(after) - ref_margin,
            "loss_before": loss(logits), "loss_after": loss(updated), "gradient": gradient,
            "difference_error": float(np.max(np.abs(gradient - numeric))),
            "rlhf": rl_objective(before, reference)}


if __name__ == "__main__":
    print(json.dumps(experiment(), default=lambda value: value.tolist(), indent=2))
