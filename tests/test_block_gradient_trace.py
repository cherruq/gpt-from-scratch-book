from math import sqrt

import numpy as np

from examples.block_gradient_trace import experiment


def test_two_position_ffn_forward_and_parameter_reductions():
    pre = experiment()["pre_norm"]
    gp, gm = 0.8411919906082768, -0.1588080093917232
    dp, dm = 1.0829640838457826, -0.0829640838457826
    nodes, gradients = pre["forward"], pre["gradients"]
    np.testing.assert_array_equal(nodes["pre"], [[1, 1], [-1, 1]])
    np.testing.assert_allclose(nodes["hidden"], [[gp, gp], [gm, gp]], atol=1e-12, rtol=0)
    np.testing.assert_allclose(nodes["ffn_output"], [[1 + gp, -1], [gp, 0]], atol=1e-12, rtol=0)
    np.testing.assert_allclose(gradients["down_weight"], [[gp + 3*gm, 2*gp + gm], [4*gp, 3*gp]],
                               atol=1e-12, rtol=0)
    np.testing.assert_array_equal(gradients["down_bias"], [4, 3])
    np.testing.assert_allclose(gradients["up_weight"], [[-dp - 2*dm, dp], [dp + 2*dm, -dp]],
                               atol=1e-12, rtol=0)
    np.testing.assert_allclose(gradients["up_bias"], [-dp + 2*dm, 3*dp], atol=1e-12, rtol=0)


def test_pre_and_post_norm_residual_paths():
    result = experiment()
    pre, post = result["pre_norm"], result["post_norm"]
    gp, dp, dm = 0.8411919906082768, 1.0829640838457826, -0.0829640838457826
    np.testing.assert_array_equal(pre["forward"]["first_sum"], [[2, 1], [0, 1]])
    np.testing.assert_array_equal(post["forward"]["first_sum"], [[2, 1], [.5, 1.5]])
    np.testing.assert_array_equal(pre["forward"]["ffn_input"], post["forward"]["ffn_input"])
    np.testing.assert_allclose(pre["forward"]["y"], [[3 + gp, 0], [gp, 1]], atol=1e-12, rtol=0)
    post_diffs = [4 + gp, gp - 2]
    post_norm = [d / sqrt(d*d/4 + .75) for d in post_diffs]
    np.testing.assert_allclose(post["forward"]["y"], [[d, -d] for d in post_norm], atol=1e-12, rtol=0)
    np.testing.assert_allclose(pre["paths"]["ffn_branch"], [[-.75*dp, .75*dp], [1.5*dm, -1.5*dm]],
                               atol=1e-12, rtol=0)
    np.testing.assert_allclose(pre["paths"]["attention_branch"], [[3.75, -3.75], [1.5, -1.5]],
                               atol=1e-12, rtol=0)
    np.testing.assert_allclose(pre["gradients"]["ln1_gain"], [1.5, 0], atol=1e-12, rtol=0)
    np.testing.assert_allclose(pre["gradients"]["ln1_bias"], [7, 0], atol=1e-12, rtol=0)
    np.testing.assert_allclose(post["paths"]["attention_branch"], 0, atol=1e-12, rtol=0)
    assert np.linalg.norm(post["gradients"]["value"]) > 0
    for mode in (pre, post):
        assert mode["differenced"] == 28
        assert max(mode["difference_errors"].values()) < 2e-9
        paths = mode["paths"]
        np.testing.assert_allclose(mode["gradients"]["x"], paths["attention_skip"] + paths["attention_branch"],
                                   atol=1e-12, rtol=0)
