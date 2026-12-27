"""Check the graphical lasso path against analytic fits and KKT conditions."""

import numpy as np
import pytest

from GGM import glasso_path


def test_default_grid_and_known_zero_mean():
    x = np.array([[1., 2.], [2., 1.], [3., 0.]])
    s = x.T @ x / len(x)
    path = glasso_path(x)
    np.testing.assert_allclose(path["rho_grid"], np.geomspace(s[0, 1], .01 * s[0, 1], 50))
    assert path["support_masks"].shape == (50, 2, 2)
    assert path["support_masks"].dtype == bool
    np.testing.assert_array_equal(path["support_masks"][0], np.eye(2, dtype=bool))
    assert path["support_edges"][0].shape == (0, 2)
    for rho, theta in zip(path["rho_grid"], path["precisions"]):
        # For p=2 the fitted covariance soft-thresholds the off-diagonal.
        w = s + rho * np.eye(2)
        w[0, 1] = w[1, 0] = s[0, 1] - rho
        np.testing.assert_allclose(theta, np.linalg.inv(w), atol=1e-12)


def test_coupled_problem_preserves_grid_order_and_repeated_supports():
    s = np.array([[1., .6, .14], [.6, 1., .6], [.14, .6, 1.]])
    x = np.sqrt(3) * np.linalg.cholesky(s).T
    grid = [.1, .7, .05, .1, 0.]
    path = glasso_path(x, grid)
    np.testing.assert_array_equal(path["rho_grid"], grid)
    # At rho=.1, W02=W01*W12/W11 gives Theta02=0 despite S02 > rho.
    w = np.array([[1.1, .5, .25 / 1.1], [.5, 1.1, .5], [.25 / 1.1, .5, 1.1]])
    np.testing.assert_allclose(path["precisions"][0], np.linalg.inv(w), atol=1e-7)
    np.testing.assert_allclose(path["precisions"][-1], np.linalg.inv(s))
    chain = np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1]], dtype=bool)
    full = np.triu(np.ones((3, 3), dtype=bool))
    np.testing.assert_array_equal(path["support_masks"], [chain, np.eye(3), full, chain, full])
    np.testing.assert_array_equal(path["support_edges"][0], [[0, 1], [1, 2]])


def test_edge_can_disappear_and_reappear_with_opposite_sign():
    s = np.array([[1., .6, .35], [.6, 1., .6], [.35, .6, 1.]])
    x = np.sqrt(3) * np.linalg.cholesky(s).T
    path = glasso_path(x, [.1, .01, .001])
    np.testing.assert_array_equal(path["support_masks"][:, 0, 2], [True, False, True])
    np.testing.assert_array_equal(np.sign(path["precisions"][:, 0, 2]), [-1, 0, 1])


def test_centering_and_support_threshold():
    x = np.array([[2., 3.], [0., 4.], [1., 1.]])
    path = glasso_path(x, [.1], assume_centered=False)
    shifted = glasso_path(x + [2., 6.], [.1], assume_centered=False, zero_tol=10.)
    np.testing.assert_allclose(path["precisions"], shifted["precisions"])
    assert path["support_masks"][0, 0, 1]
    np.testing.assert_array_equal(shifted["support_masks"][0], np.eye(2))


def test_singular_empirical_covariance_and_optimality():
    x = np.random.default_rng(47).normal(size=(6, 9))
    s = x.T @ x / len(x)
    with pytest.raises(ValueError, match="rho=0"):
        glasso_path(x, [0])
    path = glasso_path(x, [.5, .2, .1])
    for rho, theta in zip(path["rho_grid"], path["precisions"]):
        np.testing.assert_array_equal(theta, theta.T)
        np.linalg.cholesky(theta)
        residual = np.linalg.inv(theta) - s
        active = theta != 0
        np.testing.assert_allclose(residual[active], rho * np.sign(theta[active]), atol=1e-6)
        assert np.all(np.abs(residual[~active]) <= rho + 1e-6)


@pytest.mark.parametrize("x", [np.zeros((5, 3)), np.eye(3), np.ones((4, 1))])
def test_no_off_diagonal_signal(x):
    path = glasso_path(x, n_rhos=3)
    assert np.all(path["rho_grid"] > 0)
    assert np.isfinite(path["precisions"]).all()
    for mask in path["support_masks"]:
        np.testing.assert_array_equal(mask, np.eye(x.shape[1]))


@pytest.mark.parametrize("options", [
    dict(rho_grid=[]), dict(rho_grid=[-.01]), dict(rho_grid=[np.nan]),
    dict(rho_grid=[[1.]]), dict(n_rhos=0), dict(rho_min_ratio=1.1),
    dict(tol=0), dict(zero_tol=-1), dict(max_iter=0), dict(inner_max_iter=1.5),
])
def test_invalid_options(options):
    with pytest.raises(ValueError):
        glasso_path(np.eye(2), **options)


@pytest.mark.parametrize("x", [[1., 2.], np.empty((0, 2)), [[1., np.inf]]])
def test_invalid_samples(x):
    with pytest.raises(ValueError, match="samples"):
        glasso_path(x)


def test_convergence_failures_identify_penalty():
    x = np.random.default_rng(4).normal(size=(20, 5))
    with pytest.raises(RuntimeError, match="Graphical lasso.*rho=0.01"):
        glasso_path(x, [.01], max_iter=1)
    with pytest.raises(RuntimeError, match="subproblem.*rho=0.01"):
        glasso_path(x, [.01], inner_max_iter=1)
