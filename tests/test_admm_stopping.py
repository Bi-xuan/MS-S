"""Exercise the default stopping rule through the support fitter."""

import numpy as np
import pytest

import admm
from objective import frobenius_objective
from optimizers import support_search


ZERO_TOL = 1e-3


@pytest.mark.parametrize(
    ("initial_L1", "initial_L2", "updates", "max_iter", "expected"),
    [
        (0.5, 0.5001, [0.5, 0.5001, 0.5, 0.5, 0.5, 0.5], 5, 0.5),
        (0.1, 0.1, [0.5, 0.5, 0.5, 0.5], 5, 0.5),
        (0.25, 0.25, [0.25, 0.25, 0.5, 0.5, 0.5, 0.5], 5, 0.5),
        # Stationarity permits a zero coefficient inside an allowed mask.
        (0., 0., [0., 0.], 5, 0.),
        # The best feasible iterate survives a worse final iterate.
        (0.25, 0.25, [0.5, 0.5001, 0.25, 0.25], 2, 0.5),
    ],
    ids=["current-primal", "scaled-dual", "projected-gradient", "allowed-zero", "iteration-limit"],
)
def test_admm_stopping_rule(
    monkeypatch, initial_L1, initial_L2, updates, max_iter, expected,
):
    initial_state = np.array([[initial_L1]]), np.array([[initial_L2]])
    monkeypatch.setattr(admm, "initialize_admm_state", lambda *args: initial_state)
    pending = iter(updates)
    monkeypatch.setattr(admm, "solve_on_support", lambda *args: np.array([[next(pending)]]))

    fitted, omega, obj = support_search.solve_support_with_restarts(
        np.eye(1),
        np.ones((1, 1), dtype=bool),
        beta=1.0,
        max_iter=max_iter,
        tol=1e-7,
        zero_tol=ZERO_TOL,
        max_restarts=1,
        min_omega=0.0,
        omega_fixed=0.75,
    )

    assert next(pending, None) is None
    np.testing.assert_array_equal(fitted, [[expected]])
    assert omega == 0.75
    assert obj == pytest.approx((0.25 - expected**2) ** 2)


def test_warm_start_is_retained_if_all_iterations_are_worse(monkeypatch):
    monkeypatch.setattr(admm, "solve_on_support", lambda *args: np.array([[0.7]]))
    fitted, omega, objective = support_search.solve_support_with_restarts(
        np.eye(1), np.eye(1, dtype=bool), beta=1., max_iter=2, tol=1e-7,
        zero_tol=1e-5, max_restarts=1, min_omega=0., omega_fixed=.75,
        warm_start_lambda=np.array([[.5]]), require_nonzero_diagonal=True,
    )
    np.testing.assert_array_equal(fitted, [[.5]])
    assert objective == 0.


def test_projected_gradient_accepts_active_diagonal_bound(monkeypatch):
    bound = admm.ADMM_DIAGONAL_BOUND
    updates = iter([bound, bound])
    monkeypatch.setattr(admm, "solve_on_support", lambda *args: np.array([[next(updates)]]))
    fitted, _ = admm.admm_solve(
        np.eye(1), np.eye(1, dtype=bool), beta=1., max_iter=5, max_restarts=1,
        omega_fixed=0., initial_lambda=np.array([[bound]]),
    )
    assert next(updates, None) is None
    np.testing.assert_array_equal(fitted, [[bound]])


@pytest.mark.parametrize("sign", [-1., 1.])
def test_bounded_block_solve_reoptimizes_free_coefficients(sign):
    system = np.array([[2., 1.], [1., 2.]])
    rhs = np.array([[.2, sign], [0., 4. * sign]])
    rows = (np.array([0]), np.array([0, 1]))
    result = admm.solve_on_support(system, rhs, rows, diagonal_bound=.8)
    assert result[1, 1] == pytest.approx(.8 * sign)
    assert result[0, 1] == pytest.approx(.1 * sign)
    gradient = system @ result - rhs
    assert gradient[0, 1] == pytest.approx(0.)
    assert sign * gradient[1, 1] < 0.
    assert result[1, 0] == 0.


def test_required_diagonal_survives_thresholding(monkeypatch):
    Sigma = np.eye(2)
    small = ZERO_TOL / 2
    attempts = iter([(np.diag([0., .5]), .5), (np.array([[small, small], [0., .4]]), .5)])
    monkeypatch.setattr(support_search, "admm_solve", lambda *args, **kwargs: next(attempts))

    fitted, omega, obj = support_search.solve_support_with_restarts(
        Sigma, np.ones((2, 2), dtype=bool), beta=1., max_iter=1, tol=1e-7,
        zero_tol=ZERO_TOL, max_restarts=2, min_omega=0., require_nonzero_diagonal=True,
    )

    np.testing.assert_array_equal(fitted, np.diag([small, .4]))
    assert obj == pytest.approx(frobenius_objective(Sigma, fitted, omega))


@pytest.mark.parametrize("rejected", [1.01, 1.0, 1.0 - admm.STABILITY_MARGIN])
def test_admm_selects_stable_restart_even_with_higher_objective(monkeypatch, rejected):
    updates = iter([rejected, rejected, .5, .5])
    monkeypatch.setattr(admm, "solve_on_support", lambda *args: np.array([[next(updates)]]))

    Lambda, omega = admm.admm_solve(
        np.eye(1), np.eye(1, dtype=bool), beta=1., max_iter=1,
        max_restarts=2, omega_fixed=0.,
    )

    np.testing.assert_array_equal(Lambda, [[.5]])
    assert omega == 0.
    assert frobenius_objective(np.eye(1), Lambda, omega) > (1. - rejected**2)**2


def test_admm_reports_failure_when_every_restart_is_unstable(monkeypatch):
    monkeypatch.setattr(admm, "solve_on_support", lambda *args: np.array([[1.01]]))

    Lambda, omega = admm.admm_solve(
        np.eye(1), np.eye(1, dtype=bool), beta=1., max_iter=1,
        max_restarts=2, omega_fixed=0.,
    )

    assert np.all(np.isnan(Lambda))
    assert np.isnan(omega)


def test_support_search_rechecks_stability_after_thresholding(monkeypatch):
    candidate = np.array([[1.0001, .1], [-.0002, .9]])
    assert admm.is_stable_lambda(candidate)
    assert not admm.is_stable_lambda(admm.threshold_lambda(candidate, ZERO_TOL))
    monkeypatch.setattr(support_search, "admm_solve", lambda *args, **kwargs: (candidate, .5))

    result = support_search.solve_support_with_restarts(
        np.eye(2), np.ones((2, 2), dtype=bool), beta=1., max_iter=1,
        tol=1e-7, zero_tol=ZERO_TOL, max_restarts=1, min_omega=0.,
    )

    assert result is None
