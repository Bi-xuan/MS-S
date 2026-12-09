"""Exercise the default stopping rule through the support fitter."""

import numpy as np
import pytest

import admm
from optimizers.support_search import solve_support_with_restarts


ZERO_TOL = 1e-3


@pytest.mark.parametrize(
    ("initial_L1", "initial_L2", "first_L1", "first_L2", "final_L1", "max_iter", "expected"),
    [
        (0.25, 0.3, 0.25, 0.25, 0.25, 3, 0.25),
        (0.25, 0.25, 0.25, 0.3, None, 3, 0.25),
        (ZERO_TOL, ZERO_TOL, ZERO_TOL - 1e-8, ZERO_TOL, ZERO_TOL, 3, ZERO_TOL),
        (0.1, 0.1, 0.25, 0.25, 0.25, 3, 0.25),
        (ZERO_TOL / 2, ZERO_TOL / 2, ZERO_TOL / 2, ZERO_TOL / 2, None, 1, 0.0),
    ],
    ids=["previous-consensus", "updated-pair", "exact-support", "iterate-change", "iteration-limit"],
)
def test_admm_stopping_rule(
    monkeypatch, initial_L1, initial_L2, first_L1, first_L2, final_L1, max_iter, expected,
):
    initial_state = np.array([[initial_L1]]), np.array([[initial_L2]])
    monkeypatch.setattr(admm, "initialize_admm_state", lambda *args: initial_state)
    updates = [first_L1, first_L2]
    if final_L1 is not None:
        updates.extend([final_L1, final_L1])
    pending = iter(updates)
    monkeypatch.setattr(admm, "solve_on_support", lambda *args: np.array([[next(pending)]]))

    fitted, omega, obj = solve_support_with_restarts(
        np.eye(1),
        np.ones((1, 1), dtype=bool),
        beta=1.0,
        max_iter=max_iter,
        tol=1e-7,
        zero_tol=ZERO_TOL,
        max_restarts=1,
        min_omega=0.0,
        omega_fixed=0.5,
    )

    assert next(pending, None) is None
    np.testing.assert_array_equal(fitted, [[expected]])
    assert omega == 0.5
    assert obj == pytest.approx((0.5 - expected**2) ** 2)
