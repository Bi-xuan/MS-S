import numpy as np

import admm
from objective import frobenius_objective
from optimizers import support_search


def test_refine_support_before_scoring(monkeypatch, tmp_path):
    monkeypatch.setenv("ADMM_REFINE", "true")
    monkeypatch.setenv("ADMM_DIAGNOSTICS_DIR", str(tmp_path))
    monkeypatch.setattr(admm, "ADMM_DIAGONAL_BOUND", 0.8)
    sigma = np.array([[1., .05], [.05, .1]])
    mask = np.triu(np.ones_like(sigma, dtype=bool))
    omega = np.array([.01, .01])
    start = np.diag([.6, .5])
    monkeypatch.setattr(support_search, "admm_solve", lambda *a, **kw: (start, omega))
    matrix, _, loss = support_search.solve_support_with_restarts(
        sigma, mask, .001, 3200, 1e-7, 1e-5, 1, 0., omega_fixed=omega,
        require_nonzero_diagonal=True,
    )
    assert loss < frobenius_objective(sigma, start, omega)
    assert np.array_equal(matrix != 0, mask)
    assert np.max(abs(np.diag(matrix))) <= .8
    residual = matrix.T @ sigma @ matrix - sigma + np.diag(omega)
    projected = (matrix - 4 * sigma @ matrix @ residual / np.linalg.norm(sigma, 2)**2) * mask
    np.fill_diagonal(projected, np.clip(np.diag(projected), -.8, .8))
    assert np.linalg.norm(matrix - projected) <= 1e-7
