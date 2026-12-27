"""Graphical lasso by Friedman, Hastie and Tibshirani (2008), section 2.

https://doi.org/10.1093/biostatistics/kxm045
"""

import numpy as np


def _lasso(gram, target, beta, rho, atol, max_iter):
    """Solve (2.4) in place by cyclic soft thresholding, starting at beta."""
    for step in range(max_iter + 1):
        residual = target - gram @ beta
        active = beta != 0
        # Check the subgradient on all coordinates, including inactive ones.
        violation = np.abs(residual) - rho
        violation[active] = np.abs(residual[active] - rho * np.sign(beta[active]))
        if violation.max() <= atol:
            return
        if step == max_iter:
            break
        for i in np.flatnonzero(active | (violation > 0)):
            partial = target[i] - gram[i] @ beta + gram[i, i] * beta[i]
            beta[i] = np.sign(partial) * max(abs(partial) - rho, 0.) / gram[i, i]
    raise RuntimeError(f"Lasso subproblem did not converge at rho={rho:g} "
                       f"within {max_iter} iterations.")


def _fit_glasso(s, rho, *, tol, max_iter, inner_max_iter):
    """Fit one penalty, including diagonal entries in the L1 norm."""
    p = len(s)
    if rho == 0:
        if np.linalg.matrix_rank(s) < p:
            raise ValueError("rho=0 requires a nonsingular empirical covariance.")
        theta = np.linalg.inv(s)
        return (theta + theta.T) * .5

    w = s + rho * np.eye(p)
    off_diag = np.abs(s[np.triu_indices(p, 1)])
    if not off_diag.size or rho >= off_diag.max():
        return np.diag(1. / w.diagonal())

    # Store each column's lasso coefficients for reuse on the next sweep.
    beta = np.zeros_like(w)
    atol = tol * off_diag.mean()
    for _ in range(max_iter):
        previous = w.copy()
        for j in range(p):
            others = np.arange(p) != j
            gram = w[np.ix_(others, others)]
            b = beta[others, j]
            _lasso(gram, s[others, j], b, rho, atol * .1, inner_max_iter)
            beta[others, j] = b
            w[others, j] = w[j, others] = gram @ b

        if np.mean(np.abs(w - previous)) <= atol:
            # Equations (2.13)-(2.14) preserve exact zeros in the lasso fits.
            diagonal = 1. / (w.diagonal() - np.sum(w * beta, axis=0))
            theta = -beta * diagonal
            np.fill_diagonal(theta, diagonal)
            return (theta + theta.T) * .5
    raise RuntimeError(f"Graphical lasso did not converge at rho={rho:g} "
                       f"within {max_iter} sweeps.")


def glasso_path(samples, rho_grid=None, *, n_rhos=50, rho_min_ratio=.01,
                assume_centered=True, zero_tol=1e-8, tol=1e-7,
                max_iter=100, inner_max_iter=10000):
    """Estimate a Gaussian graphical model for each regularization value.

    Rows of samples are observations, columns are variables. The default
    assumes a known zero mean, S = X.T @ X / n. Set assume_centered=False
    to subtract column means before computing S. Minimize
    tr(S @ Theta) - logdet(Theta) + rho * sum(abs(Theta)) over positive
    definite precision matrices, penalizing the diagonal as in the paper.

    Supply a nonempty 1D rho_grid of nonnegative penalties in any order.
    Zero requires full-rank S. By default use n_rhos log-spaced points from
    max(abs(S_ij), i != j) down to rho_min_ratio times that value. For a
    diagonal S use the largest variance (or 1 for all-zero data) as the start.

    Return a dict with the 1D rho_grid, symmetric precisions and Boolean
    support_masks of shape (n_penalties, p, p), and support_edges, a list of
    (n_edges, 2) arrays. Masks are upper triangular with diagonal included.
    Edges are zero-based pairs i < j with abs(Theta_ij) > zero_tol.
    Repeated supports are retained.
    A RuntimeError identifies the penalty if a solver does not converge.
    """
    x = np.asarray(samples, dtype=float)
    if x.ndim != 2 or min(x.shape) == 0 or not np.isfinite(x).all():
        raise ValueError("samples must be a nonempty finite (n, p) matrix.")
    for name, value in (("n_rhos", n_rhos), ("max_iter", max_iter),
                        ("inner_max_iter", inner_max_iter)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if not 0 < rho_min_ratio <= 1:
        raise ValueError("rho_min_ratio must be in (0, 1].")
    if not np.isfinite(tol) or tol <= 0 or not np.isfinite(zero_tol) or zero_tol < 0:
        raise ValueError("tol must be positive and zero_tol nonnegative, both finite.")

    if not assume_centered:
        x = x - x.mean(axis=0)
    s = x.T @ x / len(x)
    p = len(s)
    if rho_grid is None:
        rho_max = np.abs(s[np.triu_indices(p, 1)]).max(initial=0.)
        start = rho_max or s.diagonal().max() or 1.
        rho_grid = np.geomspace(start, start * rho_min_ratio, n_rhos)
    else:
        rho_grid = np.asarray(rho_grid, dtype=float)
        if (rho_grid.ndim != 1 or not rho_grid.size or not np.isfinite(rho_grid).all()
                or np.any(rho_grid < 0)):
            raise ValueError("rho_grid must be a nonempty vector of finite nonnegative values.")

    precisions = np.empty((len(rho_grid), p, p))
    for k, rho in enumerate(rho_grid):
        precisions[k] = _fit_glasso(s, rho, tol=tol, max_iter=max_iter,
                                    inner_max_iter=inner_max_iter)
    masks = np.triu(np.abs(precisions) > zero_tol)
    indices = np.arange(p)
    masks[:, indices, indices] = True
    edges = [np.argwhere(np.triu(mask, 1)) for mask in masks]
    return dict(rho_grid=rho_grid, precisions=precisions, support_masks=masks,
                support_edges=edges)
