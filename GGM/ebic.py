"""Foygel and Drton (2010), equations (1)-(2) and Section 3.1.

https://proceedings.neurips.cc/paper_files/paper/2010/file/072b030ba126b2f4b2374f342be9ed44-Paper.pdf
"""

import numpy as np


def _refit(corr, mask, tol, max_iter):
    """Maximize log det K - tr(corr K) by exact row/column updates."""
    p = len(corr)
    k = np.eye(p)
    free = mask | mask.T
    rows = np.arange(p)
    blocks = []
    for j in rows:
        other = rows[rows != j]
        neighbors = np.flatnonzero(free[j, other])
        if neighbors.size:
            blocks.append((j, other, neighbors, other[neighbors]))

    for _ in range(max_iter):
        for j, other, neighbors, nodes in blocks:
            # For fixed A=K[-j,-j], b=K[N,j], B=inv(A)[N,N], the
            # Schur complement K[j,j]-b.T@B@b must equal 1/corr[j,j]=1.
            # Substitution gives the normal equations B@b = -corr[N,j].
            a_inv = np.linalg.inv(k[np.ix_(other, other)])
            b = np.linalg.solve(a_inv[np.ix_(neighbors, neighbors)], -corr[nodes, j])
            k[nodes, j] = k[j, nodes] = b
            k[j, j] = 1. - b @ corr[nodes, j]

        # At the constrained MLE the covariance agrees with the sample
        # covariance on the diagonal and every allowed edge.
        error = np.max(np.abs((np.linalg.inv(k) - corr)[free]))
        if error <= tol:
            np.linalg.cholesky(k)
            return k, error
    raise RuntimeError(f"Constrained Gaussian MLE did not converge in {max_iter} sweeps "
                       f"(normalized score residual {error:g}).")


def select_ebic(sigma, num_samples, support_masks, gammas=(0., .5, 1.), *,
                tol=1e-11, max_iter=1000):
    """Select Gaussian precision graphs from a path of upper-triangular masks.

    sigma is the sample covariance with divisor num_samples. Diagonals must
    be included. Each distinct mask is refitted without an L1 penalty.
    Scores have shape (n_gammas, n_candidates). candidate_index maps each
    path point to its candidate, and selected_index is per gamma. Ties favor
    fewer edges, then the first occurrence. A failed fit stops selection.
    """
    s = np.asarray(sigma, dtype=float)
    masks = np.asarray(support_masks)
    gammas = np.asarray(gammas, dtype=float)
    if (s.ndim != 2 or not s.size or s.shape[0] != s.shape[1]
            or not np.isfinite(s).all() or not np.allclose(s, s.T, rtol=1e-12, atol=1e-14)
            or np.any(s.diagonal() <= 0)):
        raise ValueError("sigma must be finite and symmetric with positive variances.")
    if (isinstance(num_samples, bool) or not isinstance(num_samples, (int, np.integer))
            or num_samples < 1):
        raise ValueError("num_samples must be a positive integer.")
    if (masks.ndim != 3 or not len(masks) or masks.shape[1:] != s.shape
            or not np.isin(masks, [0, 1]).all() or np.any(np.tril(masks, -1))
            or not np.diagonal(masks, axis1=1, axis2=2).all()):
        raise ValueError("Expected upper-triangular support_masks with all diagonals included.")
    if (gammas.ndim != 1 or not len(gammas) or not np.isfinite(gammas).all()
            or np.any((gammas < 0) | (gammas > 1))):
        raise ValueError("gammas must be a nonempty vector in [0, 1].")
    if (not np.isfinite(tol) or tol <= 0 or isinstance(max_iter, bool)
            or not isinstance(max_iter, (int, np.integer)) or max_iter < 1):
        raise ValueError("Require finite tol > 0 and positive integer max_iter.")

    p = len(s)
    scale = np.sqrt(s.diagonal())
    corr = s / np.outer(scale, scale)
    if np.linalg.eigvalsh(corr)[0] < -1e-10:
        raise ValueError("sigma must be positive semidefinite.")
    # Preserve order of first appearance, even if a graph later reappears.
    _, first, inverse = np.unique(masks.reshape(len(masks), -1), axis=0,
                                  return_index=True, return_inverse=True)
    order = np.argsort(first)
    candidate_index = np.argsort(order)[inverse.ravel()]
    candidates = masks[first[order]].astype(bool)
    counts = np.count_nonzero(candidates, axis=(1, 2)) - p
    theta = np.empty(candidates.shape, dtype=float)
    errors = np.empty(len(candidates))
    for i, mask in enumerate(candidates):
        k, errors[i] = _refit(corr, mask, tol, max_iter)
        theta[i] = k / np.outer(scale, scale)

    loglik = .5 * num_samples * (np.linalg.slogdet(theta)[1] - np.sum(s * theta, axis=(1, 2)))
    penalty = (np.log(num_samples) + 4 * gammas[:, None] * np.log(p)) * counts
    scores = -2 * loglik + penalty
    selected = np.array([np.lexsort((counts, row))[0] for row in scores])
    return dict(gammas=gammas, candidate_index=candidate_index,
                support_masks=candidates, edge_counts=counts, precisions=theta,
                score_residuals=errors, log_likelihood=loglik, penalties=penalty,
                scores=scores, selected_index=selected, selected_masks=candidates[selected],
                selected_precisions=theta[selected])
