"""Refine a single fixed-noise, triangular support before scoring it."""

import json
import os
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

import admm
from objective import frobenius_objective, omega_matrix


def refine_support(Sigma, mask, fit, prepare, beta, tol, max_iter):
    """Return a verified stationary candidate or reject this support."""
    initial, omega, original = fit
    bound = admm.ADMM_DIAGONAL_BOUND
    target = Sigma - omega_matrix(omega, len(Sigma))
    scale = np.linalg.norm(Sigma, 2) or 1.0
    rows, cols = np.where(mask)
    limits = np.where(rows == cols, bound, np.inf)

    def unpack(x):
        matrix = np.zeros_like(Sigma, dtype=float)
        matrix[mask] = x
        return matrix

    def residual(x):
        matrix = unpack(x)
        return (matrix.T @ Sigma @ matrix - target).ravel() / scale

    def jacobian(x):
        product = Sigma @ unpack(x)
        derivative = np.zeros((len(x), *Sigma.shape))
        derivative[np.arange(len(x)), cols, :] = product[rows, :]
        return (derivative + derivative.transpose(0, 2, 1)).reshape(len(x), -1).T / scale

    def stationarity(matrix):
        gradient = 4 * Sigma @ matrix @ (matrix.T @ Sigma @ matrix - target) / scale**2
        projected = np.clip((matrix - gradient)[mask], -limits, limits)
        return np.linalg.norm(matrix[mask] - projected)

    diagnostics = {}

    def check(iteration, first, second, previous, noise, penalty):
        primal = np.linalg.norm(first - second)
        dual = penalty * np.linalg.norm(second - previous) / scale**2
        diagnostics.update(iteration=iteration, primal=primal, dual=dual)
        return primal <= 1e-6 and dual <= tol and stationarity(first) <= tol

    passed = False
    candidate = initial
    for budget in (0, 600, 2400):
        if budget:
            result = least_squares(
                residual, candidate[mask], jac=jacobian, bounds=(-limits, limits),
                method="trf", x_scale="jac", max_nfev=budget,
                ftol=1e-14, xtol=1e-13, gtol=1e-12,
            )
            candidate = prepare(unpack(result.x), omega)
            if candidate is None:
                break
        elif stationarity(candidate) > tol:
            continue

        diagnostics.clear()
        checked, _ = admm.admm_solve(
            Sigma, mask, beta=beta, max_iter=max_iter, tol=tol, max_restarts=1,
            omega_fixed=omega, initial_lambda=candidate, candidate_transform=prepare,
            stop_when=check,
        )
        if not np.isfinite(checked).all():
            break
        candidate = checked
        loss = frobenius_objective(Sigma, candidate, omega)
        gradient = stationarity(candidate)
        passed = (diagnostics.get("primal", np.inf) <= 1e-6
                  and diagnostics["dual"] <= tol and gradient <= tol
                  and loss <= original and admm.is_stable_lambda(candidate))
        if passed:
            break

    log_dir = os.getenv("ADMM_DIAGNOSTICS_DIR")
    if log_dir:
        record = dict(diagnostics, dimension=int(mask.sum()) - len(mask) + 1,
                      original=float(original), passed=bool(passed), budget=budget)
        if passed:
            record.update(objective=float(loss), projected_gradient=float(gradient))
        with (Path(log_dir) / f"{os.uname().nodename}_{os.getpid()}.jsonl").open("a") as stream:
            print(json.dumps(record), file=stream)
    return (candidate, omega, loss) if passed else None
