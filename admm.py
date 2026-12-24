"""ADMM solver and simulation helpers for Lambda/omega covariance models."""

import argparse
import os
import numpy as np

from objective import omega_matrix


DEFAULT_OMEGA_STAR = 0.1
DEFAULT_ADMM_RADIUS = 3.75
DEFAULT_ADMM_TOL = 1e-7
STABILITY_MARGIN = 1e-8
ADMM_DIAGONAL_BOUND = float(os.getenv("ADMM_DIAGONAL_BOUND", "0.999999"))
if not 0 < ADMM_DIAGONAL_BOUND < 1:
    raise ValueError("ADMM_DIAGONAL_BOUND must lie strictly between zero and one.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run the standalone ADMM demonstration."
    )
    parser.add_argument(
        "--omega-star",
        type=float,
        default=DEFAULT_OMEGA_STAR,
        help=(
            "Omega used to generate the synthetic covariance in Test 6 "
            f"(default: {DEFAULT_OMEGA_STAR})."
        ),
    )
    return parser.parse_args(argv)


def van_der_corput(index, base):
    value = 0.0
    factor = 1.0 / base

    while index > 0:
        value += factor * (index % base)
        index //= base
        factor /= base

    return value


def first_primes(count):
    primes = []
    candidate = 2

    while len(primes) < count:
        is_prime = True
        for prime in primes:
            if prime * prime > candidate:
                break
            if candidate % prime == 0:
                is_prime = False
                break

        if is_prime:
            primes.append(candidate)

        candidate += 1

    return primes


def halton_point(index, dim):
    primes = first_primes(dim)
    return np.array([
        van_der_corput(index, base)
        for base in primes
    ])


def impose_support(M, mask):
    M_out = M.copy()
    M_out[~mask] = 0.0
    return M_out


def threshold_lambda(Lambda, zero_tol):
    Lambda_thr = Lambda.copy()
    Lambda_thr[np.abs(Lambda_thr) < zero_tol] = 0.0
    return Lambda_thr


def update_omega(Sigma, Lambda, omega_upper=None):
    n = Sigma.shape[0]
    residual = Sigma - Lambda.T @ Sigma @ Lambda
    omega = max(np.trace(residual) / n, 0.0)
    if omega_upper is not None:
        omega = min(omega, omega_upper)
    return omega


def covariance_from_lambda_star(Lambda_star, omega):
    if np.any(np.asarray(omega) < 0.0):
        raise ValueError("omega must be nonnegative.")
    if lambda_star_spectral_radius(Lambda_star) >= 1.0:
        raise ValueError(
            "All eigenvalues of Lambda_star must be smaller than 1 in absolute value."
        )

    n = Lambda_star.shape[0]
    system_matrix = np.eye(n * n) - np.kron(Lambda_star.T, Lambda_star.T)
    rhs = omega_matrix(omega, n).reshape(-1, order="F")
    sigma_vec = np.linalg.solve(system_matrix, rhs)
    Sigma = sigma_vec.reshape((n, n), order="F")
    return 0.5 * (Sigma + Sigma.T)


def lambda_star_spectral_radius(Lambda_star):
    return np.max(np.abs(np.linalg.eigvals(Lambda_star)))


def is_stable_lambda(Lambda):
    """Require a spectral radius strictly below one, with a numeric margin."""
    if not np.all(np.isfinite(Lambda)):
        return False
    try:
        return lambda_star_spectral_radius(Lambda) < 1.0 - STABILITY_MARGIN
    except np.linalg.LinAlgError:
        return False


def sample_lambda_star_from_mask(mask, target_spectral_radius=0.5, seed=0):
    if target_spectral_radius >= 1.0:
        raise ValueError("target_spectral_radius must be smaller than 1.")
    if target_spectral_radius <= 0.0:
        raise ValueError("target_spectral_radius must be positive.")
    if not np.any(mask):
        raise ValueError("Lambda_star_mask must contain at least one True entry.")

    rng = np.random.default_rng(seed)
    Lambda_star = np.zeros(mask.shape)
    Lambda_star[mask] = rng.normal(size=np.count_nonzero(mask))
    spectral_radius = lambda_star_spectral_radius(Lambda_star)
    if spectral_radius == 0.0:
        raise ValueError("Cannot scale Lambda_star with zero spectral radius.")

    Lambda_star *= target_spectral_radius / spectral_radius
    return Lambda_star


def is_finite_state(*arrays):
    return all(np.all(np.isfinite(arr)) for arr in arrays)


def initialize_admm_state(n, support_mask, restart_index, init_strategy):
    if init_strategy == "halton":
        point = halton_point(restart_index + 1, n * n)
        init = 2.0 * (point.reshape(n, n) - 0.5)
        L1 = impose_support(init, support_mask)
        L2 = impose_support(init.copy(), support_mask)
        return L1, L2

    if init_strategy == "random":
        L1 = impose_support(np.random.randn(n, n), support_mask)
        L2 = impose_support(np.random.randn(n, n), support_mask)
        return L1, L2

    raise ValueError(
        "init_strategy must be one of {'halton', 'random'}."
    )


def fixed_omega_admm_beta(Sigma, omega, radius=DEFAULT_ADMM_RADIUS):
    """Choose beta from the joint gradient bound on a spectral-norm ball."""
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("ADMM radius must be finite and positive.")

    sigma_norm = np.linalg.norm(Sigma, ord=2)
    residual_norm = np.linalg.norm(Sigma - omega_matrix(omega, len(Sigma)), ord=2)
    lipschitz_bound = 6.0 * sigma_norm**2 * radius**2 + 2.0 * sigma_norm * residual_norm
    return float(1.1 * max(1.0, 3.0 * lipschitz_bound))


def solve_on_support(system, rhs, column_rows, diagonal_bound=None):
    """Minimize each supported column quadratic, optionally bounding its diagonal."""
    result = np.zeros_like(rhs)
    for column, rows in enumerate(column_rows):
        if rows.size:
            block = system[np.ix_(rows, rows)]
            column_rhs = rhs[rows, column]
            coefficients = np.linalg.solve(block, column_rhs)
            if diagonal_bound is not None:
                diagonal_index = np.flatnonzero(rows == column)
                if diagonal_index.size and abs(coefficients[diagonal_index[0]]) > diagonal_bound:
                    index = diagonal_index[0]
                    coefficients[index] = np.clip(coefficients[index], -diagonal_bound, diagonal_bound)
                    free = np.arange(len(rows)) != index
                    if np.any(free):
                        coefficients[free] = np.linalg.solve(
                            block[np.ix_(free, free)],
                            column_rhs[free] - block[free, index] * coefficients[index],
                        )
            result[rows, column] = coefficients
    return result


def admm_solve(
    Sigma,
    support_mask,
    beta=None,
    max_iter=500,
    tol=DEFAULT_ADMM_TOL,
    max_restarts=3,
    omega_fixed=None,
    omega_upper=None,
    init_strategy="halton",
    init_offset=0,
    radius=DEFAULT_ADMM_RADIUS,
    *,
    consensus_tol=1e-6,
    zero_tol=1e-5,
    stop_when=None,
    initial_lambda=None,
    candidate_transform=None,
):
    """Fit a support with automatic beta for fixed omega unless explicitly supplied.

    A fixed omega can be a scalar or one variance per feature.

    For triangular supports, impose a stable diagonal bound on both ADMM
    blocks. Stop when the current consensus residual is below consensus_tol,
    the scaled dual residual and the scaled projected objective gradient are
    below tol. The search retains the best stable feasible iterate, including
    a supplied warm start, even if a restart reaches the iteration limit.

    If provided, stop_when(iteration, L1, L2, previous_L2, omega, beta)
    replaces the default stopping rule. The callback receives read-only inputs
    by convention and the iteration count starts at one for each restart.
    A supplied initial_lambda replaces the first restart's initialization.
    An optional candidate_transform(Lambda, omega) adapts the matrix to the
    caller's scoring convention (e.g. thresholding), or returns None if it
    is inadmissible. It does not change the ADMM iterates themselves.
    """
    n = Sigma.shape[0]
    if omega_fixed is not None:
        omega_fixed = np.asarray(omega_fixed, dtype=float)
        if not np.all(np.isfinite(omega_fixed)) or np.any(omega_fixed < 0.0):
            raise ValueError("omega_fixed must be finite and nonnegative.")
        omega_matrix(omega_fixed, n)  # Validate scalar or vector shape.
        if omega_fixed.ndim == 0:
            omega_fixed = float(omega_fixed)
    if omega_upper is not None and omega_upper < 0.0:
        raise ValueError("omega_upper must be nonnegative.")

    if initial_lambda is not None:
        initial_lambda = np.asarray(initial_lambda, dtype=float)
        if initial_lambda.shape != (n, n) or not np.all(np.isfinite(initial_lambda)):
            raise ValueError("initial_lambda must be a finite matrix matching Sigma.")
        initial_lambda = impose_support(initial_lambda, support_mask)
    identity = np.eye(n)
    if beta is None:
        beta = 1.0 if omega_fixed is None else fixed_omega_admm_beta(Sigma, omega_fixed, radius)
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("ADMM beta must be finite and positive.")
    penalty = beta * identity
    column_rows = tuple(np.flatnonzero(column) for column in support_mask.T)
    triangular = not (np.any(np.tril(support_mask, -1)) and np.any(np.triu(support_mask, 1)))
    diagonal_bound = ADMM_DIAGONAL_BOUND if triangular else None
    objective_scale = float(np.linalg.norm(Sigma, ord=2) ** 2) or 1.0
    best_Lambda = None
    best_omega = None
    best_obj = np.inf

    def consider_candidate(Lambda, omega):
        nonlocal best_Lambda, best_omega, best_obj
        candidate = Lambda if candidate_transform is None else candidate_transform(Lambda, omega)
        if candidate is None or not is_finite_state(candidate, omega):
            return
        if candidate.shape != support_mask.shape or np.any(candidate[~support_mask]):
            return
        if triangular:
            if np.any(np.abs(np.diag(candidate)) > diagonal_bound):
                return
        elif not is_stable_lambda(candidate):
            return
        residual = Sigma - candidate.T @ Sigma @ candidate - omega * identity
        obj = np.linalg.norm(residual, 'fro') ** 2
        if np.isfinite(obj) and obj < best_obj:
            best_Lambda = candidate.copy()
            best_omega = omega
            best_obj = obj

    for restart_index in range(max_restarts):
        # Initialize
        if restart_index == 0 and initial_lambda is not None:
            L1, L2 = initial_lambda.copy(), initial_lambda.copy()
        else:
            L1, L2 = initialize_admm_state(
                n,
                support_mask,
                init_offset + restart_index,
                init_strategy,
            )
        if triangular:
            np.fill_diagonal(L1, np.clip(np.diag(L1), -diagonal_bound, diagonal_bound))
            np.fill_diagonal(L2, np.clip(np.diag(L2), -diagonal_bound, diagonal_bound))
        alpha = np.zeros((n, n))
        omega = 0.0 if omega_fixed is None else omega_fixed
        if restart_index == 0 and initial_lambda is not None:
            if omega_fixed is None:
                omega = update_omega(Sigma, L1, omega_upper)
            consider_candidate(L1, omega)

        for iteration in range(1, max_iter + 1):
            L2_prev = L2

            try:
                # Multiplication by the identity forms either diagonal noise covariance.
                target = Sigma - omega * identity
                # Update Lambda_1
                SL2 = Sigma @ L2
                A1 = 2 * SL2 @ SL2.T + penalty
                B1 = 2 * SL2 @ target - alpha + beta * L2
                L1 = solve_on_support(A1, B1, column_rows, diagonal_bound)

                # Update Lambda_2
                SL1 = Sigma @ L1
                A2 = 2 * SL1 @ SL1.T + penalty
                B2 = 2 * SL1 @ target + alpha + beta * L1
                L2 = solve_on_support(A2, B2, column_rows, diagonal_bound)
            except np.linalg.LinAlgError:
                break

            if omega_fixed is None:
                omega = update_omega(Sigma, L1, omega_upper=omega_upper)

            if not is_finite_state(L1, L2, alpha, omega):
                break

            # Update dual variable
            alpha = alpha + beta * (L1 - L2)

            if not is_finite_state(alpha):
                break

            consider_candidate(L1, omega)

            # Check convergence
            if stop_when is not None:
                if stop_when(iteration, L1, L2, L2_prev, omega, beta):
                    break
            else:
                primal = np.linalg.norm(L1 - L2, 'fro')
                dual = beta * np.linalg.norm(L2 - L2_prev, 'fro') / objective_scale
                if primal <= consensus_tol and dual <= tol:
                    residual = L1.T @ Sigma @ L1 - Sigma + omega * identity
                    gradient = 4 * Sigma @ L1 @ residual / objective_scale
                    projected = impose_support(L1 - gradient, support_mask)
                    if triangular:
                        np.fill_diagonal(projected, np.clip(np.diag(projected), -diagonal_bound, diagonal_bound))
                    if np.linalg.norm(L1 - projected, 'fro') <= tol:
                        break

    if best_Lambda is not None:
        return best_Lambda, best_omega

    nan_matrix = np.full((n, n), np.nan)
    return nan_matrix, np.full(n, np.nan) if np.ndim(omega_fixed) else np.nan

# Example usage and test case
if __name__ == "__main__":
    args = parse_args()
    if args.omega_star < 0.0:
        raise SystemExit("Error: --omega-star must be nonnegative.")

    np.random.seed(42)
    n = 3

    # Build a random SPD matrix as Sigma
    A = np.random.randn(n, n)
    Sigma = A @ A.T / n

    # ── Test 1: full support (all entries free) ──────────────────────────────
    # With no support restriction, ADMM should reduce the objective significantly
    print("=" * 50)
    print("Test 1: full support")
    full_mask = np.ones((n, n), dtype=bool)
    L1, omega = admm_solve(Sigma, full_mask)
    residual = Sigma - L1.T @ Sigma @ L1 - omega * np.eye(n)
    obj = np.linalg.norm(residual, 'fro') ** 2
    print(f"  Objective value : {obj:.8f}")
    print(f"  omega           : {omega:.6f}")
    print(f"  Lambda:\n{L1}")
    print(f"  Residual norm   : {np.linalg.norm(residual, 'fro'):.8f}")

    # ── Test 2: diagonal-only support ────────────────────────────────────────
    # Lambda is forced to be diagonal; checks impose_support is working
    print("=" * 50)
    print("Test 2: diagonal-only support")
    diag_mask = np.eye(n, dtype=bool)
    L1, omega = admm_solve(Sigma, diag_mask)
    # Verify off-diagonal entries are exactly zero
    off_diag_max = np.max(np.abs(L1 - np.diag(np.diag(L1))))
    residual = Sigma - L1.T @ Sigma @ L1 - omega * np.eye(n)
    obj = np.linalg.norm(residual, 'fro') ** 2
    print(f"  Objective value    : {obj:.8f}")
    print(f"  omega              : {omega:.6f}")
    print(f"  Max off-diag in L1 : {off_diag_max:.2e}  (should be 0)")
    print(f"  Lambda:\n{L1}")

    # ── Test 3: zero Sigma edge case ─────────────────────────────────────────
    # If Sigma = 0, the objective is omega^2 * n, minimized at omega = 0
    print("=" * 50)
    print("Test 3: Sigma = 0")
    Sigma_zero = np.zeros((n, n))
    full_mask = np.ones((n, n), dtype=bool)
    L1, omega = admm_solve(Sigma_zero, full_mask)
    print(f"  omega (should be ~0) : {omega:.6f}")
    print(f"  Lambda:\n{L1}")

    # ── Test 4: convergence check ─────────────────────────────────────────────
    # Run with a tight tolerance and confirm L1 ≈ L2 at convergence (primal feasibility)
    print("=" * 50)
    print("Test 4: primal feasibility at convergence")
    A = np.random.randn(n, n)
    Sigma = A @ A.T / n

    # Patch admm_solve temporarily to also return L2
    L1 = np.zeros((n, n))
    L2 = np.zeros((n, n))
    alpha = np.zeros((n, n))
    omega = 0.0
    beta = 1.0
    for _ in range(500):
        L1_prev = L1.copy()
        SL2 = Sigma @ L2
        A1 = 2 * SL2 @ SL2.T + beta * np.eye(n)
        B1 = 2 * SL2 @ (Sigma - omega * np.eye(n)) - alpha + beta * L2
        L1 = np.linalg.solve(A1, B1)
        SL1 = Sigma @ L1
        A2 = 2 * SL1 @ SL1.T + beta * np.eye(n)
        B2 = 2 * SL1 @ (Sigma - omega * np.eye(n)) + alpha + beta * L1
        L2 = np.linalg.solve(A2, B2)
        omega = update_omega(Sigma, L1)
        alpha = alpha + beta * (L1 - L2)
        if np.linalg.norm(L1 - L1_prev, 'fro') < 1e-6:
            break
    primal_residual = np.linalg.norm(L1 - L2, 'fro')
    print(f"  ||L1 - L2||_F (should be ~0) : {primal_residual:.2e}")

    # ── Test 5: solve with a given support ───────────────────────────────────
    # Use a fixed support mask and verify the returned Lambda respects it.
    print("=" * 50)
    print("Test 5: check result with given support")
    B = np.array([[1.2, 0.1, 0.3],
                  [0.4, 1.0, 0.2],
                  [0.2, 0.5, 0.9]])
    Sigma = B @ B.T / n
    given_support = np.array([[1, 1, 0],
                              [0, 1, 0],
                              [0, 1, 1]], dtype=bool)
    L1, omega = admm_solve(Sigma, given_support)
    outside_support_max = np.max(np.abs(L1[~given_support]))
    residual = Sigma - L1.T @ Sigma @ L1 - omega * np.eye(n)
    obj = np.linalg.norm(residual, 'fro') ** 2
    print(f"  Given support mask:\n{given_support.astype(int)}")
    print(f"  Objective value         : {obj:.8f}")
    print(f"  omega                   : {omega:.6f}")
    print(f"  Max entry outside mask  : {outside_support_max:.2e}  (should be 0)")
    print(f"  Lambda:\n{L1}")

    # ── Test 6: solve with Sigma generated from Lambda_star ──────────────────
    # Use the Lambda_star-style support: diagonal plus edges into variable 4.
    print("=" * 50)
    print("Test 6: Sigma generated from Lambda_star with given support")
    n = 4
    Lambda_star_mask = np.array([
        [1, 0, 0, 1],
        [0, 1, 0, 1],
        [0, 0, 1, 1],
        [0, 0, 0, 1],
    ], dtype=bool)
    Lambda_star = sample_lambda_star_from_mask(
        Lambda_star_mask,
        target_spectral_radius=0.9,
        seed=0,
    )
    omega_star = args.omega_star

    lambda_star_radius = lambda_star_spectral_radius(Lambda_star)
    if lambda_star_radius >= 1.0:
        raise ValueError(
            "All eigenvalues of Lambda_star must be smaller than 1 "
            "in absolute value."
        )

    Sigma = covariance_from_lambda_star(Lambda_star, omega_star)

    true_residual = Sigma - Lambda_star.T @ Sigma @ Lambda_star - omega_star * np.eye(n)
    true_obj = np.linalg.norm(true_residual, 'fro') ** 2
    identity_residual = Sigma - np.eye(n).T @ Sigma @ np.eye(n)
    identity_obj = np.linalg.norm(identity_residual, 'fro') ** 2

    np.random.seed(42)
    L1, omega = admm_solve(
        Sigma,
        Lambda_star_mask,
        max_iter=2000,
        tol=1e-9,
        max_restarts=10,
    )
    outside_support_max = np.max(np.abs(L1[~Lambda_star_mask]))
    residual = Sigma - L1.T @ Sigma @ L1 - omega * np.eye(n)
    obj = np.linalg.norm(residual, 'fro') ** 2
    print(f"  Lambda_star:\n{Lambda_star}")
    print(f"  omega_star             : {omega_star:.6f}")
    print(f"  True objective value   : {true_obj:.8e}")
    print(f"  Identity objective     : {identity_obj:.8e}")
    print(f"  Generated Sigma:\n{Sigma}")
    print(f"  Given support mask:\n{Lambda_star_mask.astype(int)}")
    print(f"  Objective value         : {obj:.8f}")
    print(f"  omega                   : {omega:.6f}")
    print(f"  Max entry outside mask  : {outside_support_max:.2e}  (should be 0)")
    print(f"  Lambda:\n{L1}")
