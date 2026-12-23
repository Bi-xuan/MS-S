"""Fit and save an ADMM support path for a supplied empirical covariance."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.compute_objective_curve import (
    atomic_savez_compressed,
    compute_objective_curve,
    parse_admm_beta,
)
from optimizers.nested_search import SEARCH_OPTIONS, NestedCurveResult
from optimizers.support_search import (
    diagonal_omega_is_feasible, resolve_omega_ref, support_edges_from_mask,
)
from scaling_selection import FitSettings


def load_matrix(path, key):
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path) as archive:
            if key in archive.files:
                matrix = archive[key]
            elif len(archive.files) == 1:
                matrix = archive[archive.files[0]]
            else:
                raise ValueError(f"{path} must contain an array named {key!r}.")
    elif suffix == ".npy":
        matrix = np.load(path)
    else:
        matrix = np.loadtxt(path, delimiter="," if suffix == ".csv" else None, ndmin=2)
    if np.iscomplexobj(matrix):
        raise ValueError(f"{path} must contain real values.")
    return np.asarray(matrix, dtype=float)


def run(args):
    if args.num_samples < 2:
        raise ValueError("The original sample count must be at least 2.")
    if min(args.n_jobs, args.max_iter, args.max_restarts) < 1:
        raise ValueError("Worker, iteration and restart counts must be positive.")
    if not np.isfinite(args.radius) or args.radius <= 0:
        raise ValueError("The ADMM radius must be finite and positive.")

    Sigma = load_matrix(args.covariance, "Sigma")
    if (Sigma.ndim != 2 or Sigma.shape[0] != Sigma.shape[1]
            or len(Sigma) < 2 or not np.all(np.isfinite(Sigma))):
        raise ValueError("The covariance must be a finite square matrix of size at least 2.")
    n = len(Sigma)
    if not np.allclose(Sigma, Sigma.T, rtol=0, atol=1e-10 * np.max(np.abs(Sigma))):
        raise ValueError("The covariance must be symmetric.")
    Sigma = Sigma / 2 + Sigma.T / 2
    min_eigenvalue = float(np.linalg.eigvalsh(Sigma)[0])
    if min_eigenvalue <= 0:
        raise ValueError("The covariance must be positive definite for a positive fixed omega.")
    if args.omega_form == "different" and args.omega_ref is not None:
        raise ValueError("OMEGA_REF is a scalar override for OMEGA_FORM=unified.")
    omega_ref = resolve_omega_ref(
        Sigma, args.omega_ref, args.omega_ref is None, args.kappa,
        omega_form=args.omega_form,
    )
    if args.omega_form == "different":
        if np.any(omega_ref <= 0) or not diagonal_omega_is_feasible(Sigma, omega_ref):
            raise ValueError("The noise variances must be positive with diag(omega) <= Sigma.")
    elif not 0 < omega_ref <= min_eigenvalue:
        raise ValueError("OMEGA_REF must be positive and at most the covariance's smallest eigenvalue.")

    prior = np.ones(Sigma.shape, dtype=bool)
    if args.prior_knowledge is not None:
        supplied = load_matrix(args.prior_knowledge, "prior_knowledge_mask")
        if supplied.shape != Sigma.shape or not np.all(np.isin(supplied, [0, 1])):
            raise ValueError("The prior-knowledge matrix must match the covariance shape and contain only 0 and 1.")
        prior = supplied.astype(bool)
        np.fill_diagonal(prior, True)
    allowed_edges = support_edges_from_mask(prior)
    nested = args.search_option != "greedy"
    settings = FitSettings(
        omega_fixed=np.asarray(omega_ref).tolist(), beta=args.beta, max_iter=args.max_iter,
        max_restarts=args.max_restarts, radius=args.radius, require_nonzero_diagonal=True,
    )
    print(f"Covariance: {args.covariance} ({n} x {n}, {args.num_samples} samples)")
    print(f"Prior knowledge: {args.prior_knowledge or 'all positions'}")
    print(f"Search: {args.search_option}, {len(allowed_edges)} allowed off-diagonal entries, {args.n_jobs} workers")
    print(f"Omega form: {args.omega_form}")
    print(f"ADMM settings: {asdict(settings)}")
    if args.warm_start:
        print("ADMM adds the preceding dimension's fit to the Halton starts after D_m=1.")

    def save_curve(result):
        dims, objectives, fallback_dims, fallback_objectives, masks, valid = result
        history = ({"search_state_json": json.dumps(result.search_state, sort_keys=True)}
                   if isinstance(result, NestedCurveResult) else {})
        atomic_savez_compressed(
            args.output, curve_type="empirical_covariance", n=n, Sigma=Sigma,
            num_samples=args.num_samples, prior_knowledge_mask=prior,
            preselected_edges=np.asarray(allowed_edges, dtype=int).reshape(-1, 2),
            omega_ref=omega_ref, omega_form=args.omega_form, kappa=args.kappa,
            fit_omega_ref=args.omega_ref is None,
            fit_settings_json=json.dumps(asdict(settings), sort_keys=True),
            support_scope="all", nested_supports=nested, search_option=args.search_option,
            warm_start=args.warm_start,
            d_m_values=dims, objective_values=objectives, selected_support_masks=masks,
            selected_support_valid=valid, fallback_d_m_values=fallback_dims,
            fallback_objective_values=fallback_objectives,
            selected_lambdas=result.selected_lambdas, selected_omegas=result.selected_omegas,
            **history,
        )

    result = compute_objective_curve(
        Sigma, omega_ref=omega_ref, preselect_edges=allowed_edges, nested_supports=nested,
        search_option=args.search_option, n_jobs=args.n_jobs, beta=settings.beta,
        max_iter=settings.max_iter, tol=settings.tol, zero_tol=settings.zero_tol,
        max_restarts=settings.max_restarts, min_omega=settings.min_omega,
        init_strategy=settings.init_strategy, radius=settings.radius,
        require_nonzero_diagonal=settings.require_nonzero_diagonal, store_fits=True,
        save_callback=save_curve, warm_start=args.warm_start,
    )
    print(f"Saved {np.count_nonzero(result[5])}/{len(result[0])} valid fits to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("covariance", type=Path)
    parser.add_argument("num_samples", type=int)
    parser.add_argument("--prior-knowledge", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--search-option", choices=SEARCH_OPTIONS, default="forward")
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--max-iter", type=int, default=800)
    parser.add_argument("--max-restarts", type=int, default=10)
    parser.add_argument("--warm-start", action="store_true")
    parser.add_argument("--radius", type=float, default=3.75)
    parser.add_argument("--beta", type=parse_admm_beta, default="auto")
    parser.add_argument("--omega-ref", type=float)
    parser.add_argument("--omega-form", choices=("unified", "different"), default="different",
                        help="Shared variance or variances proportional to the covariance diagonal.")
    parser.add_argument("--kappa", type=float, default=0.93)
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, np.linalg.LinAlgError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
