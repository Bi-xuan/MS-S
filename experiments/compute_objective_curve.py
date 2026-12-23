"""Compute and save objective curves showing how the optimum changes with D_m."""

import argparse
import json
from itertools import combinations
import tempfile
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from admm import DEFAULT_ADMM_RADIUS, DEFAULT_OMEGA_STAR, fixed_omega_admm_beta
from optimizers.support_search import (
    optimize_lambda, rank_preselected_edges, resolve_omega_ref,
)
from optimizers.nested_search import (
    SEARCH_OPTIONS, CurveResult, NestedCurveResult, compute_forward_backward_nested_curve,
)
from supports.common import off_diagonal_edges, upper_triangular_edges, validate_support_mask
from supports.preselected import normalize_preselected_edges


MIN_LAMBDA_STAR_EDGE_MAGNITUDE = 0.20
MAX_LAMBDA_STAR_EDGE_MAGNITUDE = 0.60


def parse_bool(value):
    normalized = value.strip().lower()
    if normalized in ("1", "true", "yes", "y", "on"):
        return True
    if normalized in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(
        "Expected a boolean value: true/false, yes/no, 1/0, or on/off."
    )


def parse_omega_ref(value):
    normalized = value.strip().lower()
    if normalized in ("none", "null", "free"):
        return None
    return float(value)


def parse_admm_beta(value):
    if value.strip().lower() == "auto":
        return None
    try:
        beta = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("beta must be a finite positive number or 'auto'") from error
    if not np.isfinite(beta) or beta <= 0:
        raise argparse.ArgumentTypeError("beta must be a finite positive number or 'auto'")
    return beta


def empirical_covariance_from_samples(X):
    num_samples = X.shape[0]
    if num_samples < 1:
        raise ValueError("At least one observation is required to compute Sigma_hat.")

    return X.T @ X / num_samples


def sample_empirical_covariance(Sigma, num_samples, seed=None):
    rng = np.random.default_rng(seed)
    num_features = Sigma.shape[0]
    X = rng.multivariate_normal(
        mean=np.zeros(num_features),
        cov=Sigma,
        size=num_samples,
    )
    return empirical_covariance_from_samples(X)


def covariance_from_lambda_star(Lambda_star, omega):
    if omega < 0.0:
        raise ValueError("omega must be nonnegative.")
    if lambda_star_spectral_radius(Lambda_star) >= 1.0:
        raise ValueError(
            "All eigenvalues of Lambda_star must be smaller than 1 in absolute value."
        )

    n = Lambda_star.shape[0]
    system_matrix = np.eye(n * n) - np.kron(Lambda_star.T, Lambda_star.T)
    rhs = (omega * np.eye(n)).reshape(-1, order="F")
    sigma_vec = np.linalg.solve(system_matrix, rhs)
    Sigma = sigma_vec.reshape((n, n), order="F")
    return 0.5 * (Sigma + Sigma.T)


def lambda_star_spectral_radius(Lambda_star):
    return np.max(np.abs(np.linalg.eigvals(Lambda_star)))


def compute_objective_curve(
    Sigma,
    beta=None,
    max_iter=500,
    tol=1e-6,
    zero_tol=1e-5,
    obj_tol=1e-8,
    max_restarts=5,
    fallback_candidates=500,
    fallback_max_fro_norm=0.95,
    random_seed=42,
    fallback_seed=None,
    min_omega=0.0,
    omega_ref=None,
    stop_obj_threshold=1e-6,
    n_jobs=1,
    init_strategy="halton",
    refine_after_fixed_omega=False,
    preselect_edges=None,
    preselect_direction_policy="directed",
    return_metadata=False,
    initial_curve_result=None,
    save_callback=None,
    support_scope="all",
    nested_supports=True,
    fit_omega_ref=False,
    kappa=0.93,
    search_option="forward",
    radius=DEFAULT_ADMM_RADIUS,
    store_fits=False,
    require_nonzero_diagonal=False,
    warm_start=False,
):
    """Fit each dimension, by default along a greedy forward-nested path."""
    if search_option not in SEARCH_OPTIONS:
        raise ValueError(f"search_option must be one of {SEARCH_OPTIONS}.")
    if search_option == "greedy":
        nested_supports = False
    if warm_start and (search_option != "forward" or not nested_supports or refine_after_fixed_omega):
        raise ValueError("Warm starts require the nested forward search without omega refinement.")
    store_fits = store_fits or warm_start
    if search_option == "forward-backward-nested" and not nested_supports:
        raise ValueError("forward-backward-nested requires nested_supports=True.")
    omega_ref = resolve_omega_ref(Sigma, omega_ref, fit_omega_ref, kappa)
    n = Sigma.shape[0]
    if support_scope not in ("all", "upper"):
        raise ValueError("support_scope must be one of ('all', 'upper').")
    if support_scope == "upper" and preselect_edges is not None:
        raise ValueError(
            "support_scope='upper' cannot be combined with preselect_edges."
        )

    if preselect_edges is not None:
        preselect_edges = normalize_preselected_edges(n, preselect_edges)
    allowed_edges = (
        preselect_edges if preselect_edges is not None else
        upper_triangular_edges(n) if support_scope == "upper" else off_diagonal_edges(n)
    )

    if preselect_edges is None:
        if support_scope == "upper":
            max_dm = n * (n - 1) // 2 + 1
        else:
            max_dm = n * (n - 1) + 1
    else:
        max_dm = len(preselect_edges) + 1

    if initial_curve_result is None:
        exact_d_m_values = []
        exact_objective_values = []
        fallback_d_m_values = []
        fallback_objective_values = []
        selected_support_masks = []
        selected_support_valid = []
    else:
        if len(initial_curve_result) == 4:
            (
                initial_d_m_values,
                initial_objective_values,
                initial_fallback_d_m_values,
                initial_fallback_objective_values,
            ) = initial_curve_result
            initial_selected_support_masks = np.zeros(
                (len(initial_d_m_values), n, n),
                dtype=bool,
            )
            initial_selected_support_valid = np.zeros(
                len(initial_d_m_values),
                dtype=bool,
            )
        else:
            (
                initial_d_m_values,
                initial_objective_values,
                initial_fallback_d_m_values,
                initial_fallback_objective_values,
                initial_selected_support_masks,
                initial_selected_support_valid,
            ) = initial_curve_result
        exact_d_m_values = list(initial_d_m_values)
        exact_objective_values = list(initial_objective_values)
        fallback_d_m_values = list(initial_fallback_d_m_values)
        fallback_objective_values = list(initial_fallback_objective_values)
        selected_support_masks = [
            np.array(mask, dtype=bool)
            for mask in initial_selected_support_masks
        ]
        selected_support_valid = [
            bool(valid)
            for valid in initial_selected_support_valid
        ]

    if nested_supports:
        count = len(exact_d_m_values)
        if count > max_dm or not np.array_equal(exact_d_m_values, np.arange(1, count + 1)):
            raise ValueError("Nested recovery requires a contiguous saved dimension prefix starting at D_m=1.")
        if not (len(exact_objective_values) == len(selected_support_masks) == len(selected_support_valid) == count):
            raise ValueError("Nested recovery requires one objective and support mask per saved dimension.")
        previous = np.eye(n, dtype=bool)
        failed = False
        for index, (mask, valid, obj) in enumerate(zip(
            selected_support_masks, selected_support_valid, exact_objective_values,
        )):
            if not valid:
                if not np.isposinf(obj):
                    raise ValueError("Nested recovery requires saved support masks for every finite objective.")
                failed = True
                continue
            if failed or not np.isfinite(obj):
                raise ValueError("A valid nested support cannot follow a failed dimension.")
            mask = validate_support_mask(mask, n, index, allowed_edges)
            if np.any(previous & ~mask):
                raise ValueError("Saved supports are not nested; use nested_supports=False for unrestricted curves.")
            previous = mask

    if search_option == "forward-backward-nested":
        return compute_forward_backward_nested_curve(
            Sigma, allowed_edges, obj_tol=obj_tol,
            initial_curve_result=initial_curve_result, save_callback=save_callback, store_fits=store_fits,
            beta=beta, max_iter=max_iter, tol=tol, zero_tol=zero_tol,
            max_restarts=max_restarts, min_omega=min_omega, omega_ref=omega_ref,
            n_jobs=n_jobs, random_seed=random_seed, init_strategy=init_strategy,
            refine_after_fixed_omega=refine_after_fixed_omega, radius=radius,
            require_nonzero_diagonal=require_nonzero_diagonal,
        )

    selected_lambdas = []
    selected_omegas = []
    if store_fits and initial_curve_result is not None:
        if getattr(initial_curve_result, "selected_lambdas", None) is None:
            raise ValueError("Initial curve does not contain the fitted Lambdas.")
        selected_lambdas.extend(initial_curve_result.selected_lambdas)
        selected_omegas.extend(initial_curve_result.selected_omegas)

    def curve_result():
        arrays = (
            np.array(exact_d_m_values),
            np.array(exact_objective_values),
            np.array(fallback_d_m_values),
            np.array(fallback_objective_values),
            np.array(selected_support_masks, dtype=bool),
            np.array(selected_support_valid, dtype=bool),
        )
        if store_fits:
            return CurveResult(arrays, np.array(selected_lambdas), np.array(selected_omegas))
        return arrays

    completed_d_m_values = set(int(d_m) for d_m in exact_d_m_values)

    for d_m in range(1, max_dm + 1):
        if d_m in completed_d_m_values:
            print(f"Skipping D_m = {d_m}; already present in output file.")
            continue

        print(f"Solving for D_m = {d_m}...")
        np.random.seed(random_seed)
        previous_mask = None
        blocked = nested_supports and d_m > 1 and not selected_support_valid[-1]
        if nested_supports and d_m > 1 and not blocked:
            previous_mask = selected_support_masks[-1]
        if blocked:
            print("  No valid preceding support to extend.")
            solve_result = (None, None, np.inf, {})
        else:
            warm_start_lambda = selected_lambdas[-1] if warm_start and previous_mask is not None else None
            solve_result = optimize_lambda(
                Sigma,
                d_m,
                beta=beta,
                max_iter=max_iter,
                tol=tol,
                zero_tol=zero_tol,
                obj_tol=obj_tol,
                max_restarts=max_restarts,
                min_omega=min_omega,
                omega_ref=omega_ref,
                n_jobs=n_jobs,
                random_seed=random_seed,
                init_strategy=init_strategy,
                refine_after_fixed_omega=refine_after_fixed_omega,
                preselect_edges=preselect_edges,
                preselect_direction_policy=preselect_direction_policy,
                return_metadata=True,
                support_scope=support_scope,
                previous_support_mask=previous_mask,
                radius=radius,
                require_nonzero_diagonal=require_nonzero_diagonal,
                warm_start_lambda=warm_start_lambda,
            )
        Lambda, omega, obj, metadata = solve_result

        if (
            Lambda is None
            or omega is None
            or not np.all(np.isfinite(Lambda))
            or not np.all(np.isfinite(omega))
            or not np.isfinite(obj)
        ):
            print(
                f"  No finite solution was found for D_m = {d_m}; "
                "recording objective = Inf."
            )
            obj, chosen, valid = np.inf, np.zeros((n, n), dtype=bool), False
            if store_fits:
                Lambda = np.full((n, n), np.nan)
                omega = np.full(np.shape(omega_ref), np.nan)
        else:
            chosen = np.array(metadata["selected_support_mask"], dtype=bool)
            if nested_supports:
                chosen = validate_support_mask(chosen, n, d_m - 1, allowed_edges)
                if previous_mask is not None and np.any(previous_mask & ~chosen):
                    raise ValueError("Selected support does not extend the previous dimension.")
            valid = True
            print(f"  Objective = {obj:.6f}")
        exact_d_m_values.append(d_m)
        exact_objective_values.append(obj)
        selected_support_masks.append(chosen)
        selected_support_valid.append(valid)
        if store_fits:
            selected_lambdas.append(Lambda)
            selected_omegas.append(omega)
        completed_d_m_values.add(d_m)
        if save_callback is not None:
            save_callback(curve_result())

    return curve_result()


def lambda_star_for_dimension(
    n,
    support_edges=None,
    offdiag_abs_min=MIN_LAMBDA_STAR_EDGE_MAGNITUDE,
    offdiag_abs_max=MAX_LAMBDA_STAR_EDGE_MAGNITUDE,
):
    if n < 2:
        raise ValueError("n must be at least 2.")
    if not (np.isfinite(offdiag_abs_min) and np.isfinite(offdiag_abs_max)):
        raise ValueError("Off-diagonal absolute-value bounds must be finite.")
    if not (0 < offdiag_abs_min <= offdiag_abs_max):
        raise ValueError(
            "Off-diagonal absolute-value bounds must satisfy 0 < min <= max."
        )

    Lambda_star = np.zeros((n, n))
    diag_values = np.linspace(0.10, 0.55, n)

    np.fill_diagonal(Lambda_star, diag_values)
    if support_edges is None:
        support_edges = tuple((i, n - 1) for i in range(n - 1))
    else:
        support_edges = tuple(support_edges)

    edge_values = np.linspace(0.60, -0.45, len(support_edges))
    edge_values = np.copysign(
        np.clip(np.abs(edge_values), offdiag_abs_min, offdiag_abs_max),
        edge_values,
    )
    for (i, j), value in zip(support_edges, edge_values):
        if not (0 <= i < j < n):
            raise ValueError(
                "Lambda_star support edges must be strictly upper triangular."
            )
        Lambda_star[i, j] = value
    return Lambda_star


def indexed_upper_support(n, true_dimension, support_index):
    """Return one lexicographically indexed strict-upper true support."""

    if not (1 <= true_dimension <= n * (n - 1) // 2 + 1):
        raise ValueError(
            "true_dimension must be between 1 and "
            f"{n * (n - 1) // 2 + 1}."
        )

    supports = tuple(
        combinations(upper_triangular_edges(n), true_dimension - 1)
    )
    if not (0 <= support_index < len(supports)):
        raise ValueError(
            f"support_index must be between 0 and {len(supports) - 1} "
            f"for n={n} and true_dimension={true_dimension}."
        )
    return supports[support_index]


def output_path_for_dimension(output_path, n, add_suffix):
    if not add_suffix:
        return output_path

    stem, dot, extension = output_path.rpartition(".")
    if not dot:
        return f"{output_path}_n{n}"
    return f"{stem}_n{n}.{extension}"


def atomic_savez_compressed(output_path, **arrays):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            np.savez_compressed(temp_file, **arrays)
        temp_path.replace(output_path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def save_curve_result(
    output_path,
    curve_type,
    n,
    Lambda_star,
    Sigma,
    omega_star,
    omega_ref,
    random_seed,
    solve_seed,
    fallback_seed,
    num_samples,
    stop_obj_threshold,
    preselect_k,
    preselect_direction_policy,
    preselected_edges,
    preselected_scores,
    curve_result,
    support_scope="all",
    lambda_star_support_index=-1,
    lambda_star_dimension=None,
    lambda_star_support_edges=None,
    nested_supports=True,
    fit_settings=None,
    fit_omega_ref=False,
    kappa=0.93,
    lambda_star_offdiag_abs_min=MIN_LAMBDA_STAR_EDGE_MAGNITUDE,
    lambda_star_offdiag_abs_max=MAX_LAMBDA_STAR_EDGE_MAGNITUDE,
    search_option="forward",
):
    if len(curve_result) == 4:
        (
            d_m_values,
            objective_values,
            fallback_d_m_values,
            fallback_objective_values,
        ) = curve_result
        selected_support_masks = np.zeros((len(d_m_values), n, n), dtype=bool)
        selected_support_valid = np.zeros(len(d_m_values), dtype=bool)
    else:
        (
            d_m_values,
            objective_values,
            fallback_d_m_values,
            fallback_objective_values,
            selected_support_masks,
            selected_support_valid,
        ) = curve_result

    atomic_savez_compressed(
        output_path,
        curve_type=curve_type,
        n=n,
        Lambda_star=Lambda_star,
        lambda_star_min_edge_magnitude=lambda_star_offdiag_abs_min,
        lambda_star_max_edge_magnitude=lambda_star_offdiag_abs_max,
        lambda_star_support_index=lambda_star_support_index,
        lambda_star_dimension=(
            1 + np.count_nonzero(Lambda_star - np.diag(np.diag(Lambda_star)))
            if lambda_star_dimension is None
            else lambda_star_dimension
        ),
        lambda_star_support_edges=np.array(
            [] if lambda_star_support_edges is None else lambda_star_support_edges,
            dtype=int,
        ),
        Sigma=Sigma,
        omega_star=omega_star,
        omega_ref=omega_ref,
        fit_omega_ref=fit_omega_ref,
        kappa=kappa,
        random_seed=random_seed,
        solve_seed=solve_seed,
        fallback_seed=fallback_seed,
        num_samples=num_samples,
        stop_obj_threshold=stop_obj_threshold,
        support_scope=support_scope,
        nested_supports=nested_supports,
        search_option=search_option,
        preselect_k=-1 if preselect_k is None else preselect_k,
        preselect_direction_policy=preselect_direction_policy,
        preselected_edges=np.array(
            [] if preselected_edges is None else preselected_edges,
            dtype=int,
        ),
        preselected_scores=np.array(
            [] if preselected_scores is None else preselected_scores,
            dtype=float,
        ),
        d_m_values=d_m_values,
        objective_values=objective_values,
        selected_support_masks=selected_support_masks,
        selected_support_valid=selected_support_valid,
        fallback_d_m_values=fallback_d_m_values,
        fallback_objective_values=fallback_objective_values,
        **({"fit_settings_json": json.dumps(fit_settings, sort_keys=True)}
           if fit_settings is not None else {}),
        **({"search_state_json": json.dumps(curve_result.search_state, sort_keys=True, allow_nan=False)}
           if isinstance(curve_result, NestedCurveResult) else {}),
    )


def load_existing_curve_result(
    output_path,
    expected_curve_type,
    expected_n,
    expected_metadata=None,
):
    output_path = Path(output_path)
    if not output_path.exists():
        return None

    with np.load(output_path, allow_pickle=True) as data:
        curve_type = data["curve_type"].item()
        n = int(data["n"])
        if curve_type != expected_curve_type or n != expected_n:
            raise ValueError(
                f"Refusing to resume from {output_path}: expected "
                f"curve_type={expected_curve_type!r}, n={expected_n}, but found "
                f"curve_type={curve_type!r}, n={n}."
            )

        if expected_metadata is not None:
            for key, expected_value in expected_metadata.items():
                if key in data:
                    actual_value = data[key].item()
                elif key == "preselect_k" and expected_value == -1:
                    actual_value = -1
                elif key == "preselect_direction_policy":
                    actual_value = "directed"
                elif key == "support_scope" and expected_value == "all":
                    actual_value = "all"
                elif key == "nested_supports":
                    # Files predating this option used independent support searches.
                    actual_value = False
                elif key == "search_option":
                    # Older curves used the existing forward/independent loop.
                    actual_value = "forward"
                elif key == "fit_settings_json":
                    # Legacy curves have no fitting metadata. Bootstrap selection
                    # independently verifies every observed candidate refit.
                    continue
                elif key == "fit_omega_ref" and expected_value is False:
                    actual_value = False
                elif (key == "lambda_star_max_edge_magnitude"
                      and expected_value == MAX_LAMBDA_STAR_EDGE_MAGNITUDE):
                    # Curves saved before this option used the same upper bound.
                    actual_value = MAX_LAMBDA_STAR_EDGE_MAGNITUDE
                else:
                    raise ValueError(
                        f"Refusing to resume from {output_path}: missing "
                        f"metadata field {key!r}."
                    )
                if actual_value != expected_value:
                    raise ValueError(
                        f"Refusing to resume from {output_path}: expected "
                        f"{key}={expected_value!r}, but found {actual_value!r}."
                    )

        d_m_values = data["d_m_values"]
        objective_values = data["objective_values"]
        if len(d_m_values) != len(objective_values):
            raise ValueError(
                f"Refusing to resume from {output_path}: d_m_values and "
                "objective_values have different lengths."
            )
        if "selected_support_masks" in data:
            selected_support_masks = data["selected_support_masks"].copy()
        else:
            selected_support_masks = np.zeros(
                (len(d_m_values), expected_n, expected_n),
                dtype=bool,
            )
        if "selected_support_valid" in data:
            selected_support_valid = data["selected_support_valid"].copy()
        else:
            selected_support_valid = np.zeros(len(d_m_values), dtype=bool)
        if len(selected_support_masks) != len(d_m_values):
            raise ValueError(
                f"Refusing to resume from {output_path}: selected_support_masks "
                "and d_m_values have different lengths."
            )
        if len(selected_support_valid) != len(d_m_values):
            raise ValueError(
                f"Refusing to resume from {output_path}: selected_support_valid "
                "and d_m_values have different lengths."
            )

        result = (
            d_m_values.copy(),
            objective_values.copy(),
            data["fallback_d_m_values"].copy(),
            data["fallback_objective_values"].copy(),
            selected_support_masks,
            selected_support_valid,
        )
        if "search_state_json" in data:
            return NestedCurveResult(result, json.loads(str(data["search_state_json"].item())))
        return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Compute objective curves and save NPZ data for later plotting."
    )
    parser.add_argument(
        "--given-output",
        default="experiments/output/objective_curve_given_sigma.npz",
        help="Path to save computed curve data for the given Sigma.",
    )
    parser.add_argument(
        "--sigma-hat-output",
        default="experiments/output/objective_curve_sigma_hat_from_given_sigma.npz",
        help="Path to save computed curve data for Sigma_hat built from the given Sigma.",
    )
    parser.add_argument(
        "--curve",
        choices=["both", "sigma_given", "sigma_hat"],
        default="both",
        help=(
            "Which objective curve to compute. Use 'both' to compute the "
            "given-Sigma and Sigma_hat curves."
        ),
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=100,
        help="Number of i.i.d. Gaussian observations used to build Sigma_hat.",
    )
    parser.add_argument(
        "--fallback-candidates",
        type=int,
        default=500,
        help="Deprecated; failed D_m solves are now recorded as Inf.",
    )
    parser.add_argument(
        "--stop-obj-threshold",
        type=float,
        default=1e-6,
        help="Deprecated; all D_m values are now computed and saved.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Number of worker processes for support-level parallelism.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Base seed used to derive all random seeds in the experiment.",
    )
    parser.add_argument(
        "--init-strategy",
        choices=["halton", "random"],
        default="halton",
        help="ADMM initialization strategy.",
    )
    parser.add_argument(
        "--max-restarts",
        type=int,
        default=5,
        help="Number of ADMM initializations to try per support.",
    )
    parser.add_argument(
        "--beta",
        type=parse_admm_beta,
        default=None,
        help="Fixed ADMM penalty or 'auto' to use the default penalty rule.",
    )
    parser.add_argument(
        "--admm-radius",
        type=float,
        default=DEFAULT_ADMM_RADIUS,
        help=f"Spectral-norm radius for choosing fixed-omega ADMM beta (default: {DEFAULT_ADMM_RADIUS}).",
    )
    parser.add_argument(
        "--refine-after-fixed-omega",
        type=parse_bool,
        default=True,
        help=(
            "Whether to rerun ADMM with free omega after fixed-omega support "
            "selection."
        ),
    )
    parser.add_argument(
        "--omega-star",
        type=float,
        default=DEFAULT_OMEGA_STAR,
        help=(
            "Omega used to generate the population covariance from Lambda_star "
            f"(default: {DEFAULT_OMEGA_STAR})."
        ),
    )
    parser.add_argument(
        "--omega-ref",
        type=parse_omega_ref,
        default=1.0,
        help=(
            "Reference omega value for fixed-omega support selection. "
            "Use none for free-omega support selection."
        ),
    )
    parser.add_argument(
        "--fit-omega-ref",
        type=parse_bool,
        default=False,
        help="With --omega-ref none, set omega_ref from Sigma_hat's smallest eigenvalue.",
    )
    parser.add_argument(
        "--kappa",
        type=float,
        default=0.93,
        help="Multiplier for the fitted omega_ref (default: 0.93).",
    )
    parser.add_argument(
        "--lambda-star-dims",
        type=int,
        nargs="+",
        default=[4],
        help="Dimensions of Lambda_star to compute.",
    )
    parser.add_argument(
        "--lambda-star-offdiag-abs-min",
        type=float,
        default=MIN_LAMBDA_STAR_EDGE_MAGNITUDE,
        help="Minimum absolute value of nonzero Lambda_star off-diagonal entries (default: 0.20).",
    )
    parser.add_argument(
        "--lambda-star-offdiag-abs-max",
        type=float,
        default=MAX_LAMBDA_STAR_EDGE_MAGNITUDE,
        help="Maximum absolute value of nonzero Lambda_star off-diagonal entries (default: 0.60).",
    )
    parser.add_argument(
        "--lambda-star-dimension",
        type=int,
        default=None,
        help=(
            "True model dimension D_m for an indexed upper-triangular "
            "Lambda_star support. Defaults to the matrix dimension."
        ),
    )
    parser.add_argument(
        "--lambda-star-support-index",
        type=int,
        default=None,
        help=(
            "Zero-based lexicographic index of the upper-triangular true "
            "support. When omitted, use the project's original last-column "
            "support."
        ),
    )
    parser.add_argument(
        "--support-scope",
        choices=["all", "upper"],
        default="all",
        help=(
            "Candidate positions for support search. 'upper' uses "
            "only entries strictly above the diagonal."
        ),
    )
    parser.add_argument(
        "--nested-supports",
        type=parse_bool,
        default=True,
        help=(
            "Require each support to extend the preceding dimension's selected "
            "support by one edge (default: true). Use false for independent searches."
        ),
    )
    parser.add_argument(
        "--search-option", choices=SEARCH_OPTIONS, default="forward",
        help=("Support search algorithm. forward-backward-nested revisits earlier "
              "choices and rebuilds a nested prefix after every accepted correction. "
              "greedy searches all supports within the selected scope independently "
              "at each dimension, overriding --nested-supports to false."),
    )
    parser.add_argument(
        "--preselect-k",
        type=int,
        default=None,
        help=(
            "If set, screen all directed off-diagonal positions and restrict "
            "support search to the top k positions."
        ),
    )
    parser.add_argument(
        "--preselect-direction-policy",
        choices=["directed", "both_per_pair"],
        default="directed",
        help=(
            "How to convert directed one-edge screening scores into retained "
            "preselected positions."
        ),
    )
    parser.add_argument(
        "--return-metadata",
        type=parse_bool,
        default=False,
        help=(
            "Deprecated; selected-support metadata is now collected "
            "automatically."
        ),
    )
    return parser.parse_args(argv)


def preselect_edges_for_sigma(
    Sigma,
    args,
    solve_seed,
    omega_ref,
    min_omega=0.0,
    max_iter=800,
    tol=1e-7,
):
    if args.preselect_k is None:
        return None, None

    n = Sigma.shape[0]
    lambda_min_sigma = np.min(np.linalg.eigvalsh(Sigma))
    omega_upper = (
        lambda_min_sigma if omega_ref is not None else lambda_min_sigma - 1e-3
    )
    if args.preselect_direction_policy == "both_per_pair":
        max_edges = n * (n - 1) // 2
    else:
        max_edges = n * (n - 1)

    if not (1 <= args.preselect_k <= max_edges):
        raise ValueError(f"--preselect-k must be between 1 and {max_edges}.")

    print(
        "Preselecting off-diagonal positions: "
        f"k={args.preselect_k} of {max_edges}, "
        f"policy={args.preselect_direction_policy}"
    )
    selected_edges, selected_scores = rank_preselected_edges(
        Sigma,
        args.preselect_k,
        beta=args.beta,
        max_iter=max_iter,
        tol=tol,
        max_restarts=args.max_restarts,
        min_omega=min_omega,
        omega_fixed=omega_ref,
        omega_upper=omega_upper,
        n_jobs=args.n_jobs,
        random_seed=solve_seed,
        init_strategy=args.init_strategy,
        direction_policy=args.preselect_direction_policy,
        radius=args.admm_radius,
    )
    print(f"  Best one-edge screening objective: {selected_scores[0]:.6f}")
    print(f"  Worst retained screening objective: {selected_scores[-1]:.6f}")
    return selected_edges, selected_scores


def run_experiment(args, n, add_output_suffix):
    if args.search_option == "greedy":
        args.nested_supports = False
    if args.search_option == "forward-backward-nested" and not args.nested_supports:
        raise ValueError("--search-option forward-backward-nested requires --nested-supports true.")
    if args.support_scope == "upper" and args.preselect_k is not None:
        raise ValueError(
            "--support-scope upper cannot be combined with --preselect-k; "
            "preselection continues to screen all directed positions."
        )

    given_solve_seed = args.random_seed
    given_fallback_seed = args.random_seed + 1
    sigma_hat_sample_seed = args.random_seed + 2
    sigma_hat_solve_seed = args.random_seed + 3
    sigma_hat_fallback_seed = args.random_seed + 4

    true_dimension = (
        n if args.lambda_star_dimension is None else args.lambda_star_dimension
    )
    if args.lambda_star_support_index is None:
        if args.lambda_star_dimension is not None and true_dimension != n:
            raise ValueError(
                "--lambda-star-dimension requires "
                "--lambda-star-support-index unless it equals n."
            )
        lambda_star_support_index = -1
        lambda_star_support_edges = tuple(
            (i, n - 1) for i in range(n - 1)
        )
    else:
        lambda_star_support_index = args.lambda_star_support_index
        lambda_star_support_edges = indexed_upper_support(
            n,
            true_dimension,
            lambda_star_support_index,
        )
    Lambda_star = lambda_star_for_dimension(
        n, lambda_star_support_edges,
        offdiag_abs_min=args.lambda_star_offdiag_abs_min,
        offdiag_abs_max=args.lambda_star_offdiag_abs_max,
    )
    omega_star = args.omega_star
    omega_ref = args.omega_ref

    lambda_star_radius = lambda_star_spectral_radius(Lambda_star)
    if lambda_star_radius >= 1.0:
        raise ValueError(
            "All eigenvalues of Lambda_star must be smaller than 1 "
            "in absolute value."
        )

    Sigma_given = covariance_from_lambda_star(Lambda_star, omega_star)
    Sigma_hat_given = None
    if args.fit_omega_ref:
        Sigma_hat_given = sample_empirical_covariance(
            Sigma_given, num_samples=args.num_samples, seed=sigma_hat_sample_seed,
        )
    omega_ref = resolve_omega_ref(
        Sigma_hat_given if args.fit_omega_ref else Sigma_given,
        omega_ref, args.fit_omega_ref, args.kappa,
    )

    given_output = output_path_for_dimension(
        args.given_output,
        n,
        add_output_suffix,
    )
    sigma_hat_output = output_path_for_dimension(
        args.sigma_hat_output,
        n,
        add_output_suffix,
    )

    print(f"\n=== Lambda_star dimension n = {n} ===")
    print("Lambda_star:")
    print(Lambda_star)
    print(f"Lambda_star true dimension: {true_dimension}")
    print(f"Lambda_star support index: {lambda_star_support_index}")
    print(f"Lambda_star support edges: {lambda_star_support_edges}")
    print(f"Spectral radius of Lambda_star: {lambda_star_radius:.6f}")
    print(f"omega_star: {omega_star:.6f}")
    if omega_ref is None and args.refine_after_fixed_omega:
        raise SystemExit(
            "Error: --omega-ref none conflicts with "
            "--refine-after-fixed-omega true. Set "
            "--refine-after-fixed-omega false for free-omega support search."
        )
    print(f"omega_ref for support selection: {omega_ref}")
    if args.beta is not None:
        print(f"ADMM beta override: {args.beta:.6g}")
    fit_settings = dict(
        omega_fixed=None if args.refine_after_fixed_omega else omega_ref,
        beta=args.beta, radius=args.admm_radius, max_iter=800, tol=1e-7, zero_tol=1e-5,
        max_restarts=args.max_restarts, min_omega=0.0,
        init_strategy=args.init_strategy,
    )
    print(f"support_scope: {args.support_scope}")
    print(f"nested_supports: {args.nested_supports}")
    print(f"search_option: {args.search_option}")

    print("Given Sigma:")
    print(Sigma_given)
    compute_sigma_given = args.curve in ("both", "sigma_given")
    compute_sigma_hat = args.curve in ("both", "sigma_hat")

    if compute_sigma_given:
        if args.beta is None and omega_ref is not None:
            print(f"Given-Sigma ADMM beta: {fixed_omega_admm_beta(Sigma_given, omega_ref, args.admm_radius):.6g}")
        given_existing_curve = load_existing_curve_result(
            given_output,
            "given_sigma",
            n,
            expected_metadata={
                "omega_star": omega_star,
                "omega_ref": omega_ref,
                "fit_omega_ref": args.fit_omega_ref,
                **({"kappa": args.kappa} if args.fit_omega_ref else {}),
                "random_seed": args.random_seed,
                "solve_seed": given_solve_seed,
                "fallback_seed": given_fallback_seed,
                "num_samples": -1,
                "stop_obj_threshold": args.stop_obj_threshold,
                "support_scope": args.support_scope,
                "nested_supports": args.nested_supports,
                "search_option": args.search_option,
                "fit_settings_json": json.dumps(fit_settings, sort_keys=True),
                "lambda_star_min_edge_magnitude": args.lambda_star_offdiag_abs_min,
                "lambda_star_max_edge_magnitude": args.lambda_star_offdiag_abs_max,
                **(
                    {
                        "lambda_star_support_index": lambda_star_support_index,
                        "lambda_star_dimension": true_dimension,
                    }
                    if args.lambda_star_support_index is not None
                    else {}
                ),
                "preselect_k": -1 if args.preselect_k is None else args.preselect_k,
                **(
                    {
                        "preselect_direction_policy": (
                            args.preselect_direction_policy
                        )
                    }
                    if args.preselect_k is not None
                    else {}
                ),
            },
        )
        if given_existing_curve is not None:
            print(f"Resuming given-Sigma curve data from {given_output}")

        given_preselected_edges, given_preselected_scores = preselect_edges_for_sigma(
            Sigma_given,
            args,
            given_solve_seed,
            omega_ref,
            max_iter=800,
            tol=1e-7,
        )

        def save_given_curve(curve_result):
            save_curve_result(
                given_output,
                "given_sigma",
                n,
                Lambda_star,
                Sigma_given,
                omega_star,
                omega_ref,
                args.random_seed,
                given_solve_seed,
                given_fallback_seed,
                -1,
                args.stop_obj_threshold,
                args.preselect_k,
                args.preselect_direction_policy,
                given_preselected_edges,
                given_preselected_scores,
                curve_result,
                support_scope=args.support_scope,
                nested_supports=args.nested_supports,
                search_option=args.search_option,
                fit_settings=fit_settings,
                fit_omega_ref=args.fit_omega_ref,
                kappa=args.kappa,
                lambda_star_support_index=lambda_star_support_index,
                lambda_star_dimension=true_dimension,
                lambda_star_support_edges=lambda_star_support_edges,
                lambda_star_offdiag_abs_min=args.lambda_star_offdiag_abs_min,
                lambda_star_offdiag_abs_max=args.lambda_star_offdiag_abs_max,
            )

        given_curve = compute_objective_curve(
            Sigma_given,
            beta=args.beta,
            max_iter=800,
            tol=1e-7,
            max_restarts=args.max_restarts,
            fallback_candidates=args.fallback_candidates,
            random_seed=given_solve_seed,
            fallback_seed=given_fallback_seed,
            omega_ref=omega_ref,
            stop_obj_threshold=args.stop_obj_threshold,
            n_jobs=args.n_jobs,
            init_strategy=args.init_strategy,
            refine_after_fixed_omega=args.refine_after_fixed_omega,
            preselect_edges=given_preselected_edges,
            preselect_direction_policy=args.preselect_direction_policy,
            return_metadata=args.return_metadata,
            initial_curve_result=given_existing_curve,
            save_callback=save_given_curve,
            support_scope=args.support_scope,
            nested_supports=args.nested_supports,
            search_option=args.search_option,
            radius=args.admm_radius,
        )
        save_given_curve(given_curve)
        print(f"Saved given-Sigma curve data to {given_output}")
    else:
        print("Skipping given-Sigma curve because --curve sigma_hat was selected.")

    if not compute_sigma_hat:
        print("Skipping Sigma_hat curve because --curve sigma_given was selected.")
        return

    if Sigma_hat_given is None:
        Sigma_hat_given = sample_empirical_covariance(
            Sigma_given, num_samples=args.num_samples, seed=sigma_hat_sample_seed,
        )

    print("\nEmpirical covariance Sigma_hat from given Sigma:")
    print(Sigma_hat_given)
    if args.beta is None and omega_ref is not None:
        print(f"Sigma_hat ADMM beta: {fixed_omega_admm_beta(Sigma_hat_given, omega_ref, args.admm_radius):.6g}")
    sigma_hat_existing_curve = load_existing_curve_result(
        sigma_hat_output,
        "sigma_hat_from_given_sigma",
        n,
        expected_metadata={
            "omega_star": omega_star,
            "omega_ref": omega_ref,
            "fit_omega_ref": args.fit_omega_ref,
            **({"kappa": args.kappa} if args.fit_omega_ref else {}),
            "random_seed": args.random_seed,
            "solve_seed": sigma_hat_solve_seed,
            "fallback_seed": sigma_hat_fallback_seed,
            "num_samples": args.num_samples,
            "stop_obj_threshold": args.stop_obj_threshold,
            "support_scope": args.support_scope,
            "nested_supports": args.nested_supports,
            "search_option": args.search_option,
            "fit_settings_json": json.dumps(fit_settings, sort_keys=True),
            "lambda_star_min_edge_magnitude": args.lambda_star_offdiag_abs_min,
            "lambda_star_max_edge_magnitude": args.lambda_star_offdiag_abs_max,
            **(
                {
                    "lambda_star_support_index": lambda_star_support_index,
                    "lambda_star_dimension": true_dimension,
                }
                if args.lambda_star_support_index is not None
                else {}
            ),
            "preselect_k": -1 if args.preselect_k is None else args.preselect_k,
            **(
                {"preselect_direction_policy": args.preselect_direction_policy}
                if args.preselect_k is not None
                else {}
            ),
        },
    )
    if sigma_hat_existing_curve is not None:
        print(f"Resuming Sigma_hat curve data from {sigma_hat_output}")

    sigma_hat_preselected_edges, sigma_hat_preselected_scores = preselect_edges_for_sigma(
        Sigma_hat_given,
        args,
        sigma_hat_solve_seed,
        omega_ref,
        max_iter=800,
        tol=1e-7,
    )

    def save_sigma_hat_curve(curve_result):
        save_curve_result(
            sigma_hat_output,
            "sigma_hat_from_given_sigma",
            n,
            Lambda_star,
            Sigma_hat_given,
            omega_star,
            omega_ref,
            args.random_seed,
            sigma_hat_solve_seed,
            sigma_hat_fallback_seed,
            args.num_samples,
            args.stop_obj_threshold,
            args.preselect_k,
            args.preselect_direction_policy,
            sigma_hat_preselected_edges,
            sigma_hat_preselected_scores,
            curve_result,
            support_scope=args.support_scope,
            nested_supports=args.nested_supports,
            search_option=args.search_option,
            lambda_star_support_index=lambda_star_support_index,
            fit_settings=fit_settings,
            fit_omega_ref=args.fit_omega_ref,
            kappa=args.kappa,
            lambda_star_dimension=true_dimension,
            lambda_star_support_edges=lambda_star_support_edges,
            lambda_star_offdiag_abs_min=args.lambda_star_offdiag_abs_min,
            lambda_star_offdiag_abs_max=args.lambda_star_offdiag_abs_max,
        )

    sigma_hat_curve = compute_objective_curve(
        Sigma_hat_given,
        beta=args.beta,
        max_iter=800,
        tol=1e-7,
        max_restarts=args.max_restarts,
        fallback_candidates=args.fallback_candidates,
        random_seed=sigma_hat_solve_seed,
        fallback_seed=sigma_hat_fallback_seed,
        omega_ref=omega_ref,
        stop_obj_threshold=args.stop_obj_threshold,
        n_jobs=args.n_jobs,
        init_strategy=args.init_strategy,
        refine_after_fixed_omega=args.refine_after_fixed_omega,
        preselect_edges=sigma_hat_preselected_edges,
        preselect_direction_policy=args.preselect_direction_policy,
        return_metadata=args.return_metadata,
        initial_curve_result=sigma_hat_existing_curve,
        save_callback=save_sigma_hat_curve,
        support_scope=args.support_scope,
        nested_supports=args.nested_supports,
        search_option=args.search_option,
        radius=args.admm_radius,
    )
    save_sigma_hat_curve(sigma_hat_curve)
    print(f"Saved Sigma_hat curve data to {sigma_hat_output}")


if __name__ == "__main__":
    args = parse_args()
    if args.omega_star < 0.0:
        raise SystemExit("Error: --omega-star must be nonnegative.")
    if args.omega_ref is None and not args.fit_omega_ref and args.refine_after_fixed_omega:
        raise SystemExit(
            "Error: --omega-ref none conflicts with "
            "--refine-after-fixed-omega true. Set "
            "--refine-after-fixed-omega false for free-omega support search."
        )

    for index, n in enumerate(args.lambda_star_dims):
        run_experiment(args, n, add_output_suffix=index > 0)
