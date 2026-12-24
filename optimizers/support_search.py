"""Search over support masks and optimize Lambda for each candidate support."""

import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from math import comb

import numpy as np

from admm import DEFAULT_ADMM_RADIUS, DEFAULT_ADMM_TOL, admm_solve, is_stable_lambda, threshold_lambda
from objective import frobenius_objective
from shared_executor import iter_shared_results, shared_executor_enabled
from supports.common import (
    off_diagonal_edges, support_mask_from_edges, upper_triangular_edges,
    validate_support_mask,
)
from supports.exact import get_all_supports, get_upper_triangular_supports
from supports.preselected import (
    count_preselected_supports,
    get_preselected_supports,
    normalize_preselected_edges,
)

PRESELECT_DIRECTION_POLICIES = ("directed", "both_per_pair")
SUPPORT_SCOPES = ("all", "upper")


def resolve_omega_ref(Sigma_hat, omega_ref=None, fit_omega_ref=False, kappa=0.93,
                      omega_form="unified"):
    """Return the fixed reference, or None when omega is fitted by ADMM."""
    if fit_omega_ref:
        if omega_ref is not None:
            raise ValueError("fit_omega_ref=True requires omega_ref=None.")
        if not np.isfinite(kappa) or not (0.0 < kappa <= 1.0):
            raise ValueError("kappa must be finite and in (0, 1].")
        if omega_form == "different":
            variances = np.diag(Sigma_hat)
            if np.any(variances <= 0):
                raise ValueError("Different noise variances require positive marginal variances.")
            scales = np.sqrt(variances)
            correlation = Sigma_hat / np.outer(scales, scales)
            omega_ref = kappa * np.linalg.eigvalsh(correlation)[0] * variances
        elif omega_form == "unified":
            omega_ref = float(kappa * np.linalg.eigvalsh(Sigma_hat)[0])
        else:
            raise ValueError("omega_form must be unified or different.")

    if omega_ref is not None:
        omega_ref = np.asarray(omega_ref, dtype=float)
        if omega_ref.ndim != 0 and omega_ref.shape != (len(Sigma_hat),):
            raise ValueError("omega_ref must be a scalar or a vector of length n.")
        if not np.all(np.isfinite(omega_ref)) or np.any(omega_ref < 0.0):
            raise ValueError("omega_ref must be finite and nonnegative.")
        if omega_ref.ndim == 0:
            omega_ref = float(omega_ref)
    return omega_ref


def diagonal_omega_is_feasible(Sigma, omega):
    """Check diag(omega) <= Sigma in correlation coordinates."""
    variances = np.diag(Sigma)
    if np.any(variances <= 0):
        return False
    scales = np.sqrt(variances)
    difference = Sigma / np.outer(scales, scales) - np.diag(omega / variances)
    return np.linalg.eigvalsh(difference)[0] >= -1e-12


def support_edges_from_mask(mask):
    n = mask.shape[0]
    return [
        (i, j)
        for i in range(n)
        for j in range(n)
        if i != j and mask[i, j]
    ]


def is_finite_candidate(Lambda, omega, obj):
    return (
        np.all(np.isfinite(Lambda))
        and np.all(np.isfinite(omega))
        and np.isfinite(obj)
    )


def satisfies_hard_constraints(
    omega,
    min_omega,
    omega_upper=None,
):
    if np.any(np.asarray(omega) < min_omega):
        return False

    if omega_upper is not None and np.any(np.asarray(omega) > omega_upper):
        return False

    return True


def print_optimization_result(Lambda, omega, obj):
    if Lambda is None or omega is None or not np.isfinite(obj):
        print("No candidate satisfied the hard constraints.")
        return

    print(f"Best objective: {obj:.6f}")
    print(f"Best omega:     {omega:.6f}" if np.ndim(omega) == 0 else f"Best omega:     {omega}")
    print(f"Best Lambda:\n{Lambda}")


def solve_support_with_restarts(
    Sigma,
    mask,
    beta,
    max_iter,
    tol,
    zero_tol,
    max_restarts,
    min_omega,
    omega_fixed=None,
    omega_upper=None,
    init_strategy="halton",
    radius=DEFAULT_ADMM_RADIUS,
    require_nonzero_diagonal=False,
    warm_start_lambda=None,
):
    runs = []

    def prepare_candidate(Lambda, omega):
        if not np.all(np.isfinite(Lambda)) or not np.all(np.isfinite(omega)):
            return None
        Lambda_thr = threshold_lambda(Lambda, zero_tol)
        if require_nonzero_diagonal:
            diagonal = np.diag(Lambda)
            if np.any(diagonal == 0):
                return None
            # Threshold optional edges without dropping mandatory coefficients.
            np.fill_diagonal(Lambda_thr, diagonal)
        if not satisfies_hard_constraints(omega, min_omega, omega_upper=omega_upper):
            return None
        return Lambda_thr

    for restart_index in range(max_restarts + (warm_start_lambda is not None)):
        Lambda, omega = admm_solve(
            Sigma,
            mask,
            beta=beta,
            max_iter=max_iter,
            tol=tol,
            max_restarts=1,
            omega_fixed=omega_fixed,
            omega_upper=omega_upper,
            init_strategy=init_strategy,
            init_offset=restart_index,
            radius=radius,
            zero_tol=zero_tol,
            initial_lambda=warm_start_lambda if restart_index == max_restarts else None,
            candidate_transform=prepare_candidate,
        )
        Lambda_thr = prepare_candidate(Lambda, omega)
        if Lambda_thr is None:
            continue
        obj = frobenius_objective(Sigma, Lambda_thr, omega)

        if not is_finite_candidate(Lambda_thr, omega, obj) or not is_stable_lambda(Lambda_thr):
            continue

        runs.append((Lambda_thr, omega, obj))

    if not runs:
        return None

    best = min(runs, key=lambda run: run[2])
    if os.environ.get("ADMM_REFINE") == "true" and omega_fixed is not None:
        if not np.any(np.tril(mask, -1)) or not np.any(np.triu(mask, 1)):
            from optimizers.refinement import refine_support

            return refine_support(Sigma, mask, best, prepare_candidate, beta, tol, max_iter)
    return best


def solve_support_worker(task):
    (
        support_index,
        Sigma,
        mask,
        beta,
        max_iter,
        tol,
        zero_tol,
        max_restarts,
        min_omega,
        omega_fixed,
        omega_upper,
        radius,
        require_nonzero_diagonal,
        warm_start_lambda,
        seed,
        init_strategy,
    ) = task

    if seed is not None:
        np.random.seed(seed)

    result = solve_support_with_restarts(
        Sigma,
        mask,
        beta=beta,
        max_iter=max_iter,
        tol=tol,
        zero_tol=zero_tol,
        max_restarts=max_restarts,
        min_omega=min_omega,
        omega_fixed=omega_fixed,
        omega_upper=omega_upper,
        init_strategy=init_strategy,
        radius=radius,
        require_nonzero_diagonal=require_nonzero_diagonal,
        warm_start_lambda=warm_start_lambda,
    )

    return support_index, mask, result


def iter_parallel_support_results(tasks, max_workers):
    if shared_executor_enabled():
        yield from iter_shared_results(solve_support_worker, tasks, max_pending=max_workers)
        return
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        task_iter = iter(tasks)
        pending = set()

        for _ in range(max_workers):
            try:
                pending.add(executor.submit(solve_support_worker, next(task_iter)))
            except StopIteration:
                break

        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)

            for future in done:
                yield future.result()

                try:
                    pending.add(executor.submit(solve_support_worker, next(task_iter)))
                except StopIteration:
                    pass


def update_best_support(
    best_Lambda,
    best_omega,
    best_obj,
    best_mask,
    mask,
    result,
    obj_tol,
):
    if result is None:
        return best_Lambda, best_omega, best_obj, best_mask

    Lambda, omega, obj = result

    if best_Lambda is None or obj < best_obj - obj_tol:
        return Lambda.copy(), omega, obj, mask.copy()

    return best_Lambda, best_omega, best_obj, best_mask


def validate_preselect_direction_policy(direction_policy):
    if direction_policy not in PRESELECT_DIRECTION_POLICIES:
        raise ValueError(
            "preselect_direction_policy must be one of "
            f"{PRESELECT_DIRECTION_POLICIES}."
        )


def validate_support_scope(support_scope):
    if support_scope not in SUPPORT_SCOPES:
        raise ValueError(f"support_scope must be one of {SUPPORT_SCOPES}.")


def select_preselected_edge_scores(
    edge_scores,
    preselect_k,
    direction_policy="directed",
):
    """Select directed edges from one-edge scores under the chosen policy."""
    validate_preselect_direction_policy(direction_policy)

    if preselect_k is None:
        raise ValueError("preselect_k must be set.")

    sorted_scores = sorted(edge_scores, key=lambda item: (item[1], item[0]))
    if direction_policy == "directed":
        max_edges = len(sorted_scores)
        if not (1 <= preselect_k <= max_edges):
            raise ValueError(f"preselect_k must be between 1 and {max_edges}.")
        return sorted_scores[:preselect_k]

    pair_scores = {}
    for edge, score in sorted_scores:
        pair = tuple(sorted(edge))
        pair_scores.setdefault(pair, []).append((edge, score))

    ranked_pairs = sorted(
        pair_scores.values(),
        key=lambda pair_entries: (pair_entries[0][1], pair_entries[0][0]),
    )
    max_pairs = len(ranked_pairs)
    if not (1 <= preselect_k <= max_pairs):
        raise ValueError(f"preselect_k must be between 1 and {max_pairs}.")

    selected = []
    for pair_entries in ranked_pairs[:preselect_k]:
        selected.extend(pair_entries)
    return selected


def rank_preselected_edges(
    Sigma,
    preselect_k,
    beta=None,
    max_iter=500,
    tol=DEFAULT_ADMM_TOL,
    zero_tol=1e-5,
    max_restarts=3,
    min_omega=1e-8,
    omega_fixed=None,
    omega_upper=None,
    n_jobs=1,
    random_seed=None,
    init_strategy="halton",
    direction_policy="directed",
    radius=DEFAULT_ADMM_RADIUS,
    require_nonzero_diagonal=False,
):
    """Rank directed off-diagonal edges by their one-edge support objective."""
    n = Sigma.shape[0]
    edges = off_diagonal_edges(n)

    validate_preselect_direction_policy(direction_policy)
    if direction_policy == "directed":
        max_preselect_k = len(edges)
    else:
        max_preselect_k = n * (n - 1) // 2

    if preselect_k is None:
        raise ValueError("preselect_k must be set.")
    if not (1 <= preselect_k <= max_preselect_k):
        raise ValueError(f"preselect_k must be between 1 and {max_preselect_k}.")

    def iter_preselection_tasks():
        for edge_index, edge in enumerate(edges):
            yield (
                edge_index,
                Sigma,
                support_mask_from_edges(n, [edge]),
                beta,
                max_iter,
                tol,
                zero_tol,
                max_restarts,
                min_omega,
                omega_fixed,
                omega_upper,
                radius,
                require_nonzero_diagonal,
                None,
                None if random_seed is None else random_seed + edge_index,
                init_strategy,
            )

    if n_jobs is None:
        max_workers = os.cpu_count() or 1
    else:
        max_workers = n_jobs

    if max_workers is not None and max_workers < 1:
        raise ValueError("n_jobs must be positive or None.")

    if max_workers == 1 and not shared_executor_enabled():
        edge_results = map(solve_support_worker, iter_preselection_tasks())
    else:
        edge_results = iter_parallel_support_results(
            iter_preselection_tasks(),
            max_workers,
        )

    edge_scores = []
    for edge_index, _, result in edge_results:
        obj = np.inf if result is None else result[2]
        edge_scores.append((edges[edge_index], obj))

    selected = select_preselected_edge_scores(
        edge_scores,
        preselect_k,
        direction_policy=direction_policy,
    )
    return [edge for edge, _ in selected], [score for _, score in selected]


def optimize_lambda(
    Sigma,
    D_m,
    beta=None,
    max_iter=500,
    tol=DEFAULT_ADMM_TOL,
    zero_tol=1e-5,
    obj_tol=1e-8,
    max_restarts=3,
    min_omega=1e-8,
    omega_upper_gap=1e-6,
    omega_ref=None,
    support_iterator=None,
    n_jobs=1,
    random_seed=None,
    init_strategy="halton",
    refine_after_fixed_omega=False,
    preselect_k=None,
    preselect_edges=None,
    preselect_direction_policy="directed",
    return_metadata=False,
    support_scope="all",
    previous_support_mask=None,
    fit_omega_ref=False,
    kappa=0.93,
    radius=DEFAULT_ADMM_RADIUS,
    require_nonzero_diagonal=False,
    warm_start_lambda=None,
):
    """
    Optimize Lambda over a support iterator.

    By default this uses exact exhaustive support enumeration over all directed
    off-diagonal positions. Set support_scope="upper" to enumerate only strict
    upper-triangular positions. For larger problems, pass either a
    support_iterator(n, n_edge) callable or an iterable that yields support
    masks. With previous_support_mask, enumerate only its one-edge extensions
    within the selected scope and choose the strict minimum fitted objective.
    """
    metadata = {
        "preselect_k": preselect_k,
        "preselect_direction_policy": preselect_direction_policy,
        "preselected_edges": None,
        "preselected_scores": None,
        "selected_support_mask": None,
        "selected_support_edges": None,
        "support_scope": support_scope,
    }

    def result_tuple(Lambda, omega, obj):
        if return_metadata:
            return Lambda, omega, obj, metadata
        return Lambda, omega, obj

    n = Sigma.shape[0]
    n_edge = D_m - 1
    lambda_min_sigma = np.min(np.linalg.eigvalsh(Sigma))
    omega_ref = resolve_omega_ref(Sigma, omega_ref, fit_omega_ref, kappa)
    diagonal_omega = np.ndim(omega_ref) == 1
    free_omega_upper = lambda_min_sigma - omega_upper_gap
    omega_upper = lambda_min_sigma if omega_ref is not None else free_omega_upper
    if diagonal_omega:
        omega_upper = None
    validate_preselect_direction_policy(preselect_direction_policy)
    validate_support_scope(support_scope)

    if previous_support_mask is not None and support_iterator is not None:
        raise ValueError("previous_support_mask cannot be combined with support_iterator.")

    if support_scope == "upper" and (
        support_iterator is not None
        or preselect_k is not None
        or preselect_edges is not None
    ):
        raise ValueError(
            "support_scope='upper' applies only to exhaustive support search "
            "and cannot be combined with support_iterator or preselection "
            "arguments."
        )

    if support_scope == "upper":
        max_upper_edges = n * (n - 1) // 2
        if not (0 <= n_edge <= max_upper_edges):
            raise ValueError(
                "For support_scope='upper', D_m - 1 must be between 0 and "
                f"{max_upper_edges}."
            )

    if refine_after_fixed_omega and omega_ref is None:
        raise ValueError(
            "refine_after_fixed_omega=True requires omega_ref to be set. "
            "Set omega_ref to a fixed value, or set "
            "refine_after_fixed_omega=False when running the first stage "
            "with omega_ref=None."
        )

    if diagonal_omega and refine_after_fixed_omega:
        raise ValueError("omega refinement requires a scalar reference.")

    if omega_upper is not None and omega_upper < min_omega:
        return result_tuple(None, None, np.inf)

    if diagonal_omega and not diagonal_omega_is_feasible(Sigma, omega_ref):
        return result_tuple(None, None, np.inf)

    if not diagonal_omega and omega_ref is not None and omega_ref > lambda_min_sigma:
        return result_tuple(None, None, np.inf)

    if refine_after_fixed_omega and free_omega_upper < min_omega:
        return result_tuple(None, None, np.inf)

    if support_iterator is not None and (
        preselect_k is not None or preselect_edges is not None
    ):
        raise ValueError(
            "Use either support_iterator or preselection arguments, not both."
        )

    if preselect_edges is not None:
        selected_edges = normalize_preselected_edges(n, preselect_edges)
        if n_edge > len(selected_edges):
            raise ValueError(
                "D_m requires more off-diagonal edges than were preselected: "
                f"n_edge={n_edge}, preselected={len(selected_edges)}."
            )
        metadata["preselect_k"] = len(selected_edges)
        metadata["preselected_edges"] = selected_edges
        support_iterator = lambda n_arg, n_edge_arg: get_preselected_supports(
            n_arg,
            n_edge_arg,
            selected_edges,
        )
    elif preselect_k is not None:
        if preselect_direction_policy == "both_per_pair":
            preselect_edge_count = 2 * preselect_k
        else:
            preselect_edge_count = preselect_k

        if preselect_edge_count < n_edge:
            raise ValueError(
                "Preselection must retain at least D_m - 1 directed edges: "
                f"retained={preselect_edge_count}, n_edge={n_edge}."
            )

        selected_edges, selected_scores = rank_preselected_edges(
            Sigma,
            preselect_k,
            beta=beta,
            max_iter=max_iter,
            tol=tol,
            zero_tol=zero_tol,
            max_restarts=max_restarts,
            min_omega=min_omega,
            omega_fixed=omega_ref,
            omega_upper=omega_upper,
            n_jobs=n_jobs,
            random_seed=random_seed,
            init_strategy=init_strategy,
            direction_policy=preselect_direction_policy,
            radius=radius,
            require_nonzero_diagonal=require_nonzero_diagonal,
        )
        metadata["preselected_edges"] = selected_edges
        metadata["preselected_scores"] = selected_scores
        support_iterator = lambda n_arg, n_edge_arg: get_preselected_supports(
            n_arg,
            n_edge_arg,
            selected_edges,
        )

    nested_edges = None
    if previous_support_mask is not None:
        allowed_edges = metadata["preselected_edges"]
        if allowed_edges is None:
            allowed_edges = (
                upper_triangular_edges(n) if support_scope == "upper"
                else off_diagonal_edges(n)
            )
        previous_support_mask = validate_support_mask(
            previous_support_mask, n, n_edge - 1, allowed_edges,
        )
        nested_edges = [edge for edge in allowed_edges if not previous_support_mask[edge]]

        def nested_supports(n_arg, n_edge_arg):
            for edge in nested_edges:
                mask = previous_support_mask.copy()
                mask[edge] = True
                yield mask

        support_iterator = nested_supports

    best_obj = np.inf
    best_Lambda = None
    best_omega = None
    best_mask = None
    if support_iterator is None:
        if support_scope == "upper":
            support_iterator = get_upper_triangular_supports
        else:
            support_iterator = get_all_supports

    def iter_support_masks():
        if callable(support_iterator):
            yield from support_iterator(n, n_edge)
        else:
            yield from support_iterator

    def iter_support_tasks():
        for support_index, mask in enumerate(iter_support_masks()):
            yield (
                support_index,
                Sigma,
                mask,
                beta,
                max_iter,
                tol,
                zero_tol,
                max_restarts,
                min_omega,
                omega_ref,
                omega_upper,
                radius,
                require_nonzero_diagonal,
                warm_start_lambda,
                None if random_seed is None else random_seed + support_index,
                init_strategy,
            )

    if n_jobs is None:
        max_workers = os.cpu_count() or 1
    else:
        max_workers = n_jobs

    if max_workers is not None and max_workers < 1:
        raise ValueError("n_jobs must be positive or None.")

    support_count = None
    if nested_edges is not None:
        support_count = len(nested_edges)
    elif support_iterator is get_all_supports:
        support_count = comb(n * (n - 1), n_edge)
    elif support_iterator is get_upper_triangular_supports:
        support_count = comb(n * (n - 1) // 2, n_edge)
    elif metadata["preselected_edges"] is not None:
        support_count = count_preselected_supports(
            n_edge,
            metadata["preselected_edges"],
        )

    if (max_workers == 1 or support_count == 1) and not shared_executor_enabled():
        support_results = map(solve_support_worker, iter_support_tasks())
    else:
        support_results = iter_parallel_support_results(
            iter_support_tasks(),
            max_workers,
        )

    best_index = None
    for support_index, mask, result in support_results:
        if previous_support_mask is not None:
            # Break exact ties by enumeration order, including parallel runs.
            if result is not None and (
                best_index is None or (result[2], support_index) < (best_obj, best_index)
            ):
                best_Lambda, best_omega, best_obj = result
                best_Lambda, best_mask = best_Lambda.copy(), mask.copy()
                best_index = support_index
            continue
        best_Lambda, best_omega, best_obj, best_mask = update_best_support(
            best_Lambda,
            best_omega,
            best_obj,
            best_mask,
            mask,
            result,
            obj_tol,
        )

    if (
        refine_after_fixed_omega
        and omega_ref is not None
        and best_mask is not None
    ):
        if random_seed is not None:
            final_seed_offset = support_count if support_count is not None else 0
            np.random.seed(random_seed + final_seed_offset)

        final_result = solve_support_with_restarts(
            Sigma,
            best_mask,
            beta=beta,
            max_iter=max_iter,
            tol=tol,
            zero_tol=zero_tol,
            max_restarts=max_restarts,
            min_omega=min_omega,
            omega_fixed=None,
            omega_upper=free_omega_upper,
            init_strategy=init_strategy,
            radius=radius,
            require_nonzero_diagonal=require_nonzero_diagonal,
        )

        if final_result is None:
            return result_tuple(None, None, np.inf)

        best_Lambda, best_omega, best_obj = final_result

    if best_mask is not None:
        metadata["selected_support_mask"] = best_mask.copy()
        metadata["selected_support_edges"] = support_edges_from_mask(best_mask)

    return result_tuple(best_Lambda, best_omega, best_obj)
