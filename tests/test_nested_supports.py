"""Forward-nested enumeration, opt-out, failures, and checkpoint safety."""
import json
from itertools import combinations
import numpy as np
import pytest

from experiments import compute_objective_curve as curve
from optimizers import support_search as search
from supports.common import off_diagonal_edges, support_mask_from_edges, upper_triangular_edges


A, B, C = (0, 1), (0, 2), (1, 2)


@pytest.fixture
def scored_supports(monkeypatch):
    visited = []
    scores = {frozenset(): 10., frozenset([A]): 1., frozenset([B]): 2.,
              frozenset([C]): 3., frozenset([A, B]): .6,
              frozenset([A, C]): .3, frozenset([B, C]): .1,
              frozenset([A, B, C]): .01}

    def worker(task):
        index, sigma, mask = task[:3]
        edges = frozenset(search.support_edges_from_mask(mask))
        visited.append(edges)
        # Deliberately zero coefficients: nesting concerns the selected model
        # mask, including permitted coefficients that happen to fit to zero.
        return index, mask, (np.zeros_like(sigma), .1, scores[edges])

    monkeypatch.setattr(search, "solve_support_worker", worker)
    return visited


def test_default_nested_path_differs_from_unrestricted_minima(scored_supports):
    nested = curve.compute_objective_curve(np.eye(3), support_scope="upper")
    assert len(scored_supports) == 1 + 3 + 2 + 1
    assert search.support_edges_from_mask(nested[4][2]) == [A, C]
    assert nested[1][2] == .3
    scored_supports.clear()
    independent = curve.compute_objective_curve(
        np.eye(3), support_scope="upper", nested_supports=False,
    )
    assert len(scored_supports) == 1 + 3 + 3 + 1
    assert search.support_edges_from_mask(independent[4][2]) == [B, C]
    assert independent[1][2] == .1


def test_forward_warm_start_adds_the_preceding_fit_to_every_candidate(monkeypatch):
    starts = {}

    def solve(sigma, mask, *, initial_lambda, init_offset, **kwargs):
        edges = tuple(search.support_edges_from_mask(mask))
        starts.setdefault(edges, []).append((init_offset, initial_lambda))
        return np.eye(len(sigma)) * .5, .5

    monkeypatch.setattr(search, "admm_solve", solve)
    result = curve.compute_objective_curve(np.eye(3), preselect_edges=[A, B],
                                           warm_start=True, max_restarts=10)
    assert len(starts) == 4
    for edges, calls in starts.items():
        assert [offset for offset, _ in calls] == list(range(10 + bool(edges)))
        assert all(start is None for _, start in calls[:10])
        if edges:
            np.testing.assert_array_equal(calls[-1][1], result.selected_lambdas[len(edges) - 1])


def test_warm_start_nested_objectives_are_nonincreasing_at_iteration_limit():
    Sigma = np.array([[.18, .08, .04], [.08, .09, .01], [.04, .01, .07]])
    omega = search.resolve_omega_ref(Sigma, fit_omega_ref=True, omega_form="different")
    result = curve.compute_objective_curve(
        Sigma, omega_ref=omega, support_scope="upper", warm_start=True,
        require_nonzero_diagonal=True, beta=.001, max_iter=8, max_restarts=2,
    )
    assert np.all(result[5])
    assert np.all(np.diff(result[1]) <= 1e-14)
    assert all(np.max(np.abs(np.diag(Lambda))) < 1. for Lambda in result.selected_lambdas)


def test_greedy_selects_independent_minima(scored_supports):
    result = curve.compute_objective_curve(
        np.eye(3), support_scope="upper", search_option="greedy",
    )
    assert len(scored_supports) == 8
    assert search.support_edges_from_mask(result[4][1]) == [A]
    assert search.support_edges_from_mask(result[4][2]) == [B, C]
    assert result[1][2] == .1


@pytest.mark.parametrize("scope", ["all", "upper"])
def test_greedy_visits_every_support_in_scope(monkeypatch, scope):
    visited = []

    def worker(task):
        index, sigma, mask = task[:3]
        edges = frozenset(search.support_edges_from_mask(mask))
        visited.append(edges)
        return index, mask, (np.zeros_like(sigma), .1, float(index))

    monkeypatch.setattr(search, "solve_support_worker", worker)
    result = curve.compute_objective_curve(np.eye(3), support_scope=scope, search_option="greedy")
    allowed = upper_triangular_edges(3) if scope == "upper" else off_diagonal_edges(3)
    expected = {frozenset(edges) for count in range(len(allowed) + 1)
                for edges in combinations(allowed, count)}
    assert len(visited) == len(expected)
    assert set(visited) == expected
    np.testing.assert_array_equal(result[0], np.arange(1, len(allowed) + 2))


@pytest.mark.parametrize("scope,preselected", [
    ("upper", None), ("all", None), ("all", [(2, 0), A, C]),
])
def test_extensions_obey_scope_and_preselection(monkeypatch, scope, preselected):
    seen = []

    def worker(task):
        index, sigma, mask = task[:3]
        seen.append(mask.copy())
        return index, mask, (np.zeros_like(sigma), .1, float(index))

    monkeypatch.setattr(search, "solve_support_worker", worker)
    previous = support_mask_from_edges(3, [A])
    result = search.optimize_lambda(
        np.eye(3), 3, previous_support_mask=previous,
        support_scope=scope, preselect_edges=preselected, return_metadata=True,
    )
    allowed = preselected if preselected is not None else ([A, B, C] if scope == "upper" else off_diagonal_edges(3))
    assert len(seen) == len(allowed) - 1
    for mask in seen:
        assert np.all(~previous | mask)
        assert len(search.support_edges_from_mask(mask)) == 2
        assert set(search.support_edges_from_mask(mask)) <= set(allowed)
    assert np.array_equal(result[3]["selected_support_mask"], seen[0])


@pytest.mark.parametrize("difference", [0., 1e-10])
def test_nested_strict_minimum_and_parallel_tie_order(monkeypatch, difference):
    def worker(task):
        index, sigma, mask = task[:3]
        return index, mask, (np.zeros_like(sigma), .1, 1. - index * difference)

    monkeypatch.setattr(search, "solve_support_worker", worker)
    monkeypatch.setattr(search, "iter_parallel_support_results",
                        lambda tasks, workers: reversed([worker(t) for t in tasks]))
    result = search.optimize_lambda(np.eye(3), 3, support_scope="upper", n_jobs=2,
                                    previous_support_mask=support_mask_from_edges(3, [A]),
                                    return_metadata=True)
    assert result[3]["selected_support_edges"] == ([A, B] if difference == 0 else [A, C])


def test_resume_uses_the_saved_predecessor(scored_supports):
    full = curve.compute_objective_curve(np.eye(3), support_scope="upper")
    prefix = tuple(a[:2] if i in (0, 1, 4, 5) else a for i, a in enumerate(full))
    scored_supports.clear()
    resumed = curve.compute_objective_curve(np.eye(3), support_scope="upper", initial_curve_result=prefix)
    assert len(scored_supports) == 3  # Two extensions at D=3, one at D=4.
    for actual, expected in zip(resumed, full):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("problem", ["gap", "not_nested", "missing_masks", "outside_scope", "failed_predecessor"])
def test_reject_invalid_nested_prefix(scored_supports, problem):
    full = curve.compute_objective_curve(np.eye(3), support_scope="upper")
    prefix = [a[:3].copy() if i in (0, 1, 4, 5) else a.copy() for i, a in enumerate(full)]
    if problem == "gap":
        prefix[0][1] = 3
    elif problem == "not_nested":
        prefix[4][2] = support_mask_from_edges(3, [B, C])
    elif problem == "missing_masks":
        prefix = prefix[:4]
    elif problem == "outside_scope":
        prefix[4][1] = support_mask_from_edges(3, [(2, 0)])
    else:
        prefix[5][1] = False
        prefix[1][1] = np.inf
    with pytest.raises(ValueError):
        curve.compute_objective_curve(np.eye(3), support_scope="upper", initial_curve_result=tuple(prefix))


def test_failed_dimension_blocks_later_extensions_and_can_be_resumed(monkeypatch):
    calls = []

    def optimize(sigma, dim, **kwargs):
        calls.append(dim)
        if dim == 2:
            return None, None, np.inf, {}
        assert dim == 1
        return np.zeros_like(sigma), .1, 1., {"selected_support_mask": np.eye(3, dtype=bool)}

    monkeypatch.setattr(curve, "optimize_lambda", optimize)
    saved = []
    result = curve.compute_objective_curve(np.eye(3), support_scope="upper", save_callback=saved.append)
    assert calls == [1, 2]
    assert len(saved) == 4
    assert result[5].tolist() == [True, False, False, False]
    assert np.all(np.isposinf(result[1][1:]))
    resumed = curve.compute_objective_curve(np.eye(3), support_scope="upper", initial_curve_result=result)
    assert calls == [1, 2]
    np.testing.assert_array_equal(resumed[5], result[5])


def test_cli_defaults_and_boolean_opt_out():
    assert curve.parse_args([]).nested_supports is True
    assert curve.parse_args(["--nested-supports", "false"]).nested_supports is False
    assert curve.parse_args(["--nested-supports", "true"]).nested_supports is True


@pytest.mark.parametrize("nested", [True, False])
def test_cli_wires_both_outputs_and_rejects_mode_changes(tmp_path, nested):
    args = curve.parse_args([
        "--given-output", str(tmp_path / "given.npz"),
        "--sigma-hat-output", str(tmp_path / "sample.npz"),
        "--nested-supports", str(nested), "--support-scope", "upper",
        "--omega-star", "1", "--omega-ref", "0.1",
        "--max-restarts", "1", "--refine-after-fixed-omega", "false",
    ])
    curve.run_experiment(args, 2, False)
    for path in (args.given_output, args.sigma_hat_output):
        with np.load(path) as data:
            assert data["nested_supports"].item() == nested
            assert np.all(data["selected_support_valid"])
            settings = json.loads(data["fit_settings_json"].item())
            assert settings["omega_fixed"] == .1
            assert settings["max_restarts"] == 1
            assert settings["max_iter"] == 800
    curve.run_experiment(args, 2, False)  # same-mode resume
    args.nested_supports = not nested
    with pytest.raises(ValueError, match="nested_supports"):
        curve.run_experiment(args, 2, False)
    args.nested_supports = nested
    args.max_restarts = 2
    with pytest.raises(ValueError, match="fit_settings_json"):
        curve.run_experiment(args, 2, False)


@pytest.mark.parametrize("scope", ["all", "upper"])
def test_greedy_cli_saves_unrestricted_mode_and_resumes(tmp_path, scope):
    args = curve.parse_args([
        "--given-output", str(tmp_path / "given.npz"),
        "--sigma-hat-output", str(tmp_path / "sample.npz"),
        "--search-option", "greedy", "--support-scope", scope,
        "--omega-star", "1", "--omega-ref", "0.1",
        "--max-restarts", "1", "--refine-after-fixed-omega", "false",
    ])
    curve.run_experiment(args, 2, False)
    for path in (args.given_output, args.sigma_hat_output):
        with np.load(path) as data:
            assert data["search_option"].item() == "greedy"
            assert not data["nested_supports"].item()
            assert data["support_scope"].item() == scope
            assert np.all(data["selected_support_valid"])
    curve.run_experiment(args, 2, False)
    args.search_option = "forward"
    with pytest.raises(ValueError, match="search_option"):
        curve.run_experiment(args, 2, False)


def test_legacy_checkpoint_is_unrestricted(tmp_path):
    path = tmp_path / "legacy.npz"
    np.savez(path, curve_type="given_sigma", n=2, d_m_values=[1], objective_values=[1.],
             fallback_d_m_values=[], fallback_objective_values=[])
    assert curve.load_existing_curve_result(path, "given_sigma", 2,
                                           {"nested_supports": False}) is not None
    with pytest.raises(ValueError, match="nested_supports"):
        curve.load_existing_curve_result(path, "given_sigma", 2, {"nested_supports": True})
