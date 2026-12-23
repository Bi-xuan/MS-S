"""Regression checks for screening, fixed-model calibration and CLI wiring."""

from dataclasses import asdict
import json

import numpy as np
import pytest

import scaling_selection as bootstrap
from experiments.select_scaling_parameter import load_selection_inputs, parse_args, run
from scaling_selection import DimensionPath, ranked_plateaus


@pytest.fixture
def curve():
    masks = np.repeat(np.eye(3, dtype=bool)[None], 5, axis=0)
    for i, edge in enumerate([(0, 1), (0, 2), (1, 2), (1, 0)], 1):
        masks[i:, edge[0], edge[1]] = True
    return dict(
        dimensions=np.arange(1, 6), objectives=np.array([100., 30., 5., 1., 0.]),
        penalties=np.arange(1, 6), raw_objectives=np.array([100., 30., 5., 1., 0.]),
        Sigma=np.eye(3) * 2, support_masks=masks, support_valid=np.ones(5, bool),
        num_samples=100,
    )


@pytest.fixture
def mock_fits(monkeypatch, curve):
    calls = []
    def fit(sigma, mask, settings, **kwargs):
        dimension = int(mask.sum()) - 2
        calls.append(dimension)
        return np.eye(3) * .5, 1., curve["raw_objectives"][dimension - 1]
    monkeypatch.setattr(bootstrap, "_fit", fit)
    return calls


def test_bounded_plateau_ranking_excludes_endpoints_and_breaks_ties():
    path = DimensionPath((0., 1., 4., 16.), (5, 4, 3, 1))
    assert [p.dimension for p in ranked_plateaus(path)] == [3, 4]


@pytest.mark.parametrize("alpha, expected", [(.05, 2), (.051, 3)])
def test_upper_tail_plus_one_strict_threshold_and_sequential_nulls(
    monkeypatch, curve, mock_fits, alpha, expected,
):
    # Equality counts in the upper tail. First pair p=1; second p=1/20=.05.
    gains = iter([4.] * 19 + [0.] * 19)
    monkeypatch.setattr(bootstrap, "_bootstrap_gain", lambda task: next(gains))
    result = bootstrap.select_plateau_bootstrap(**curve, bootstrap_replicates=19, alpha=alpha)
    assert result.candidate_dimensions == (4, 3, 2)
    assert result.selected_dimension == expected
    assert [c.p_value for c in result.comparisons] == [1., .05]
    assert [c.smaller_dimension for c in result.comparisons] == [3, 2]
    assert mock_fits == [3, 4, 2]  # Shared candidate fit cached, each null refitted.


def test_significant_first_pair_stops_and_truth_only_affects_precision(monkeypatch, curve, mock_fits):
    monkeypatch.setattr(bootstrap, "_bootstrap_gain", lambda task: 0.)
    result = bootstrap.select_plateau_bootstrap(
        **curve, bootstrap_replicates=99, true_support=curve["support_masks"][2],
    )
    assert result.selected_dimension == 4
    assert result.precision == pytest.approx(2 / 3)
    assert len(result.comparisons) == 1
    assert mock_fits == [3, 4]


def test_top_k_one_and_more_than_available(monkeypatch, curve, mock_fits):
    result = bootstrap.select_plateau_bootstrap(**curve, top_plateaus=1)
    assert result.candidate_dimensions == (3,)
    assert result.selected_dimension == 3
    assert not result.comparisons and not mock_fits
    monkeypatch.setattr(bootstrap, "_bootstrap_gain", lambda task: 1e6)
    result = bootstrap.select_plateau_bootstrap(**curve, top_plateaus=20, bootstrap_replicates=1)
    assert result.candidate_dimensions == (4, 3, 2)
    assert result.selected_dimension == 2


@pytest.mark.parametrize("option,value", [
    ("top_plateaus", 0), ("top_plateaus", 1.5), ("bootstrap_replicates", 0),
    ("alpha", 0), ("alpha", 1), ("alpha", np.nan), ("n_jobs", 0),
    ("num_samples", -1), ("seed", -1),
    ("nested", "false"), ("nested", 0),
])
def test_invalid_configuration(curve, option, value):
    with pytest.raises(ValueError):
        bootstrap.select_plateau_bootstrap(**{**curve, option: value})


def test_reject_non_nested_candidates_before_bootstrapping(curve):
    curve["support_masks"][1, 0, 1] = False
    curve["support_masks"][1, 2, 0] = True
    with pytest.raises(ValueError, match="must be nested"):
        bootstrap.select_plateau_bootstrap(**curve)


@pytest.mark.parametrize("nested", [True, False])
def test_candidate_masks_and_signed_gains(monkeypatch, curve, nested):
    masks = curve["support_masks"]
    if not nested:
        masks[2, 0, 1] = False
        masks[2, 2, 0] = True
    curve["raw_objectives"][2] = .5  # Observed gain against dimension 4 is -.5.
    calls = []

    def fit(sigma, mask, settings, *, bootstrap=False):
        calls.append((sigma.copy(), mask.copy(), bootstrap))
        dimension = int(mask.sum()) - 2
        objective = (1. if dimension == 3 else 2.) if bootstrap \
            else curve["raw_objectives"][dimension - 1]
        return np.eye(3) / 2, 1., objective

    monkeypatch.setattr(bootstrap, "_fit", fit)
    result = bootstrap.select_plateau_bootstrap(
        **curve, nested=nested, bootstrap_replicates=19, alpha=.051,
    )
    assert result.nested is nested
    assert result.selected_dimension == 4
    comparison, = result.comparisons
    assert comparison.observed_gain == -.5
    assert comparison.bootstrap_gains == (-1.,) * 19
    assert comparison.p_value == .05
    assert result.selected_edges == ((0, 1), (0, 2), (1, 2))
    for small_call, large_call in zip(calls[2::2], calls[3::2]):
        np.testing.assert_array_equal(small_call[0], large_call[0])
        np.testing.assert_array_equal(small_call[1], masks[2])
        np.testing.assert_array_equal(large_call[1], masks[3])
        assert small_call[2] and large_call[2]


def test_refit_mismatch_rejects_calibration(monkeypatch, curve):
    monkeypatch.setattr(bootstrap, "_fit", lambda *a, **k: (np.eye(3) / 2, 1., 999.))
    with pytest.raises(ValueError, match="differs from the saved curve"):
        bootstrap.select_plateau_bootstrap(**curve)


def test_no_bounded_plateau_fails(curve):
    curve["objectives"] = np.arange(5., 0., -1)
    with pytest.raises(ValueError, match="bounded plateau"):
        bootstrap.select_plateau_bootstrap(**curve)


def test_both_fixed_masks_refit_same_sample_and_preserve_signed_gain(monkeypatch, curve):
    calls = []
    def solver(sigma, mask, **kwargs):
        calls.append((sigma, mask, kwargs))
        return np.eye(3) / 2, 1., float(len(calls))
    monkeypatch.setattr(bootstrap, "solve_support_with_restarts", solver)
    small, large = curve["support_masks"][1:3]
    sigma = np.eye(3) * .9  # Fixed omega=1 must remain admissible in this draw.
    gain = bootstrap._bootstrap_gain((sigma, small, large, bootstrap.FitSettings()))
    assert gain == -1.
    assert len(calls) == 2
    assert calls[0][0] is sigma and calls[1][0] is sigma
    assert calls[0][1] is small and calls[1][1] is large
    assert all(c[2]["omega_upper"] is None and c[2]["omega_fixed"] == 1 for c in calls)


def test_warm_start_bootstrap_refits_the_preceding_masks_on_each_draw(monkeypatch, curve):
    masks = curve["support_masks"][:4]
    saved = np.array([np.eye(3) * (.5 + i / 100) for i in range(5)])
    draw_calls = []

    def fit(sigma, mask, settings, *, bootstrap=False, warm_start_lambda=None):
        index = int(mask.sum()) - 3
        if bootstrap:
            if index:
                np.testing.assert_array_equal(warm_start_lambda, np.eye(3) * (.2 + (index - 1) / 100))
            else:
                assert warm_start_lambda is None
                draw_calls.append([])
            draw_calls[-1].append(index)
            return np.eye(3) * (.2 + index / 100), 1., curve["raw_objectives"][index]
        np.testing.assert_array_equal(warm_start_lambda, saved[index - 1])
        return saved[index], 1., curve["raw_objectives"][index]

    monkeypatch.setattr(bootstrap, "_fit", fit)
    result = bootstrap.select_plateau_bootstrap(
        **curve, bootstrap_replicates=2, top_plateaus=2, warm_start_lambdas=saved,
    )
    assert result.warm_start
    assert draw_calls == [list(range(len(masks)))] * 2


def test_stationary_covariance_orientation_and_unstable_null():
    lam = np.array([[.2, .4], [0., -.3]])
    sigma, _ = bootstrap._null_covariance((lam, .7, 0.))
    np.testing.assert_allclose(sigma - lam.T @ sigma @ lam, np.eye(2) * .7, atol=1e-14)
    with pytest.raises(ValueError, match="spectral radius"):
        bootstrap._null_covariance((np.eye(2), 1., 0.))


@pytest.mark.parametrize("lm_mode", ["constant", "support-count"])
def test_cli_defaults_and_json_original_sample_size(tmp_path, monkeypatch, curve, mock_fits, capsys, lm_mode):
    source = tmp_path / "curve.npz"
    output = tmp_path / "selection.json"
    np.savez(source, d_m_values=curve["dimensions"], objective_values=curve["objectives"],
             Sigma=curve["Sigma"], selected_support_masks=curve["support_masks"],
             selected_support_valid=curve["support_valid"], num_samples=100, n=3,
             fit_settings_json=json.dumps(asdict(bootstrap.FitSettings())),
             Lambda_star=curve["support_masks"][2].astype(float), support_scope="all")
    args = parse_args([str(source), "--method", "plateau-bootstrap", "--top-plateaus", "1",
                       "--num-samples", "1000", "--output-json", str(output),
                       "--lm-mode", lm_mode, "--Lm", "1e12" if lm_mode == "support-count" else "1"])
    if lm_mode == "support-count":
        assert np.any(np.diff(load_selection_inputs(source, args)["penalty_values"]) < 0)
    result = run(args)
    assert result.num_samples == 100  # Penalty N override is not bootstrap N.
    report = json.loads(output.read_text())
    assert report["selected_dimension"] == result.selected_dimension
    assert report["candidate_dimensions"] == list(result.candidate_dimensions)
    assert "Selected dimension:" in capsys.readouterr().out
    defaults = parse_args([str(source)])
    assert defaults.top_plateaus == 3 and defaults.bootstrap_replicates == 199
    assert defaults.bootstrap_alpha == .05
    assert defaults.nested is None
    assert report["nested"] is True
    assert report["Lm_mode"] == lm_mode


@pytest.mark.parametrize("saved_nested, option", [
    (False, []), (True, ["--nested", "false"]),
    (None, ["--nested-supports", "false"]),
])
def test_cli_compares_non_nested_saved_supports(
    tmp_path, monkeypatch, curve, mock_fits, saved_nested, option,
):
    curve["support_masks"][1, 0, 1] = False
    curve["support_masks"][1, 2, 0] = True
    monkeypatch.setattr(bootstrap, "_bootstrap_gain", lambda task: 1e6)
    source = tmp_path / "curve.npz"
    output = tmp_path / "selection.json"
    metadata = {} if saved_nested is None else {"nested_supports": saved_nested}
    np.savez(source, d_m_values=curve["dimensions"], objective_values=curve["objectives"],
             Sigma=curve["Sigma"], selected_support_masks=curve["support_masks"],
             selected_support_valid=curve["support_valid"], num_samples=100, n=3,
             fit_settings_json=json.dumps(asdict(bootstrap.FitSettings())), **metadata)
    args = parse_args([str(source), "--method", "plateau-bootstrap",
                       "--bootstrap-replicates", "1", "--output-json", str(output), *option])
    result = run(args)
    assert result.selected_dimension == 2
    assert result.selected_edges == ((2, 0),)
    assert json.loads(output.read_text())["nested"] is False
    args.nested = "true"
    with pytest.raises(ValueError, match="must be nested"):
        run(args)


def test_bootstrap_covariances_use_original_N_and_deterministic_seed(monkeypatch, curve, mock_fits):
    observed = []
    monkeypatch.setattr(bootstrap, "_bootstrap_gain", lambda task: observed.append(task[0].copy()) or 1e6)
    bootstrap.select_plateau_bootstrap(**curve, bootstrap_replicates=3)
    first = np.array(observed)
    observed.clear()
    bootstrap.select_plateau_bootstrap(**curve, bootstrap_replicates=3)
    np.testing.assert_array_equal(first, observed)
    assert not np.array_equal(first[0], first[1])


@pytest.mark.parametrize("nested", [True, False])
def test_native_refits_serial_and_parallel_agree(curve, nested):
    if not nested:
        curve["support_masks"][1, 0, 1] = False
        curve["support_masks"][1, 2, 0] = True
    settings = bootstrap.FitSettings(max_iter=8, max_restarts=1)
    curve["raw_objectives"] = np.array([
        bootstrap._fit(curve["Sigma"], mask, settings)[2] for mask in curve["support_masks"]
    ])
    serial = bootstrap.select_plateau_bootstrap(**curve, fit_settings=settings, bootstrap_replicates=2, nested=nested)
    parallel = bootstrap.select_plateau_bootstrap(**curve, fit_settings=settings, bootstrap_replicates=2, n_jobs=2, nested=nested)
    assert serial == parallel
