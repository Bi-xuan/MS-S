"""Check unpenalized Gaussian graph fitting and archived path selection."""

import csv
import json

import numpy as np
import pytest

from GGM import select_ebic
from GGM.run_ebic import run


S = np.array([[3., .6, -.5], [.6, 2., .8], [-.5, .8, 4.]])
EMPTY = np.eye(3, dtype=bool)
CHAIN = np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1]], dtype=bool)
FULL = np.triu(np.ones((3, 3), dtype=bool))


def test_closed_form_mles_and_reappearing_graph():
    fit = select_ebic(S, 100, [EMPTY, CHAIN, FULL, CHAIN])
    completed = S.copy()
    completed[0, 2] = completed[2, 0] = S[0, 1] * S[1, 2] / S[1, 1]
    expected = [np.diag(1 / S.diagonal()), np.linalg.inv(completed), np.linalg.inv(S)]
    np.testing.assert_allclose(fit["precisions"], expected, atol=1e-10)
    np.testing.assert_array_equal(fit["edge_counts"], [0, 2, 3])
    np.testing.assert_array_equal(fit["candidate_index"], [0, 1, 2, 1])
    for i, theta in enumerate(expected):
        ll = 50 * (np.log(np.linalg.det(theta)) - np.trace(S @ theta))
        for g, gamma in enumerate([0., .5, 1.]):
            q = [0, 2, 3][i]
            expected_score = -2 * ll + q * np.log(100) + 4 * gamma * q * np.log(3)
            assert fit["scores"][g, i] == pytest.approx(expected_score, abs=1e-8)


def test_bic_and_ebic_can_select_different_graphs():
    # The log likelihood gain times two is 5.5, between log(100)
    # and log(100) + 2 log(2).
    r = np.sqrt(1 - np.exp(-5.5 / 100))
    s = np.array([[1., r], [r, 1.]])
    masks = [EMPTY[:2, :2], FULL[:2, :2]]
    fit = select_ebic(s, 100, masks)
    np.testing.assert_array_equal(fit["selected_index"], [1, 0, 0])
    np.testing.assert_array_equal(fit["selected_masks"], [masks[1], masks[0], masks[0]])
    np.testing.assert_allclose(fit["selected_precisions"][0], np.linalg.inv(s))
    np.testing.assert_allclose(fit["selected_precisions"][1:], [np.eye(2)] * 2)


def test_nonchordal_cycle_with_known_mle():
    theta = np.array([[1., .2, 0., .1], [.2, 1., .2, 0.],
                      [0., .2, 1., .3], [.1, 0., .3, 1.]])
    s = np.linalg.inv(theta)
    # Changes on forbidden pairs leave the constrained score equations unchanged.
    s[0, 2] = s[2, 0] = .25
    s[1, 3] = s[3, 1] = -.2
    fit = select_ebic(s, 500, [np.triu(theta != 0)])
    np.testing.assert_allclose(fit["precisions"][0], theta, atol=1e-10)
    assert fit["score_residuals"][0] <= 1e-11


def test_unconverged_refit_stops_selection():
    with pytest.raises(RuntimeError, match="did not converge"):
        select_ebic(S, 100, [FULL], max_iter=1)


@pytest.mark.parametrize("args", [
    (S, 0, [FULL], [0.]), (S, 12, [FULL], [1.1]), (S, 12, [], [0.]),
    (S, 12, [FULL.T], [0.]), (S, 12, [np.triu(FULL, 1)], [0.]),
    (S, 12, [FULL], [np.nan]), (S, 12, [FULL], []),
    (np.array([[1., 2.], [2., 1.]]), 12, [np.eye(2)], [0.]),
])
def test_invalid_inputs(args):
    with pytest.raises(ValueError):
        select_ebic(*args)


def test_archive_selection_is_independent_of_penalized_estimates(tmp_path):
    trial = tmp_path / "num_samples_100" / "seed_7"
    trial.mkdir(parents=True)
    np.savez(trial / "glasso_path.npz", Sigma=S, num_samples=100, random_seed=7,
             Lambda_star=np.diag([.1, .2, .3]), rho_grid=[.8, .5, .3, .1, .05],
             support_masks=[EMPTY, CHAIN, CHAIN, FULL, CHAIN], precisions=np.nan)
    output = tmp_path / "EBIC"
    run(tmp_path, output)
    with np.load(output / "num_samples_100/seed_7/ebic.npz") as z:
        np.testing.assert_array_equal(z["candidate_index"], [0, 1, 1, 2, 1])
        np.testing.assert_array_equal(z["scores"].argmin(axis=1), z["selected_index"])
    with (output / "candidate_scores.csv").open() as f:
        scores = list(csv.DictReader(f))
    assert len(scores) == 9
    assert json.loads(scores[1]["rho_ranges"]) == [[.5, .3], [.05, .05]]
    with (output / "selections.csv").open() as f:
        assert list(csv.DictReader(f)) == [r for r in scores if r["selected"] == "1"]
    with (output / "summary.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 3
