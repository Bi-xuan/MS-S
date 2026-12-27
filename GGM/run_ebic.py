"""Run BIC/EBIC on archived MS-S glasso paths with known isotropic innovations."""

import argparse
import csv
from itertools import groupby
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from GGM.ebic import select_ebic


def _write_csv(file, rows):
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _ranges(rhos, ids):
    """One list of sampled endpoint pairs per graph, retaining separate runs."""
    ranges = [[] for _ in range(ids.max() + 1)]
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(ids))]
    for start, stop in zip(starts, np.r_[starts[1:], len(ids)]):
        ranges[ids[start]].append([float(rhos[start]), float(rhos[stop - 1])])
    return ranges


def _trial(source, dest, gammas):
    with np.load(source) as z:
        n, seed = int(z["num_samples"]), int(z["random_seed"])
        s, rhos, masks, transition = z["Sigma"], z["rho_grid"], z["support_masks"], z["Lambda_star"]
    if (source.parent.name != f"seed_{seed}" or source.parent.parent.name != f"num_samples_{n}"
            or rhos.shape != (len(masks),) or not np.isfinite(rhos).all()):
        raise ValueError(f"Inconsistent trial metadata in {source}")
    fit = select_ebic(s, n, masks, gammas)
    ranges = _ranges(rhos, fit["candidate_index"])

    # Ground truth is used only for evaluation. A positive scalar innovation
    # variance rescales the precision without changing its support.
    population = solve_discrete_lyapunov(transition.T, np.eye(len(s)))
    precision_edges = np.triu(np.abs(np.linalg.inv(population)) > 1e-10, 1)
    lambda_edges = np.triu(transition != 0, 1)
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "ebic.npz", num_samples=n, random_seed=seed, Sigma=s,
                        rho_grid=rhos, population_precision_edges=precision_edges,
                        lambda_edges=lambda_edges, **fit)

    rows = []
    for g, gamma in enumerate(gammas):
        for i, mask in enumerate(fit["support_masks"]):
            edges = np.triu(mask, 1)
            rows.append(dict(
                num_samples=n, random_seed=seed, gamma=gamma, candidate=i,
                selected=int(i == fit["selected_index"][g]), edge_count=fit["edge_counts"][i],
                edges_zero_based=json.dumps(np.argwhere(edges).tolist()),
                rho_ranges=json.dumps(ranges[i]), log_likelihood=fit["log_likelihood"][i],
                penalty=fit["penalties"][g, i], ebic=fit["scores"][g, i],
                score_residual=fit["score_residuals"][i],
                exact_precision=int(np.array_equal(edges, precision_edges)),
                exact_lambda=int(np.array_equal(edges, lambda_edges)),
            ))
    return rows


def run(source, output, gammas=(0., .5, 1.)):
    files = sorted(source.glob("num_samples_*/seed_*/glasso_path.npz"))
    if not files:
        raise ValueError(f"No glasso paths found under {source}")
    if len(set(gammas)) != len(gammas):
        raise ValueError("Specify each gamma only once.")
    rows = []
    for file in files:
        rows.extend(_trial(file, output / file.parent.relative_to(source), gammas))
    rows.sort(key=lambda r: (r["num_samples"], r["gamma"], r["random_seed"], r["candidate"]))
    selected = [r for r in rows if r["selected"]]
    summary = []
    for (n, gamma), group in groupby(selected, key=lambda r: (r["num_samples"], r["gamma"])):
        trials = list(group)
        summary.append(dict(num_samples=n, gamma=gamma, trials=len(trials),
                            mean_edges=np.mean([r["edge_count"] for r in trials]),
                            exact_precision_count=sum(r["exact_precision"] for r in trials),
                            exact_lambda_count=sum(r["exact_lambda"] for r in trials)))
    _write_csv(output / "candidate_scores.csv", rows)
    _write_csv(output / "selections.csv", selected)
    _write_csv(output / "summary.csv", summary)
    print(f"Scored {len(files)} paths, {len(rows)} candidate/gamma pairs, "
          f"{len(selected)} selections. Max score residual {max(r['score_residual'] for r in rows):.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Folder containing num_samples_*/seed_*/glasso_path.npz")
    parser.add_argument("--output", type=Path, help="Defaults to SOURCE/EBIC")
    parser.add_argument("--gammas", type=float, nargs="+", default=[0., .5, 1.])
    args = parser.parse_args()
    run(args.source, args.output or args.source / "EBIC", args.gammas)
