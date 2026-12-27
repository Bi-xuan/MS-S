"""Stage, fit and verify upper-triangular glasso paths for archived MS-S trials."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np

from GGM.glasso import _fit_glasso


def stage(source, manifest):
    trials = []
    for file in source.glob("num_samples_*/seed_*/objective_curve_sigma_hat.npz"):
        with np.load(file) as z:
            n, seed = int(z["num_samples"]), int(z["random_seed"])
            directory = f"num_samples_{n}/seed_{seed}"
            if (str(file.parent.relative_to(source)) != directory
                    or str(z["curve_type"]) != "sigma_hat_from_given_sigma"):
                raise ValueError(f"Unexpected trial metadata in {file}")
            trials.append(dict(directory=directory, num_samples=n, random_seed=seed,
                               Sigma=z["Sigma"].tolist(), Lambda_star=z["Lambda_star"].tolist(),
                               support_index=int(z["lambda_star_support_index"])))
    trials.sort(key=lambda t: (t["num_samples"], t["random_seed"]))
    if not trials:
        raise ValueError("No trial archives found")
    manifest.write_text(json.dumps(trials, indent=2, allow_nan=False) + "\n")


def grid(s, points):
    top = np.max(np.abs(s[np.triu_indices(len(s), 1)]))
    if not top > 0 or points < 2:
        raise ValueError("Expected a non-diagonal covariance and at least two grid points")
    return np.r_[np.geomspace(top, top * 1e-5, points), 0.]


def solve_block(s, rhos):
    return np.stack([_fit_glasso(s, rho, tol=1e-9, max_iter=100, inner_max_iter=10000)
                     for rho in rhos])


def check_path(s, rhos, theta, masks):
    p = len(s)
    if theta.shape != (len(rhos), p, p) or not np.isfinite(theta).all():
        raise ValueError("Invalid precision path")
    np.testing.assert_array_equal(theta, theta.transpose(0, 2, 1))
    np.linalg.cholesky(theta)
    expected = np.triu(np.abs(theta) > 1e-8, 1) | np.eye(p, dtype=bool)
    np.testing.assert_array_equal(masks, expected)
    np.testing.assert_array_equal(masks[0], np.eye(p, dtype=bool))
    np.testing.assert_allclose(theta[-1], np.linalg.inv(s), atol=1e-12)
    delta = np.linalg.inv(theta) - s
    penalty = rhos[:, None, None]
    residual = np.where(theta == 0, np.maximum(np.abs(delta) - penalty, 0.),
                        np.abs(delta - penalty * np.sign(theta)))
    errors = residual.max(axis=(1, 2))
    if errors.max() > 1e-7:
        raise ValueError(f"KKT residual too large: {errors.max()}")
    return errors


def fit(trial, output, points, workers):
    s = np.array(trial["Sigma"])
    rhos = grid(s, points)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pieces = [pool.submit(solve_block, s, block) for block in np.array_split(rhos, workers)]
        theta = np.concatenate([piece.result() for piece in pieces])
    masks = np.triu(np.abs(theta) > 1e-8)
    errors = check_path(s, rhos, theta, masks)
    dest = output / trial["directory"]
    dest.mkdir(parents=True, exist_ok=True)
    temp = dest / "glasso_path.tmp.npz"
    np.savez_compressed(temp, **trial, rho_grid=rhos, precisions=theta, support_masks=masks,
                        kkt_residual=errors, zero_tol=1e-8, tol=1e-9, workers=workers,
                        job_id=os.environ.get("SLURM_ARRAY_JOB_ID", "local"),
                        task_id=os.environ.get("SLURM_ARRAY_TASK_ID", "local"))
    temp.replace(dest / "glasso_path.npz")
    print(f"{dest}: {len(rhos)} fits, max KKT residual {errors.max():.3g}")


def verify(trials, output, points, workers, job):
    rows = []
    segments = []
    for index, trial in enumerate(trials):
        s = np.array(trial["Sigma"])
        with np.load(output / trial["directory"] / "glasso_path.npz") as z:
            for key, value in trial.items():
                np.testing.assert_array_equal(z[key], value)
            if job is not None:
                np.testing.assert_equal(str(z["job_id"]), job)
                np.testing.assert_equal(str(z["task_id"]), str(index))
            np.testing.assert_equal(int(z["workers"]), workers)
            rhos, theta, masks = z["rho_grid"], z["precisions"], z["support_masks"]
            np.testing.assert_allclose(rhos, grid(s, points), rtol=1e-13, atol=0)
            errors = check_path(s, rhos, theta, masks)
            np.testing.assert_allclose(errors, z["kkt_residual"], atol=1e-12)
        changes = np.count_nonzero(masks[1:] != masks[:-1], axis=(1, 2))
        starts = np.r_[0, np.flatnonzero(changes) + 1]
        trial_id = [trial["num_samples"], trial["random_seed"]]
        rows.append([*trial_id, index, len(rhos), rhos[0], len(starts),
                     len(np.unique(masks, axis=0)), changes.max(), errors.max()])
        for a, b in zip(starts, np.r_[starts[1:], len(rhos)]):
            edges = np.argwhere(np.triu(masks[a], 1))
            segments.append([*trial_id, a, b-1, rhos[a], rhos[b-1], len(edges),
                             json.dumps(edges.tolist())])
    for name, fields, data in (
        ("trials", ["array_index", "grid_size", "rho_max", "segments", "distinct_supports",
                    "max_edge_changes_per_step", "max_kkt_residual"], rows),
        ("path_segments", ["first_index", "last_index", "rho_high", "rho_low", "edge_count",
                           "edges_zero_based"], segments),
    ):
        with (output / f"{name}.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["num_samples", "random_seed", *fields])
            writer.writerows(data)
    print(f"Verified {len(rows)} trials, {len(segments)} segments, "
          f"max KKT residual {max(row[-1] for row in rows):.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "fit", "verify"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("trials.json"))
    parser.add_argument("--index", type=int)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--points", type=int, default=4097, help="Positive grid size before adding zero")
    parser.add_argument("--job", help="Check the Slurm array ID and task indices")
    args = parser.parse_args()
    if args.action == "stage":
        stage(args.directory, args.manifest)
        return
    trials = json.loads(args.manifest.read_text())
    if args.action == "fit":
        if args.index is None or not 0 <= args.index < len(trials):
            parser.error("fit requires a valid --index")
        fit(trials[args.index], args.directory, args.points, args.workers)
    else:
        verify(trials, args.directory, args.points, args.workers, args.job)


if __name__ == "__main__":
    main()
