#!/usr/bin/env bash
set -euo pipefail

root="${1:?Pass the shared experiment directory}"
base="$(dirname "$(dirname "$root")")"
export PYTHON="${PYTHON:-$HOME/.conda/envs/ms-s/bin/python}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OUTPUT_ROOT="$root" MS_S_TASK_QUEUE="$root/task_queue" N_JOBS=50
export MPLCONFIGDIR="$root/.matplotlib"
export SEARCH_OPTION=forward OMEGA_FORM=different KAPPA=0.93 ADMM_WARM_START=true
export ADMM_BETA=0.001 ADMM_MAX_ITER=3200 MAX_RESTARTS=10 ADMM_RADIUS=3.75
export ADMM_REFINE=true RUN_MODEL_SELECTION=false
export ADMM_DIAGNOSTICS_DIR="$root/diagnostics"
mkdir -p "$ADMM_DIAGNOSTICS_DIR"
unset OMEGA_REF

bash "$root/source/experiments/run_empirical_covariance.bash" \
    "$base/inputs/empirical_covariance_centered_rescale.npy" 16 \
    "$base/inputs/trophic_direction_mask.npy"

runs=("$OUTPUT_ROOT"/run.*)
"$PYTHON" - "${runs[0]}" <<'PY'
import csv
from pathlib import Path
import sys

import numpy as np

run = Path(sys.argv[1])
with np.load(run / "objective_curve_sigma_hat.npz") as data:
    norm_squared = float(np.linalg.norm(data["Sigma"], "fro") ** 2)
    rows = zip(data["d_m_values"], data["objective_values"], data["selected_support_valid"])
    output = run / "relative_objective_curve.csv"
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dimension", "objective", "relative_squared_residual", "support_valid"])
        for dimension, objective, valid in rows:
            writer.writerow([int(dimension), float(objective), float(objective) / norm_squared, bool(valid)])
    print(f"Saved {output} using squared covariance norm {norm_squared}.")
PY
