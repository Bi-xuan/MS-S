#!/usr/bin/env bash
set -euo pipefail

root="${1:?Pass the shared experiment directory}"
PYTHON="${PYTHON:-$HOME/.conda/envs/ms-s/bin/python}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MKL_THREADING_LAYER="${MKL_THREADING_LAYER:-SEQUENTIAL}"

echo "Worker job ${SLURM_JOB_ID:-local} on $(hostname), ${SLURM_CPUS_PER_TASK:-5} CPUs"
exec "$PYTHON" -B "$root/source/shared_executor.py" \
    --queue "$root/task_queue" --workers "${SLURM_CPUS_PER_TASK:-5}"
