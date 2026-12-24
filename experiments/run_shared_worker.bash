#!/usr/bin/env bash
set -euo pipefail

root="${1:?Pass the shared experiment directory}"
coordinator_script="${2:?Pass the coordinator script}"
cluster="${3:?Pass the cluster name}"
PYTHON="${PYTHON:-$HOME/.conda/envs/ms-s/bin/python}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MKL_THREADING_LAYER="${MKL_THREADING_LAYER:-SEQUENTIAL}"

if [[ -s "$root/diagonal_bound.txt" ]]; then
    export ADMM_DIAGONAL_BOUND="$(cat "$root/diagonal_bound.txt")"
    export ADMM_REFINE=true ADMM_DIAGNOSTICS_DIR="$root/diagnostics"
    mkdir -p "$ADMM_DIAGNOSTICS_DIR"
fi
cpus="${SLURM_CPUS_PER_TASK:-5}"
echo "Worker job ${SLURM_JOB_ID:-local} on $(hostname), $cpus CPUs"
if [[ -e "$root/task_queue/STOP" ]]; then
    exit 0
fi

# The first allocation to start also runs the lightweight coordinator on a
# compute node, with one of its allocated CPUs reserved for coordination.
if mkdir "$root/coordinator.lock" 2>/dev/null; then
    [[ "$cpus" -ge 2 ]]
    printf '%s\t%s\t%s\n' "$cluster" "${SLURM_JOB_ID:-local}" "$(hostname)" > "$root/coordinator_job.tsv.tmp"
    mv "$root/coordinator_job.tsv.tmp" "$root/coordinator_job.tsv"
    "$PYTHON" -B "$root/source/shared_executor.py" \
        --queue "$root/task_queue" --workers "$((cpus - 1))" &
    worker_pid=$!
    trap 'touch "$root/task_queue/STOP"' EXIT
    set +e
    bash "$coordinator_script" "$root" > "$root/coordinator.log" 2>&1
    status=$?
    set -e
    printf '%s\n' "$status" > "$root/coordinator_exit_code.tmp"
    mv "$root/coordinator_exit_code.tmp" "$root/coordinator_exit_code"
    touch "$root/task_queue/STOP"
    wait "$worker_pid" || true
    exit "$status"
else
    exec "$PYTHON" -B "$root/source/shared_executor.py" \
        --queue "$root/task_queue" --workers "$cpus"
fi
