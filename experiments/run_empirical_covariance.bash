#!/usr/bin/env bash
# Fit an ADMM support path on an empirical covariance.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: run_empirical_covariance.bash COVARIANCE NUM_SAMPLES [PRIOR_KNOWLEDGE]

  COVARIANCE       Positive definite empirical covariance, at least 2 x 2.
  NUM_SAMPLES      Original sample count. The bootstrap uses the zero-mean
                   Gaussian covariance convention X.T @ X / NUM_SAMPLES.
  PRIOR_KNOWLEDGE  Optional directed 0/1 matrix of the same shape. All diagonal
                   entries are required. The default allows every position.

  Matrices can be .npy, .npz, headerless .csv, or whitespace-delimited text.
  Multi-array NPZ inputs use the keys Sigma and prior_knowledge_mask.

  SEARCH_OPTION defaults to forward. Also accepts forward-backward-nested
  and greedy (independent exhaustive search at each dimension).
  OUTPUT_ROOT sets the parent of the new run directory.
  PYTHON and N_JOBS select the interpreter and worker count.
  OMEGA_FORM=unified fixes a shared variance at KAPPA times the
  smallest covariance eigenvalue; OMEGA_REF can override that scalar.
  OMEGA_FORM=different (default) fixes each variance at KAPPA times the smallest
  correlation eigenvalue times its marginal variance. KAPPA defaults to 0.93.
  ADMM_BETA defaults to 1 and also accepts auto.
  ADMM_RADIUS, ADMM_MAX_ITER, and MAX_RESTARTS configure the support fits.
  ADMM_WARM_START=true adds the preceding fit to the Halton starts in forward search.
  The run ends after saving the ADMM fits and objective curve by default.
  RUN_MODEL_SELECTION=true enables Plateau Bootstrap after fitting.
  TOP_PLATEAUS, BOOTSTRAP_REPLICATES, BOOTSTRAP_ALPHA, BOOTSTRAP_SEED,
  and OBJECTIVE_FLOOR configure the Plateau Bootstrap.
  If the penalty path has no bounded plateau, compare its endpoints.
  A path with a single candidate needs no bootstrap comparison.
EOF
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    usage
    exit 0
fi
if (( $# < 2 || $# > 3 )); then
    usage >&2
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SEARCH_OPTION="${SEARCH_OPTION:-forward}"
case "${SEARCH_OPTION}" in
    forward|forward-backward-nested|greedy) ;;
    *) echo "Error: SEARCH_OPTION must be forward, forward-backward-nested, or greedy." >&2; exit 2 ;;
esac
OMEGA_FORM="${OMEGA_FORM:-different}"
case "${OMEGA_FORM}" in
    unified|different) ;;
    *) echo "Error: OMEGA_FORM must be unified or different." >&2; exit 2 ;;
esac
if [[ "${OMEGA_FORM}" == different && -n "${OMEGA_REF:-}" ]]; then
    echo "Error: OMEGA_REF is a scalar override for OMEGA_FORM=unified." >&2
    exit 2
fi

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MKL_THREADING_LAYER="${MKL_THREADING_LAYER:-SEQUENTIAL}"

PYTHON="${PYTHON:-python}"
N_JOBS="${N_JOBS:-${CPUS_PER_TRIAL:-${SLURM_CPUS_PER_TASK:-${NSLOTS:-1}}}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${SCRIPT_DIR}/output/empirical_covariance}"
mkdir -p -- "${OUTPUT_ROOT}"
RUN_DIR="$(mktemp -d "${OUTPUT_ROOT%/}/run.XXXXXXXX")"
CURVE_PATH="${RUN_DIR}/objective_curve_sigma_hat.npz"
SELECTION_PATH="${RUN_DIR}/selection_plateau_bootstrap.json"

fit_options=(
    --output "${CURVE_PATH}" --search-option "${SEARCH_OPTION}" --n-jobs "${N_JOBS}"
    --max-restarts "${MAX_RESTARTS:-10}" --max-iter "${ADMM_MAX_ITER:-800}"
    --radius "${ADMM_RADIUS:-3.75}" --beta "${ADMM_BETA:-1}" --kappa "${KAPPA:-0.93}"
    --omega-form "${OMEGA_FORM}"
)
case "${ADMM_WARM_START:-false}" in
    true) fit_options+=(--warm-start) ;;
    false) ;;
    *) echo "Error: ADMM_WARM_START must be true or false." >&2; exit 2 ;;
esac
if (( $# == 3 )); then
    fit_options+=(--prior-knowledge "$3")
fi
if [[ -n "${OMEGA_REF:-}" ]]; then
    fit_options+=(--omega-ref "${OMEGA_REF}")
fi

echo "Run directory: ${RUN_DIR}"
{
    SECONDS=0
    "${PYTHON}" -u "${SCRIPT_DIR}/compute_empirical_covariance_curve.py" \
        "$1" "$2" "${fit_options[@]}"
    echo "ADMM elapsed seconds: ${SECONDS}"
} 2>&1 | tee "${RUN_DIR}/compute.log"

if [[ "${RUN_MODEL_SELECTION:-false}" != true ]]; then
    exit 0
fi

{
    SECONDS=0
    "${PYTHON}" -u "${SCRIPT_DIR}/select_scaling_parameter.py" "${CURVE_PATH}" \
        --method plateau-bootstrap --allow-endpoint-candidates --n-jobs "${N_JOBS}" \
        --objective-floor "${OBJECTIVE_FLOOR:-1e-8}" --top-plateaus "${TOP_PLATEAUS:-2}" \
        --bootstrap-replicates "${BOOTSTRAP_REPLICATES:-199}" \
        --bootstrap-alpha "${BOOTSTRAP_ALPHA:-0.1}" --bootstrap-seed "${BOOTSTRAP_SEED:-20260913}" \
        --output-json "${SELECTION_PATH}"
    echo "Plateau Bootstrap elapsed seconds: ${SECONDS}"
} 2>&1 | tee "${RUN_DIR}/selection_plateau_bootstrap.log"
