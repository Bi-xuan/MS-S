#!/usr/bin/env bash
# Run the fixed-support sample-size study for all 20 strict-upper supports of
# n=4 and true D_m=4. Each support receives its own trial CSV and summary table.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

N="${N:-4}"
TRUE_DIMENSION="${TRUE_DIMENSION:-${N}}"
NUM_SUPPORTS="${NUM_SUPPORTS:-20}"
LAMBDA_STAR_OFFDIAG_ABS_MIN="${LAMBDA_STAR_OFFDIAG_ABS_MIN:-0.20}"
LAMBDA_STAR_OFFDIAG_ABS_MAX="${LAMBDA_STAR_OFFDIAG_ABS_MAX:-0.60}"
TOTAL_CPUS="${TOTAL_CPUS:-${SLURM_CPUS_PER_TASK:-${NSLOTS:-100}}}"
CPUS_PER_TRIAL="${CPUS_PER_TRIAL:-5}"
N_JOBS="${N_JOBS:-${SLURM_CPUS_PER_TASK:-${NSLOTS:-8}}}"
MAX_RESTARTS="${MAX_RESTARTS:-10}"
ADMM_RADIUS="${ADMM_RADIUS:-3.75}"
ADMM_BETA="${ADMM_BETA:-auto}"
REFINE_AFTER_FIXED_OMEGA="${REFINE_AFTER_FIXED_OMEGA:-false}"
OMEGA_STAR="${OMEGA_STAR:-1}"
OMEGA_REF="${OMEGA_REF:-1}"
FIT_OMEGA_REF="${FIT_OMEGA_REF:-false}"
KAPPA="${KAPPA:-0.93}"
SUPPORT_SCOPE="${SUPPORT_SCOPE:-all}"
SEARCH_OPTION="${SEARCH_OPTION:-forward}"
NESTED_SUPPORTS="${NESTED_SUPPORTS:-true}"
OBJECTIVE_FLOOR="${OBJECTIVE_FLOOR:-1e-8}"
LM_WEIGHT="${LM_WEIGHT:-0.1}"
LM_CONSTANT="${LM_CONSTANT:-1}"
TOP_PLATEAUS="${TOP_PLATEAUS:-2}"
BOOTSTRAP_REPLICATES="${BOOTSTRAP_REPLICATES:-199}"
BOOTSTRAP_ALPHA="${BOOTSTRAP_ALPHA:-0.1}"
BOOTSTRAP_SEED="${BOOTSTRAP_SEED:-20260913}"
NUM_SAMPLE_VALUES=(100 1000 10000 1000000)

usage() {
    cat <<EOF_USAGE
Usage: $(basename "$0") [run-all | trial [TASK_ID] | aggregate | reselect [OUTPUT_FOLDER] | oracle [OUTPUT_FOLDER] | lasso [OUTPUT_FOLDER] | BIC [OUTPUT_FOLDER]]

  no command  Run one trial when SLURM_ARRAY_TASK_ID is set; otherwise run-all.
  run-all     Run all supports, four sample sizes, and ten seeds per sample size,
              then write selection_trials.csv and selection_summary.md per support.
              Defaults: 20 supports, 800 trials, TOTAL_CPUS=100, CPUS_PER_TRIAL=5.
  trial       Run one trial. TASK_ID defaults to SLURM_ARRAY_TASK_ID and maps
              from 0 to $((TOTAL_TRIALS - 1)) in support/sample-size/seed order.
  aggregate   Summarize all configured supports from their saved curves and selections.
              Also write OUTPUT_ROOT/selection_summary.md with scores over all trials.
  reselect    Run all four combinations of plateau/plateau-bootstrap and
              constant/support-count Lm using the saved curves and current penalty.
              Constant Lm = LM_CONSTANT (default 1); support-count Lm = LM_WEIGHT
              times the number of available supports (LM_WEIGHT defaults to 0.1).
              Bootstrap uses TOP_PLATEAUS, BOOTSTRAP_REPLICATES, BOOTSTRAP_ALPHA,
              and BOOTSTRAP_SEED, with the trial's saved fitting and nesting settings.
              Use up to N_JOBS concurrent trials, with one CPU per selection.
              Create a fresh reselect_<run-id>/ folder under OUTPUT_ROOT and each
              support directory, with four experiment subfolders containing
              results, summaries, and methodological_parameters.json.
              Preserve all existing selections and summaries. Do not recompute curves.
              OUTPUT_FOLDER overrides OUTPUT_ROOT for this command.
  oracle      Fit all supports independently at each saved lambda_star_dimension,
              using the saved fitting settings, covariance, scope, and solver seed.
              Save oracle fields in each trial NPZ. Add three oracle metrics to
              per-support summaries and only average oracle EC score to the
              pooled summary. Uses TOTAL_CPUS / CPUS_PER_TRIAL concurrent trials.
  BIC         Fit Gaussian maximum likelihood on all upper supports (2 <= N <= 6).
              Parallel support fits: BIC_SUPPORT_WORKERS (default CPUS_PER_TRIAL),
              from 1 to CPUS_PER_TRIAL; TOTAL_CPUS / CPUS_PER_TRIAL concurrent trials.
              Use fixed saved omega_ref and save BIC fields in NPZs. Refresh per-support
              and pooled summaries. Requires saved SUPPORT_SCOPE=upper.
              Accepts lowercase bic too.
  lasso       Fit five-fold-CV upper-triangular lasso for all saved supports.
              Save lasso fields in NPZs and add exact/EC recovery and EC score
              to per-support summaries and average EC score to pooled tables.
              Configure LASSO_GAMMA_MIN/MAX/COUNT and LASSO_GAMMA_SPACING
              (log or linear); zero is always included.

  NUM_SUPPORTS defaults to all 20 supports for N=4, TRUE_DIMENSION=4.
  LAMBDA_STAR_OFFDIAG_ABS_MIN/MAX bound nonzero coefficients (defaults 0.20/0.60).
  SEARCH_OPTION=forward (default) uses the nested forward path.
  SEARCH_OPTION=forward-backward-nested adds backward corrections to the nested path.
  Both forward modes require NESTED_SUPPORTS=true.
  SEARCH_OPTION=greedy searches supports independently and sets NESTED_SUPPORTS=false.
  ADMM_RADIUS sets the spectral-norm radius for fixed-omega fits (default 3.75).
  ADMM_BETA sets a fixed positive ADMM penalty (default auto).
  The backward and greedy modes default to output folders ending in
  _forward_backward_nested and _greedy; OUTPUT_ROOT overrides the folder.
  Reselect uses saved curves without applying SEARCH_OPTION.
  Successful commands write methodological_parameters.json beside their summaries with
  invocation settings and the search, fitting, selection, and comparison
  parameters read from the saved results.
  EC scores are 1 minus the Jaccard distance to the nearest member of the true EC
  from Graph_equivalent_class. EC recovery means the score is 1.
  All fitting, support-search, objective-floor, and bootstrap settings from
  run_fixed_support_scaling.sh are configurable through the same environment variables.

Example for 100 CPUs (20 concurrent trials x 5 CPUs):
  array_job=\$(sbatch --parsable --array=0-$((TOTAL_TRIALS - 1))%20 \\
      --cpus-per-task=5 "$0" trial)
  sbatch --dependency=afterok:\${array_job} --cpus-per-task=1 "$0" aggregate
EOF_USAGE
}

if [[ ! "${N}" =~ ^[1-9][0-9]*$ ]] || ((N < 2)); then
    echo "Error: N must be an integer of at least 2." >&2
    exit 2
fi

if [[ ! "${TRUE_DIMENSION}" =~ ^[1-9][0-9]*$ ]] ||
    ((TRUE_DIMENSION < 2 || TRUE_DIMENSION > N * (N - 1) / 2)); then
    echo "Error: TRUE_DIMENSION must leave at least one true and one false upper edge." >&2
    exit 2
fi
if [[ ! "${NUM_SUPPORTS}" =~ ^[1-9][0-9]*$ ]] || ((NUM_SUPPORTS > 20)); then
    echo "Error: NUM_SUPPORTS must be an integer between 1 and 20." >&2
    exit 2
fi
# Count C(n * (n - 1) / 2, TRUE_DIMENSION - 1) without starting Python.
num_edges="$((N * (N - 1) / 2))"
choose_edges="$((TRUE_DIMENSION - 1))"
if ((choose_edges > num_edges - choose_edges)); then
    choose_edges="$((num_edges - choose_edges))"
fi
available_supports=1
for ((edge = 1; edge <= choose_edges; edge++)); do
    available_supports="$((available_supports * (num_edges - edge + 1) / edge))"
    # Only need to know whether at least NUM_SUPPORTS supports are available.
    ((available_supports < NUM_SUPPORTS)) || break
done
if ((NUM_SUPPORTS > available_supports)); then
    echo "Error: only ${available_supports} supports exist for N=${N}, TRUE_DIMENSION=${TRUE_DIMENSION}; reduce NUM_SUPPORTS." >&2
    exit 2
fi

task_support_indices=()
task_num_samples=()
task_seeds=()
for ((support_index = 0; support_index < NUM_SUPPORTS; support_index++)); do
    for num_samples in "${NUM_SAMPLE_VALUES[@]}"; do
        case "${num_samples}" in
            100) seeds=(124 139 141 147 153 156 173 192 237 243) ;;
            1000) seeds=(6 15 23 46 51 53 59 61 74 85) ;;
            10000) seeds=(3 4 6 8 12 13 18 21 22 27) ;;
            1000000) seeds=(2 3 124 139 147 153 156 173 192 237) ;;
        esac
        for random_seed in "${seeds[@]}"; do
            task_support_indices+=("${support_index}")
            task_num_samples+=("${num_samples}")
            task_seeds+=("${random_seed}")
        done
    done
done
TOTAL_TRIALS="${#task_seeds[@]}"

write_methodological_parameters() (
    local metadata_root="$1"
    local metadata_options=(--command "${command}")
    export N TRUE_DIMENSION NUM_SUPPORTS LAMBDA_STAR_OFFDIAG_ABS_MIN
    export LAMBDA_STAR_OFFDIAG_ABS_MAX TOTAL_CPUS CPUS_PER_TRIAL N_JOBS
    export MAX_RESTARTS ADMM_RADIUS ADMM_BETA REFINE_AFTER_FIXED_OMEGA OMEGA_STAR OMEGA_REF FIT_OMEGA_REF
    export KAPPA SUPPORT_SCOPE SEARCH_OPTION NESTED_SUPPORTS
    export TOTAL_TRIALS
    export STUDY_SAMPLE_SIZES="${NUM_SAMPLE_VALUES[*]}"
    if [[ "${command}" == "trial" ]]; then
        metadata_options+=(--task-id "${task_id}")
    fi
    if (($# > 1)); then
        metadata_options+=(--source-root "$2" --selection-subdir "$3" --selection-file selection.json)
    fi
    python "${SCRIPT_DIR}/write_upper_study_parameters.py" "${metadata_root}" "${metadata_options[@]}"
)

run_trial() {
    local support_index="$1"
    local num_samples="$2"
    local random_seed="$3"
    local selection_only="${4:-false}"
    local support_dir="${OUTPUT_ROOT}/support_$(printf '%02d' "${support_index}")"
    local trial_dir="${support_dir}/num_samples_${num_samples}/seed_${random_seed}"
    local result_dir="${trial_dir}"
    local curve_path="${trial_dir}/objective_curve_sigma_hat.npz"
    local selection_log="${trial_dir}/selection_plateau_bootstrap.log"
    local selection_json="${trial_dir}/selection_plateau_bootstrap.json"
    local selection_method="plateau-bootstrap"
    local selection_jobs="${CPUS_PER_TRIAL}"
    local selection_options=()
    local selected_dimension precision
    local exact=false

    if [[ "${selection_only}" == "true" ]]; then
        [[ -f "${curve_path}" ]] || { echo "Missing saved curve: ${curve_path}" >&2; return 1; }
        result_dir="${support_dir}/${RESELECT_RUN_ID}/${RESELECT_VARIANT}/num_samples_${num_samples}/seed_${random_seed}"
        mkdir -p "${result_dir}"
        selection_log="${result_dir}/selection.log"
        selection_json="${result_dir}/selection.json"
        selection_options+=(--lm-mode "${RESELECT_LM_MODE}" --Lm "${RESELECT_LM_VALUE}")
        selection_method="${RESELECT_METHOD}"
        selection_jobs=1
        echo "Reusing saved objective curve: ${curve_path}"
    else
        mkdir -p "${trial_dir}"
        echo
        echo "=== Support ${support_index}; n=${N}; num_samples=${num_samples}; seed=${random_seed}; CPUs=${CPUS_PER_TRIAL}; search=${SEARCH_OPTION} ==="
        python experiments/compute_objective_curve.py \
            --curve sigma_hat \
            --sigma-hat-output "${curve_path}" \
            --given-output "${trial_dir}/sigma_hat.npz" \
            --lambda-star-dims "${N}" \
            --lambda-star-dimension "${TRUE_DIMENSION}" \
            --lambda-star-support-index "${support_index}" \
            --lambda-star-offdiag-abs-min "${LAMBDA_STAR_OFFDIAG_ABS_MIN}" \
            --lambda-star-offdiag-abs-max "${LAMBDA_STAR_OFFDIAG_ABS_MAX}" \
            --search-option "${SEARCH_OPTION}" \
            --nested-supports "${NESTED_SUPPORTS}" \
            --support-scope "${SUPPORT_SCOPE}" \
            --num-samples "${num_samples}" \
            --n-jobs "${CPUS_PER_TRIAL}" \
            --random-seed "${random_seed}" \
            --max-restarts "${MAX_RESTARTS}" \
            --admm-radius "${ADMM_RADIUS}" \
            --beta "${ADMM_BETA}" \
            --refine-after-fixed-omega "${REFINE_AFTER_FIXED_OMEGA}" \
            --omega-star "${OMEGA_STAR}" \
            --omega-ref "${OMEGA_REF}" \
            --fit-omega-ref "${FIT_OMEGA_REF}" \
            --kappa "${KAPPA}" \
            2>&1 | tee "${trial_dir}/compute.log"
    fi
    if [[ "${selection_method}" == "plateau-bootstrap" ]]; then
        selection_options+=(--top-plateaus "${TOP_PLATEAUS}"
            --bootstrap-replicates "${BOOTSTRAP_REPLICATES}"
            --bootstrap-alpha "${BOOTSTRAP_ALPHA}"
            --bootstrap-seed "${BOOTSTRAP_SEED}")
    fi

    python experiments/select_scaling_parameter.py \
        "${curve_path}" \
        --method "${selection_method}" \
        --objective-floor "${OBJECTIVE_FLOOR}" \
        --n-jobs "${selection_jobs}" \
        "${selection_options[@]}" \
        --output-json "${selection_json}" \
        2>&1 | tee "${selection_log}"

    selected_dimension="$(awk -F ': ' '$1 == "Selected dimension" || $1 == "Selected dimension at recommended scale" {print $2}' "${selection_log}" | tail -n 1)"
    if [[ ! "${selected_dimension}" =~ ^[0-9]+$ ]]; then
        echo "Error: could not parse selected dimension from ${selection_log}" >&2
        return 1
    fi
    precision="$(python -c 'import json,sys; p=json.load(open(sys.argv[1])); print(p["precision"] if p["precision"] is not None else 0)' "${selection_json}")"
    precision="${precision:-0}"
    if [[ "${selected_dimension}" == "${TRUE_DIMENSION}" ]] && awk -v p="${precision}" 'BEGIN {exit !(p == 1)}'; then
        exact=true
    fi
    printf '%s,%s,%s,%s,%s\n' \
        "${num_samples}" "${random_seed}" "${selected_dimension}" "${precision}" "${exact}" \
        > "${result_dir}/result.csv"
}

run_trial_by_task_id() {
    local task_id="$1"
    if [[ ! "${task_id}" =~ ^[0-9]+$ ]] || ((task_id >= TOTAL_TRIALS)); then
        echo "Error: TASK_ID must be an integer between 0 and $((TOTAL_TRIALS - 1))." >&2
        return 2
    fi
    run_trial "${task_support_indices[task_id]}" "${task_num_samples[task_id]}" "${task_seeds[task_id]}"
}

aggregate_results() {
    local selection_only="${1:-false}"
    if (($# > 0)); then shift; fi
    local support_index support_dir sample_dir trial_dir num_samples
    local summary_dir expected_seeds seed_count overall_summary_dir="${OUTPUT_ROOT}"
    local support_dirs=() sample_sizes=() selection_options=() trial_csv_paths=()
    if [[ "${selection_only}" == "true" ]]; then
        overall_summary_dir="${OUTPUT_ROOT}/${RESELECT_RUN_ID}/${RESELECT_VARIANT}"
    fi
    if (($# > 0)); then
        support_dirs=("$@")
    else
        for ((support_index = 0; support_index < NUM_SUPPORTS; support_index++)); do
            support_dirs+=("${OUTPUT_ROOT}/support_$(printf '%02d' "${support_index}")")
        done
    fi
    for support_dir in "${support_dirs[@]}"; do
        summary_dir="${support_dir}"
        sample_sizes=("${NUM_SAMPLE_VALUES[@]}")
        expected_seeds=10
        selection_options=(--selection-file selection_plateau_bootstrap.json)
        if [[ "${selection_only}" == "true" ]]; then
            summary_dir="${support_dir}/${RESELECT_RUN_ID}/${RESELECT_VARIANT}"
            selection_options=(--selection-root "${summary_dir}" --selection-file selection.json)
            sample_sizes=()
            expected_seeds=0
            for sample_dir in "${support_dir}"/num_samples_*; do
                [[ -d "${sample_dir}" ]] || continue
                num_samples="${sample_dir##*/num_samples_}"
                seed_count=0
                for trial_dir in "${sample_dir}"/seed_*; do
                    [[ -d "${trial_dir}" ]] || continue
                    seed_count=$((seed_count + 1))
                done
                if ((seed_count > 0)); then
                    sample_sizes+=("${num_samples}")
                    if ((expected_seeds == 0)); then
                        expected_seeds="${seed_count}"
                    elif ((seed_count != expected_seeds)); then
                        echo "Error: ${sample_dir} has ${seed_count} seeds; expected ${expected_seeds}." >&2
                        return 1
                    fi
                fi
            done
        fi
        python experiments/summarize_fixed_support_scaling.py \
            "${support_dir}" --sample-sizes "${sample_sizes[@]}" \
            --expected-seeds "${expected_seeds}" \
            "${selection_options[@]}" \
            --trials-output "${summary_dir}/selection_trials.csv" \
            --summary-output "${summary_dir}/selection_summary.md"
        trial_csv_paths+=("${summary_dir}/selection_trials.csv")
        echo "Trial results: ${summary_dir}/selection_trials.csv"
        echo "Summary table: ${summary_dir}/selection_summary.md"
        if [[ "${selection_only}" == "true" ]]; then
            write_methodological_parameters "${summary_dir}" "${support_dir}" "${RESELECT_RUN_ID}/${RESELECT_VARIANT}"
        fi
    done
    python experiments/summarize_fixed_support_scaling.py \
        --overall-trials "${trial_csv_paths[@]}" \
        --summary-output "${overall_summary_dir}/selection_summary.md"
    echo "Overall score table: ${overall_summary_dir}/selection_summary.md"
    if [[ "${selection_only}" == "true" ]]; then
        write_methodological_parameters "${overall_summary_dir}" "${OUTPUT_ROOT}" "${RESELECT_RUN_ID}/${RESELECT_VARIANT}"
    fi
}

reselect_all() {
    local support_dir sample_dir trial_dir support_index num_samples random_seed
    local worker_count worker task worker_pid variant_index reselect_root
    local RESELECT_RUN_ID RESELECT_VARIANT RESELECT_METHOD RESELECT_LM_MODE RESELECT_LM_VALUE
    local worker_failed=0 expected_seeds seed_count support_trial_count
    local support_dirs=() support_indices=() sample_sizes=() seeds=() worker_pids=()

    local variants=(penalty_plateau_lm_constant penalty_plateau_lm_support_count
                    penalty_plateau_bootstrap_lm_constant penalty_plateau_bootstrap_lm_support_count)
    local methods=(plateau plateau plateau-bootstrap plateau-bootstrap)
    local lm_modes=(constant support-count constant support-count)
    if [[ ! "${N_JOBS}" =~ ^[1-9][0-9]*$ ]]; then
        echo "Error: reselect requires N_JOBS to be a positive integer." >&2
        return 2
    fi
    if ! python -c 'import math,sys; values=map(float,sys.argv[1:]); sys.exit(0 if all(math.isfinite(v) and v > 0 for v in values) else 1)' \
        "${LM_CONSTANT}" "${LM_WEIGHT}" 2>/dev/null; then
        echo "Error: LM_CONSTANT and LM_WEIGHT must be finite and positive." >&2
        return 2
    fi
    # Preflight all saved trials before writing any selection outputs.
    for support_dir in "${OUTPUT_ROOT}"/support_*; do
        [[ -d "${support_dir}" ]] || continue
        support_index="${support_dir##*/support_}"
        if [[ ! "${support_index}" =~ ^[0-9]+$ || "${support_dir##*/}" != "$(printf 'support_%02d' "$((10#${support_index}))")" ]]; then
            echo "Error: invalid support directory: ${support_dir}" >&2
            return 1
        fi
        support_index="$((10#${support_index}))"
        support_trial_count=0
        expected_seeds=0
        for sample_dir in "${support_dir}"/num_samples_*; do
            [[ -d "${sample_dir}" ]] || continue
            num_samples="${sample_dir##*/num_samples_}"
            if [[ ! "${num_samples}" =~ ^[1-9][0-9]*$ ]]; then
                echo "Error: invalid sample directory: ${sample_dir}" >&2
                return 1
            fi
            seed_count=0
            for trial_dir in "${sample_dir}"/seed_*; do
                [[ -d "${trial_dir}" ]] || continue
                random_seed="${trial_dir##*/seed_}"
                if [[ ! "${random_seed}" =~ ^[0-9]+$ || ! -f "${trial_dir}/objective_curve_sigma_hat.npz" ]]; then
                    echo "Error: invalid trial or missing saved curve: ${trial_dir}" >&2
                    return 1
                fi
                support_indices+=("${support_index}")
                sample_sizes+=("${num_samples}")
                seeds+=("${random_seed}")
                seed_count=$((seed_count + 1))
                support_trial_count=$((support_trial_count + 1))
            done
            if ((seed_count > 0)); then
                if ((expected_seeds == 0)); then
                    expected_seeds="${seed_count}"
                elif ((seed_count != expected_seeds)); then
                    echo "Error: ${sample_dir} has ${seed_count} seeds; expected ${expected_seeds}." >&2
                    return 1
                fi
            fi
        done
        if ((support_trial_count > 0)); then
            support_dirs+=("${support_dir}")
        fi
    done
    if ((${#seeds[@]} == 0)); then
        echo "Error: no saved support/sample-size/seed trials found under ${OUTPUT_ROOT}." >&2
        return 1
    fi

    worker_count="${N_JOBS}"
    if ((worker_count > ${#seeds[@]})); then
        worker_count="${#seeds[@]}"
    fi
    reselect_root="$(mktemp -d "${OUTPUT_ROOT}/reselect_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
    RESELECT_RUN_ID="${reselect_root##*/}"
    for support_dir in "${support_dirs[@]}"; do
        mkdir "${support_dir}/${RESELECT_RUN_ID}"
    done
    cat > "${reselect_root}/README.md" <<EOF_COMPARISON
# Penalty selection comparison

Saved curves: ${OUTPUT_ROOT}
Each experiment has its own selection_summary.md and methodological_parameters.json.
Per-trial selections and per-support summaries are under support_XX/${RESELECT_RUN_ID}/EXPERIMENT/.

| Experiment | Selection method | Lm |
|---|---|---|
| ${variants[0]} | plateau | ${LM_CONSTANT} |
| ${variants[1]} | plateau | ${LM_WEIGHT} * support count |
| ${variants[2]} | plateau-bootstrap | ${LM_CONSTANT} |
| ${variants[3]} | plateau-bootstrap | ${LM_WEIGHT} * support count |
EOF_COMPARISON
    echo "Comparison output: ${reselect_root}"
    for ((variant_index = 0; variant_index < ${#variants[@]}; variant_index++)); do
        RESELECT_VARIANT="${variants[variant_index]}"
        RESELECT_METHOD="${methods[variant_index]}"
        RESELECT_LM_MODE="${lm_modes[variant_index]}"
        RESELECT_LM_VALUE="${LM_CONSTANT}"
        if [[ "${RESELECT_LM_MODE}" == "support-count" ]]; then
            RESELECT_LM_VALUE="${LM_WEIGHT}"
        fi
        mkdir "${reselect_root}/${RESELECT_VARIANT}"
        worker_failed=0
        worker_pids=()
        echo "Experiment ${RESELECT_VARIANT}: ${#seeds[@]} saved curves with ${worker_count} concurrent workers."
        for ((worker = 0; worker < worker_count; worker++)); do
            (
                # Each experiment uses the same bounded worker pool.
                for ((task = worker; task < ${#seeds[@]}; task += worker_count)); do
                    run_trial "${support_indices[task]}" "${sample_sizes[task]}" "${seeds[task]}" true
                done
            ) &
            worker_pids+=("$!")
        done
        for worker_pid in "${worker_pids[@]}"; do
            if ! wait "${worker_pid}"; then
                worker_failed=1
            fi
        done
        if ((worker_failed)); then
            echo "Error: a reselect worker failed in ${RESELECT_VARIANT}; aggregation was skipped." >&2
            return 1
        fi
        aggregate_results true "${support_dirs[@]}"
    done
    echo "Completed all four experiments: ${reselect_root}"
}

run_all() {
    local worker_count worker task worker_pid
    local worker_failed=0
    local worker_pids=()
    worker_count="$((TOTAL_CPUS / CPUS_PER_TRIAL))"
    if ((worker_count > TOTAL_TRIALS)); then
        worker_count="${TOTAL_TRIALS}"
    fi
    echo "Running ${TOTAL_TRIALS} trials with ${worker_count} concurrent trials x ${CPUS_PER_TRIAL} CPUs; search=${SEARCH_OPTION}."
    for ((worker = 0; worker < worker_count; worker++)); do
        (
            for ((task = worker; task < TOTAL_TRIALS; task += worker_count)); do
                run_trial_by_task_id "${task}"
            done
        ) &
        worker_pids+=("$!")
    done
    for worker_pid in "${worker_pids[@]}"; do
        if ! wait "${worker_pid}"; then
            worker_failed=1
        fi
    done
    if ((worker_failed)); then
        echo "Error: at least one trial failed; summary generation was skipped." >&2
        return 1
    fi
    aggregate_results
}

command="${1:-auto}"
case "${command}" in
    auto)
        if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then command=trial; else command=run-all; fi
        ;;
    run-all|aggregate)
        (($# == 1)) || { usage >&2; exit 2; }
        ;;
    trial|reselect|oracle|lasso|BIC|bic)
        (($# <= 2)) || { usage >&2; exit 2; }
        ;;
    -h|--help|help)
        usage
        exit 0
        ;;
    *)
        echo "Error: unknown command: ${command}" >&2
        usage >&2
        exit 2
        ;;
esac

default_output_root="experiments/output/upper_support_scaling_n${N}_dm${TRUE_DIMENSION}"
if [[ "${command}" == "reselect" ]]; then
    OUTPUT_ROOT="${2:-${OUTPUT_ROOT:-${default_output_root}}}"
else
    if [[ "${SEARCH_OPTION}" == "forward-backward-nested" ]]; then
        default_output_root+="_forward_backward_nested"
    elif [[ "${SEARCH_OPTION}" == "greedy" ]]; then
        default_output_root+="_greedy"
    fi
    OUTPUT_ROOT="${OUTPUT_ROOT:-${default_output_root}}"
    if [[ "${command}" == "oracle" || "${command}" == "lasso" || "${command}" == "BIC" || "${command}" == "bic" ]]; then
        OUTPUT_ROOT="${2:-${OUTPUT_ROOT}}"
    fi
fi

if [[ "${command}" == "BIC" || "${command}" == "bic" ]]; then
    "${PYTHON:-python}" experiments/run_bic_support_scaling.py "${OUTPUT_ROOT}" \
        --upper-study --total-cpus "${TOTAL_CPUS}" --cpus-per-trial "${CPUS_PER_TRIAL}" \
        --support-workers "${BIC_SUPPORT_WORKERS:-${CPUS_PER_TRIAL}}" \
        --diagonal-bound "${BIC_DIAGONAL_BOUND:-0.999999}" \
        --max-restarts "${BIC_MAX_RESTARTS:-10}" \
        --max-iter "${BIC_MAX_ITER:-1500}" --tol "${BIC_TOL:-1e-6}"
elif [[ "${command}" == "lasso" ]]; then
    "${PYTHON:-python}" experiments/run_lasso_support_scaling.py "${OUTPUT_ROOT}" \
        --upper-study --total-cpus "${TOTAL_CPUS}" --cpus-per-trial "${CPUS_PER_TRIAL}" \
        --gamma-min "${LASSO_GAMMA_MIN:-1e-7}" \
        --gamma-max "${LASSO_GAMMA_MAX:-1}" \
        --gamma-count "${LASSO_GAMMA_COUNT:-29}" \
        --gamma-spacing "${LASSO_GAMMA_SPACING:-log}" \
        --fold-seed "${LASSO_CV_SEED:-20261013}" \
        --kappa "${LASSO_KAPPA:-0.93}" \
        --diagonal-bound "${LASSO_DIAGONAL_BOUND:-0.999999}" \
        --zero-tol "${LASSO_ZERO_TOL:-1e-5}" \
        --max-restarts "${LASSO_MAX_RESTARTS:-10}" \
        --max-iter "${LASSO_MAX_ITER:-1500}" \
        --tol "${LASSO_TOL:-1e-6}"
elif [[ "${command}" == "oracle" ]]; then
    "${PYTHON:-python}" experiments/run_oracle_support_scaling.py "${OUTPUT_ROOT}" \
        --upper-study --total-cpus "${TOTAL_CPUS}" --cpus-per-trial "${CPUS_PER_TRIAL}"
elif [[ "${command}" == "reselect" ]]; then
    reselect_all
elif [[ "${command}" == "aggregate" ]]; then
    aggregate_results
else
    case "${SEARCH_OPTION}" in
        forward|forward-backward-nested) ;;
        greedy) NESTED_SUPPORTS=false ;;
        *)
            echo "Error: SEARCH_OPTION must be forward, forward-backward-nested, or greedy." >&2
            exit 2
            ;;
    esac
    if [[ "${SEARCH_OPTION}" != "greedy" && "${NESTED_SUPPORTS}" != "true" ]]; then
        echo "Error: ${SEARCH_OPTION} requires nested supports; use SEARCH_OPTION=greedy for exhaustive search." >&2
        exit 2
    fi
    if [[ ! "${TOTAL_CPUS}" =~ ^[1-9][0-9]*$ || ! "${CPUS_PER_TRIAL}" =~ ^[1-9][0-9]*$ ]] ||
        ((TOTAL_CPUS < CPUS_PER_TRIAL)); then
        echo "Error: TOTAL_CPUS and CPUS_PER_TRIAL must be positive integers, with TOTAL_CPUS >= CPUS_PER_TRIAL." >&2
        exit 2
    fi
    if ! python -c 'import math, sys; lo, hi = map(float, sys.argv[1:]); sys.exit(0 if math.isfinite(lo) and math.isfinite(hi) and 0 < lo <= hi else 1)' \
        "${LAMBDA_STAR_OFFDIAG_ABS_MIN}" "${LAMBDA_STAR_OFFDIAG_ABS_MAX}" 2>/dev/null; then
        echo "Error: Lambda_star off-diagonal absolute-value bounds must satisfy 0 < MIN <= MAX and be finite." >&2
        exit 2
    fi
    if [[ "${command}" == "trial" ]]; then
        task_id="${2:-${SLURM_ARRAY_TASK_ID:-}}"
        [[ -n "${task_id}" ]] || { echo "Error: trial requires TASK_ID or SLURM_ARRAY_TASK_ID." >&2; exit 2; }
        run_trial_by_task_id "${task_id}"
    else
        run_all
    fi
fi

# Reselect writes metadata only into the fresh comparison folders.
if [[ "${command}" != "reselect" ]]; then
    write_methodological_parameters "${OUTPUT_ROOT}"
fi
