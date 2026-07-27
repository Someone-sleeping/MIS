#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p outputs/semantickitti

while tmux has-session -t sk_gpu0_pipeline 2>/dev/null || tmux has-session -t sk_gpu1_pipeline 2>/dev/null; do
  sleep 30
done

audit_log="outputs/semantickitti/collect_results.log"
: > "$audit_log"

supervised_checkpoint="saved/SemanticKITTI-supervised-multi-full-run/last.ckpt"
unsupervised_checkpoint="saved/SemanticKITTI-unsupervised-multi-full-run/last.ckpt"
supervised_final_checkpoint="saved/SemanticKITTI-supervised-multi-full-run/epoch=29.ckpt"
unsupervised_final_checkpoint="saved/SemanticKITTI-unsupervised-multi-full-run/epoch=29.ckpt"
for checkpoint in \
  "$supervised_checkpoint" "$supervised_final_checkpoint" \
  "$unsupervised_checkpoint" "$unsupervised_final_checkpoint"; do
  if [[ ! -s "$checkpoint" ]]; then
    echo "Required trained checkpoint is missing: $checkpoint" >> "$audit_log"
    exit 1
  fi
done

supervised_recovery_log="outputs/semantickitti/supervised_eval_recovery.log"
unsupervised_recovery_log="outputs/semantickitti/unsupervised_eval_recovery.log"
: > "$supervised_recovery_log"
: > "$unsupervised_recovery_log"
./scripts/run_all_semantickitti_evaluations.sh \
  supervised "$supervised_checkpoint" 0 >> "$supervised_recovery_log" 2>&1 &
supervised_recovery_pid=$!
./scripts/run_all_semantickitti_evaluations.sh \
  unsupervised "$unsupervised_checkpoint" 1 >> "$unsupervised_recovery_log" 2>&1 &
unsupervised_recovery_pid=$!

supervised_recovery_status=0
unsupervised_recovery_status=0
wait "$supervised_recovery_pid" || supervised_recovery_status=$?
wait "$unsupervised_recovery_pid" || unsupervised_recovery_status=$?
cat "$supervised_recovery_log" >> "$audit_log"
cat "$unsupervised_recovery_log" >> "$audit_log"
if ((supervised_recovery_status != 0 || unsupervised_recovery_status != 0)); then
  echo "Trained-model evaluation recovery failed: supervised=$supervised_recovery_status unsupervised=$unsupervised_recovery_status" >> "$audit_log"
  exit 1
fi

ensure_official_evaluation() {
  local variant="$1"
  local config="$2"
  local experiment="$3"
  local recovery_log="outputs/semantickitti/${variant}_recovery.log"
  local max_attempts="${EVAL_MAX_ATTEMPTS:-3}"
  local attempt

  if conda run --no-capture-output -n cm_inter4d \
    python scripts/verify_semantickitti_evaluation.py \
    --variant "$variant" --mode click >> "$audit_log" 2>&1; then
    return 0
  fi

  : > "$recovery_log"
  for ((attempt = 1; attempt <= max_attempts; attempt++)); do
    echo "[$(date --iso-8601=seconds)] Recovering $variant attempt $attempt" >> "$recovery_log"
    if env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=12 \
      /home/magic/anaconda3/bin/conda run --no-capture-output -n cm_inter4d \
      python main.py --config "$config" --validate \
      --set "general.experiment_name=$experiment" >> "$recovery_log" 2>&1 && \
      conda run --no-capture-output -n cm_inter4d \
      python scripts/verify_semantickitti_evaluation.py \
      --variant "$variant" --mode click >> "$recovery_log" 2>&1; then
      cat "$recovery_log" >> "$audit_log"
      return 0
    fi
    if ((attempt < max_attempts)); then
      sleep 30
    fi
  done
  cat "$recovery_log" >> "$audit_log"
  return 1
}

ensure_official_evaluation \
  official-common conf/experiments/semantickitti_baseline.yaml \
  SemanticKITTI-official-baseline-full-run
ensure_official_evaluation \
  official-serial conf/experiments/semantickitti_baseline_serial.yaml \
  SemanticKITTI-official-baseline-serial-full-run

python scripts/watch_semantickitti_pipeline.py >> "$audit_log" 2>&1

run_audit() {
  local output_name="$1"
  shift
  local output_path="outputs/semantickitti/${output_name}.json"
  if ! conda run --no-capture-output -n cm_inter4d \
    python "$@" > "$output_path" 2>> "$audit_log"; then
    cat "$output_path" >> "$audit_log"
    return 1
  fi
  cat "$output_path" >> "$audit_log"
}

run_audit audit_unsupervised_data \
  scripts/audit_semantickitti_unsupervised_data.py --samples 9
run_audit audit_interactions scripts/audit_semantickitti_interactions.py
run_audit audit_text_encoder scripts/audit_semantickitti_text_encoder.py
run_audit audit_evaluation_matrix scripts/audit_semantickitti_evaluation_matrix.py
run_audit audit_full_label_remap scripts/audit_semantickitti_full_label_remap.py
conda run --no-capture-output -n cm_inter4d \
  python scripts/collect_semantickitti_results.py >> "$audit_log" 2>&1
