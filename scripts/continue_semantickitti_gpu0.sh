#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p outputs/semantickitti

while tmux has-session -t sk_baseline 2>/dev/null; do
  sleep 30
done

baseline_complete=false
if grep -q "Validate metric" outputs/semantickitti/baseline.log && \
  ! grep -q "Traceback" outputs/semantickitti/baseline.log; then
  baseline_complete=true
fi

baseline_attempt=2
baseline_max_attempts="${EVAL_MAX_ATTEMPTS:-3}"
while [[ "$baseline_complete" != true ]] && (( baseline_attempt <= baseline_max_attempts )); do
  attempt_log="outputs/semantickitti/baseline_attempt${baseline_attempt}.log"
  echo "[$(date --iso-8601=seconds)] Common-protocol baseline attempt $baseline_attempt" > "$attempt_log"
  if env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=12 \
    /home/magic/anaconda3/bin/conda run --no-capture-output -n cm_inter4d \
    python main.py \
    --config conf/experiments/semantickitti_baseline.yaml \
    --validate \
    --set general.experiment_name=SemanticKITTI-official-baseline-full-run \
    >> "$attempt_log" 2>&1 && \
    grep -q "Validate metric" "$attempt_log" && \
    ! grep -q "Traceback" "$attempt_log"; then
    baseline_complete=true
    break
  fi
  baseline_attempt=$((baseline_attempt + 1))
  if (( baseline_attempt <= baseline_max_attempts )); then
    sleep 30
  fi
done

if [[ "$baseline_complete" != true ]]; then
  echo "Baseline evaluation did not finish successfully after $baseline_max_attempts attempts; supervised pipeline stopped."
  exit 1
fi

./scripts/run_semantickitti_training_resilient.sh \
  supervised 0 outputs/semantickitti/supervised_train.log

checkpoint="saved/SemanticKITTI-supervised-multi-full-run/last.ckpt"
final_checkpoint="saved/SemanticKITTI-supervised-multi-full-run/epoch=29.ckpt"
if [[ ! -s "$checkpoint" || ! -s "$final_checkpoint" ]]; then
  echo "Completed supervised checkpoints missing: $checkpoint / $final_checkpoint"
  exit 1
fi

./scripts/run_all_semantickitti_evaluations.sh supervised "$checkpoint" 0 \
  > outputs/semantickitti/supervised_eval.log 2>&1

serial_log="outputs/semantickitti/baseline_serial.log"
serial_max_attempts="${EVAL_MAX_ATTEMPTS:-3}"
serial_attempt=1
: > "$serial_log"
while (( serial_attempt <= serial_max_attempts )); do
  echo "[$(date --iso-8601=seconds)] Released object-serial baseline attempt $serial_attempt" >> "$serial_log"
  if env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=12 \
    /home/magic/anaconda3/bin/conda run --no-capture-output -n cm_inter4d \
    python main.py \
    --config conf/experiments/semantickitti_baseline_serial.yaml \
    --validate \
    --set general.experiment_name=SemanticKITTI-official-baseline-serial-full-run \
    >> "$serial_log" 2>&1 && \
    /home/magic/anaconda3/bin/conda run --no-capture-output -n cm_inter4d \
    python scripts/verify_semantickitti_evaluation.py \
    --variant official-serial --mode click >> "$serial_log" 2>&1; then
    echo "[$(date --iso-8601=seconds)] Released object-serial baseline completed" >> "$serial_log"
    break
  fi
  echo "[$(date --iso-8601=seconds)] Released object-serial baseline attempt $serial_attempt failed" >> "$serial_log"
  serial_attempt=$((serial_attempt + 1))
  if (( serial_attempt <= serial_max_attempts )); then
    sleep 30
  fi
done
if (( serial_attempt > serial_max_attempts )); then
  echo "Released object-serial baseline failed after $serial_max_attempts attempts" >> "$serial_log"
  exit 1
fi
