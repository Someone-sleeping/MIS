#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <supervised|unsupervised> <checkpoint> [gpu]"
  exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
variant="$1"
checkpoint="$2"
gpu="${3:-0}"
max_attempts="${EVAL_MAX_ATTEMPTS:-3}"

conda run --no-capture-output -n cm_inter4d \
  python "$ROOT/scripts/audit_semantickitti_evaluation_matrix.py"

for interaction in click line box text unified; do
  if conda run --no-capture-output -n cm_inter4d \
    python "$ROOT/scripts/verify_semantickitti_evaluation.py" \
    --variant "$variant" --mode "$interaction" --checkpoint "$checkpoint" \
    > /dev/null 2>&1; then
    echo "[$(date --iso-8601=seconds)] Already verified $variant/$interaction; skipping"
    continue
  fi

  attempt=1
  while (( attempt <= max_attempts )); do
    echo "[$(date --iso-8601=seconds)] Evaluating $variant/$interaction attempt $attempt"
    if CUDA_VISIBLE_DEVICES="$gpu" "$ROOT/scripts/run_semantickitti_experiments.sh" \
      evaluate "$variant" "$checkpoint" "$interaction" && \
      conda run --no-capture-output -n cm_inter4d \
      python "$ROOT/scripts/verify_semantickitti_evaluation.py" \
      --variant "$variant" --mode "$interaction" --checkpoint "$checkpoint"; then
      echo "[$(date --iso-8601=seconds)] Completed $variant/$interaction"
      break
    fi
    echo "[$(date --iso-8601=seconds)] Failed $variant/$interaction attempt $attempt"
    attempt=$((attempt + 1))
    if (( attempt <= max_attempts )); then
      sleep 30
    fi
  done
  if (( attempt > max_attempts )); then
    echo "Evaluation failed for $variant/$interaction after $max_attempts attempts"
    exit 1
  fi
done
