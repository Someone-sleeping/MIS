#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 <supervised|unsupervised> <gpu> <log-path>"
  exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
variant="$1"
gpu="$2"
log_path="$3"
max_attempts="${MAX_TRAIN_ATTEMPTS:-3}"

case "$variant" in
  supervised)
    config="conf/experiments/semantickitti_supervised_multi.yaml"
    experiment="SemanticKITTI-supervised-multi-full-run"
    ;;
  unsupervised)
    config="conf/experiments/semantickitti_unsupervised_multi.yaml"
    experiment="SemanticKITTI-unsupervised-multi-full-run"
    ;;
  *)
    echo "Unknown variant: $variant"
    exit 2
    ;;
esac

cd "$ROOT"
mkdir -p "$(dirname "$log_path")"
checkpoint_dir="saved/$experiment"
last_checkpoint="$checkpoint_dir/last.ckpt"
final_checkpoint="$checkpoint_dir/epoch=29.ckpt"

if [[ ! -s "$last_checkpoint" ]]; then
  : > "$log_path"
fi

for ((attempt = 1; attempt <= max_attempts; attempt++)); do
  if [[ -s "$final_checkpoint" ]]; then
    echo "[$(date --iso-8601=seconds)] Complete checkpoint already present: $final_checkpoint" >> "$log_path"
    exit 0
  fi

  args=(
    main.py
    --config "$config"
    --set "general.experiment_name=$experiment"
  )
  if [[ -s "$last_checkpoint" ]]; then
    echo "[$(date --iso-8601=seconds)] Resuming attempt $attempt from $last_checkpoint" >> "$log_path"
    args+=(--ckpt_path "$last_checkpoint")
  else
    echo "[$(date --iso-8601=seconds)] Starting attempt $attempt from configured initialization" >> "$log_path"
  fi

  set +e
  env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=12 \
    /home/magic/anaconda3/bin/conda run --no-capture-output -n cm_inter4d \
    python "${args[@]}" >> "$log_path" 2>&1
  status=$?
  set -e

  if [[ -s "$final_checkpoint" ]]; then
    echo "[$(date --iso-8601=seconds)] Training completed on attempt $attempt" >> "$log_path"
    exit 0
  fi

  echo "[$(date --iso-8601=seconds)] Attempt $attempt exited with status $status before epoch 29" >> "$log_path"
  if ((attempt < max_attempts)); then
    sleep 60
  fi
done

echo "Training failed to produce $final_checkpoint after $max_attempts attempts" >> "$log_path"
exit 1
