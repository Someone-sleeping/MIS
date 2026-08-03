#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

checkpoint="${1:-saved/semantickitti-unsup-openvocab-v4-stable-20260803/last.ckpt}"
run_prefix="${INTER4D_EVAL_PREFIX:-semantickitti-unsup-openvocab-v4-stable-20260803}"
gpu="${INTER4D_GPU:-1}"
max_attempts="${EVAL_MAX_ATTEMPTS:-3}"
log_dir="outputs/semantickitti/openvocab_v4/evaluations"
mkdir -p "$log_dir"

evaluate_mode() {
  local mode="$1"
  local modes="[$mode]"
  local run_name="${run_prefix}-SemanticKITTI-unsupervised-${mode}-eval"
  local log_file="${log_dir}/${mode}.log"
  if [[ "$mode" == "unified" ]]; then
    modes="[click,line,box,text]"
  fi

  local attempt=1
  while (( attempt <= max_attempts )); do
    echo "[$(date --iso-8601=seconds)] ${mode}: attempt ${attempt} on GPU ${gpu}" | tee -a "$log_file"
    if CUDA_VISIBLE_DEVICES="$gpu" \
      INTER4D_RUN_NAME="$run_name" \
      TOKENIZERS_PARALLELISM=false \
      OMP_NUM_THREADS=12 \
      PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128,garbage_collection_threshold:0.8" \
      conda run --no-capture-output -n cm_inter4d python main.py \
        --config conf/experiments/semantickitti_unsupervised_clip_multi.yaml \
        --validate \
        --ckpt_path "$checkpoint" \
        --set "interactions.modes=$modes" \
        --set interactions.mode_dropout=0.0 \
        --set data.datasets.validation_frame_stride=1 \
        --set data.dataloader.voxel_size=0.1 \
        --set evaluation.parallel_prompt_rounds=true \
        --set trainer.num_devices=1 \
        2>&1 | tee -a "$log_file" && \
      conda run --no-capture-output -n cm_inter4d \
        python scripts/verify_semantickitti_evaluation.py \
          --variant unsupervised \
          --mode "$mode" \
          --checkpoint "$checkpoint" \
        2>&1 | tee -a "$log_file"; then
      echo "[$(date --iso-8601=seconds)] ${mode}: complete" | tee -a "$log_file"
      return 0
    fi
    attempt=$((attempt + 1))
    if (( attempt <= max_attempts )); then
      sleep 30
    fi
  done
  return 1
}

if [[ -n "${EVAL_ONLY_MODE:-}" ]]; then
  evaluate_mode "$EVAL_ONLY_MODE"
  exit 0
fi

for mode in click line box text unified; do
  evaluate_mode "$mode"
done

conda run --no-capture-output -n cm_inter4d \
  python scripts/summarize_semantickitti_metrics.py \
    "click=saved/${run_prefix}-SemanticKITTI-unsupervised-click-eval" \
    "line=saved/${run_prefix}-SemanticKITTI-unsupervised-line-eval" \
    "box=saved/${run_prefix}-SemanticKITTI-unsupervised-box-eval" \
    "text=saved/${run_prefix}-SemanticKITTI-unsupervised-text-eval" \
    "unified=saved/${run_prefix}-SemanticKITTI-unsupervised-unified-eval" \
  | tee "${log_dir}/summary.txt"
