#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

run_name="${INTER4D_RUN_NAME:-semantickitti-unsup-openvocab-v4-stable-20260803}"
gpu="${INTER4D_GPU:-1}"
log_dir="outputs/semantickitti/openvocab_v4"
mkdir -p "$log_dir"

CUDA_VISIBLE_DEVICES="$gpu" \
INTER4D_RUN_NAME="$run_name" \
TOKENIZERS_PARALLELISM=false \
OMP_NUM_THREADS=12 \
PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128,garbage_collection_threshold:0.8" \
conda run --no-capture-output -n cm_inter4d python main.py \
  --config conf/experiments/semantickitti_unsupervised_clip_multi.yaml \
  --set trainer.num_devices=1 \
  2>&1 | tee "$log_dir/${run_name}.log"
