#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

checkpoint="${1:-saved/semantickitti-unsup-openvocab-v4-stable-20260803/last.ckpt}"
scenes="${2:-interactive_scenes_semantickitti_rich}"
gpu="${INTER4D_GPU:-1}"

exec env \
  CUDA_VISIBLE_DEVICES="$gpu" \
  OMP_NUM_THREADS=12 \
  TOKENIZERS_PARALLELISM=false \
  conda run --no-capture-output -n cm_inter4d python scripts/run_UI.py \
    --config conf/experiments/semantickitti_unsupervised_clip_multi.yaml \
    --weights "$checkpoint" \
    --dataset_scenes "$scenes" \
    --point_type pointcloud \
    --voxel_size 0.15
