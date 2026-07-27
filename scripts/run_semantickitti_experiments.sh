#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"
ENV_NAME="${ENV_NAME:-cm_inter4d}"
ACTION="${1:-help}"

run_python() {
  conda run --no-capture-output -n "$ENV_NAME" python "$@"
}

case "$ACTION" in
  prepare)
    run_python -m datasets.preprocessing.semantickitti_preprocessing preprocess \
      --data_dir "$ROOT/data/SemanticKITTI" \
      --save_dir "$ROOT/datasets/jsons"
    ;;
  baseline)
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" run_python main.py \
      --config conf/experiments/semantickitti_baseline.yaml --validate
    ;;
  baseline-serial)
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" run_python main.py \
      --config conf/experiments/semantickitti_baseline_serial.yaml --validate
    ;;
  train-supervised)
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" run_python main.py \
      --config conf/experiments/semantickitti_supervised_multi.yaml
    ;;
  train-unsupervised)
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}" run_python main.py \
      --config conf/experiments/semantickitti_unsupervised_multi.yaml
    ;;
  evaluate)
    if [[ $# -lt 4 ]]; then
      echo "Usage: $0 evaluate <supervised|unsupervised> <checkpoint> <click|line|box|text|unified>"
      exit 2
    fi
    variant="$2"
    checkpoint="$3"
    interaction="$4"
    config="conf/experiments/semantickitti_${variant}_multi.yaml"
    if [[ "$interaction" == "all" || "$interaction" == "unified" ]]; then
      modes="[click,line,box,text]"
    else
      modes="[$interaction]"
    fi
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" run_python main.py \
      --config "$config" --validate --ckpt_path "$checkpoint" \
      --set "interactions.modes=$modes" \
      --set "interactions.mode_dropout=0.0" \
      --set "general.experiment_name=now-SemanticKITTI-${variant}-${interaction}-eval"
    ;;
  *)
    echo "Usage: $0 {prepare|baseline|baseline-serial|train-supervised|train-unsupervised|evaluate}"
    exit 2
    ;;
esac
