#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

run_name="${INTER4D_RUN_NAME:-semantickitti-unsup-openvocab-v4-stable-20260803}"
run_dir="saved/${run_name}"
checkpoint="${run_dir}/last.ckpt"
audit_dir="outputs/semantickitti/openvocab_v4/audits"
pipeline_log="outputs/semantickitti/openvocab_v4/pipeline.log"
mkdir -p "$audit_dir"

while pgrep -f "[p]ython main.py --config conf/experiments/semantickitti_unsupervised_clip_multi.yaml --set trainer.num_devices=1" >/dev/null; do
  sleep 30
done

if [[ ! -s "${run_dir}/epoch=04.ckpt" || ! -s "$checkpoint" ]]; then
  echo "Training ended without the final v4 checkpoint." | tee -a "$pipeline_log"
  exit 1
fi

conda run -n cm_inter4d python -c \
  "import torch; c=torch.load('$checkpoint', map_location='cpu'); assert c['epoch']==4 and c['global_step']==47825, (c['epoch'], c['global_step'])" \
  2>&1 | tee -a "$pipeline_log"

conda run -n cm_inter4d python scripts/audit_clip_only_checkpoint.py \
  --before saved/semantickitti-unsup-clip-v3-cliponly-20260728/last.ckpt \
  --after "$checkpoint" \
  2>&1 | tee "$audit_dir/checkpoint.json"
conda run -n cm_inter4d python scripts/audit_semantickitti_unsupervised_data.py \
  --data-only --samples 9 \
  2>&1 | tee "$audit_dir/unsupervised_data.json"
conda run -n cm_inter4d python scripts/audit_semantickitti_clip_alignment.py \
  2>&1 | tee "$audit_dir/clip_alignment.log"
conda run -n cm_inter4d python scripts/audit_semantickitti_interactions.py \
  2>&1 | tee "$audit_dir/interactions.json"

INTER4D_GPU=1 \
INTER4D_EVAL_PREFIX="$run_name" \
scripts/run_semantickitti_openvocab_v4_evaluations.sh "$checkpoint" \
  2>&1 | tee -a "$pipeline_log"
