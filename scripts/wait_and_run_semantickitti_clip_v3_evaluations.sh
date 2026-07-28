#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

checkpoint="saved/semantickitti-unsup-clip-v3-cliponly-20260728/last.ckpt"
pipeline_session="${CLIP_PIPELINE_SESSION:-sk_rgb_clip_pipeline}"
log_file="outputs/semantickitti/clip_v3_evaluation_pipeline.log"

mkdir -p "$(dirname "$log_file")"
echo "[$(date --iso-8601=seconds)] waiting for CLIP v3 pipeline" | tee -a "$log_file"

while tmux has-session -t "$pipeline_session" 2>/dev/null; do
  sleep 60
done

if [[ ! -f "$checkpoint" ]]; then
  echo "[$(date --iso-8601=seconds)] missing checkpoint: $checkpoint" | tee -a "$log_file"
  exit 1
fi

checkpoint_epoch="$(
  conda run --no-capture-output -n cm_inter4d python -c \
    "import torch; print(int(torch.load('$checkpoint', map_location='cpu')['epoch']))"
)"
if [[ "$checkpoint_epoch" != "2" ]]; then
  echo "[$(date --iso-8601=seconds)] incomplete checkpoint epoch: $checkpoint_epoch" | tee -a "$log_file"
  exit 1
fi

echo "[$(date --iso-8601=seconds)] checkpoint complete; starting full evaluations" | tee -a "$log_file"
bash scripts/run_semantickitti_clip_v3_evaluations.sh "$checkpoint" 2>&1 | tee -a "$log_file"
echo "[$(date --iso-8601=seconds)] all evaluations complete" | tee -a "$log_file"
