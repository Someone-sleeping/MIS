#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p outputs/semantickitti

while tmux has-session -t sk_unsup 2>/dev/null; do
  sleep 30
done

checkpoint="saved/SemanticKITTI-unsupervised-multi-full-run/last.ckpt"
final_checkpoint="saved/SemanticKITTI-unsupervised-multi-full-run/epoch=29.ckpt"
if [[ ! -s "$checkpoint" || ! -s "$final_checkpoint" ]]; then
  echo "Unsupervised training did not finish successfully; evaluation pipeline stopped."
  exit 1
fi

./scripts/run_all_semantickitti_evaluations.sh unsupervised "$checkpoint" 1 \
  > outputs/semantickitti/unsupervised_eval.log 2>&1
