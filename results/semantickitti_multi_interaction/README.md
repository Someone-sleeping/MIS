# SemanticKITTI Multi-Interaction Results

Sequence 08, all 4,071 frames, one sweep, and 0.1 m voxels.
The released object-serial click baseline is reported separately; all other rows use ten parallel ranked-error batches for direct comparison.
IoU values are percentages in this table; raw fractions are retained in `metrics.json`.

Published Table I reference for the 3D multi-object model: IoU@1/2/3/4/5/10 =
77.4/84.9/87.0/88.3/89.1/91.2%, and NoC@80/85/90 = 2.53/2.97/3.62.
These are reference values only; every row below is collected from the local full reruns.

## Protocol Notes

- Under the common protocol, `IoU@k` means k batched correction iterations. Each iteration selects up to N highest-ranked error regions, where N is the scene object count; this need not give exactly one anchor to every object.
- Click, line, and box rows emit the corresponding modality at each sampled correction anchor and accumulate prompt history.
- Text is grounded class text: the class phrase is paired with the simulated user's object anchor; it is not ungrounded global category retrieval.
- Supervised text uses class-alignment loss. Unsupervised training uses only the generic phrase `object` with zero text-alignment weight, so its text results measure zero-shot transfer from the frozen CLIP tower rather than SemanticKITTI-trained semantic alignment.
- A unified round contains click, line, box, and grounded-text tokens together, so it uses a larger token budget than a single-mode round.
- Ground-truth masks are used only by the evaluation user simulator and metric computation, never as model inputs or training targets in the unsupervised run.

| Variant | IoU@1 (%) | IoU@2 (%) | IoU@3 (%) | IoU@4 (%) | IoU@5 (%) | IoU@6 (%) | IoU@7 (%) | IoU@8 (%) | IoU@9 (%) | IoU@10 (%) | NoC@50 | NoC@65 | NoC@80 | NoC@85 | NoC@90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| official-click-released-object-serial | 78.24 | 85.67 | 87.77 | 89.01 | 89.83 | 90.45 | 90.97 | 91.38 | 91.71 | 91.98 | 1.00 | 1.01 | 1.43 | 2.48 | 5.13 |
| official-click-common-protocol | 78.24 | 85.17 | 87.87 | 89.38 | 90.41 | 91.14 | 91.72 | 92.18 | 92.56 | 92.89 | 1.00 | 1.05 | 1.82 | 2.86 | 5.29 |
| supervised-click | 76.76 | 82.84 | 85.22 | 86.63 | 87.61 | 88.33 | 88.85 | 89.33 | 89.72 | 90.09 | 1.00 | 1.09 | 2.43 | 4.09 | 7.03 |
| supervised-line | 80.06 | 83.91 | 85.52 | 86.53 | 87.22 | 87.78 | 88.23 | 88.62 | 88.95 | 89.25 | 1.00 | 1.02 | 2.13 | 4.07 | 7.36 |
| supervised-box | 70.14 | 83.91 | 86.14 | 87.10 | 87.69 | 88.11 | 88.46 | 88.73 | 88.98 | 89.21 | 1.01 | 1.29 | 2.44 | 4.08 | 7.33 |
| supervised-text | 56.14 | 58.95 | 60.70 | 62.23 | 63.21 | 63.95 | 64.56 | 65.05 | 65.60 | 66.27 | 2.39 | 6.00 | 9.01 | 9.69 | 9.97 |
| supervised-unified | 83.07 | 86.74 | 88.20 | 89.14 | 89.81 | 90.28 | 90.67 | 91.01 | 91.31 | 91.59 | 1.00 | 1.00 | 1.48 | 2.70 | 5.63 |
| unsupervised-click | 17.77 | 20.33 | 22.63 | 24.46 | 26.35 | 28.34 | 30.23 | 31.85 | 33.35 | 34.77 | 9.99 | 10.00 | 10.00 | 10.00 | 10.00 |
| unsupervised-line | 22.88 | 24.12 | 25.96 | 27.51 | 29.14 | 30.85 | 32.33 | 33.50 | 34.52 | 35.39 | 9.96 | 10.00 | 10.00 | 10.00 | 10.00 |
| unsupervised-box | 28.24 | 30.91 | 32.71 | 34.52 | 36.38 | 38.39 | 40.20 | 41.67 | 42.83 | 43.88 | 9.42 | 10.00 | 10.00 | 10.00 | 10.00 |
| unsupervised-text | 5.81 | 6.22 | 6.44 | 6.66 | 7.01 | 7.40 | 7.88 | 8.34 | 8.83 | 9.26 | 10.00 | 10.00 | 10.00 | 10.00 | 10.00 |
| unsupervised-unified | 29.85 | 31.60 | 33.25 | 34.86 | 36.77 | 38.94 | 40.89 | 42.58 | 43.90 | 45.03 | 9.34 | 10.00 | 10.00 | 10.00 | 10.00 |

## Interaction Curve Analysis

Round rankings use only the common parallel ranked-error-batch protocol. Mean IoU is the arithmetic mean over iterations 1-10. Unified rows use four tokens per anchor; separate single-token rankings exclude them.

| Variant | Mean IoU@1-10 (%) | Gain @1 to @10 | Early Gain @1 to @3 | Late Gain @5 to @10 | Decreasing Steps |
| --- | ---: | ---: | ---: | ---: | --- |
| official-click-released-object-serial | 88.70 | +13.73 | +9.53 | +2.14 | none |
| official-click-common-protocol | 89.15 | +14.65 | +9.63 | +2.48 | none |
| supervised-click | 86.54 | +13.33 | +8.47 | +2.48 | none |
| supervised-line | 86.61 | +9.18 | +5.46 | +2.02 | none |
| supervised-box | 85.85 | +19.07 | +16.01 | +1.52 | none |
| supervised-text | 62.67 | +10.13 | +4.56 | +3.05 | none |
| supervised-unified | 89.18 | +8.52 | +5.13 | +1.78 | none |
| unsupervised-click | 27.01 | +17.00 | +4.86 | +8.41 | none |
| unsupervised-line | 29.62 | +12.51 | +3.07 | +6.25 | none |
| unsupervised-box | 36.97 | +15.64 | +4.48 | +7.50 | none |
| unsupervised-text | 7.39 | +3.45 | +0.63 | +2.25 | none |
| unsupervised-unified | 37.77 | +15.18 | +3.40 | +8.25 | none |

- Best mean IoU@1-10 by common-protocol round: `supervised-unified`.
- Best IoU@10 by common-protocol round: `official-click-common-protocol`.
- Best NoC@90 by common-protocol round: `official-click-common-protocol` (lower is better).
- Best single-token mean IoU@1-10: `official-click-common-protocol`.
- Best single-token IoU@10: `official-click-common-protocol`.
- Best single-token NoC@90: `official-click-common-protocol` (lower is better).

## Training Convergence

Training target mIoU measures supervised ground-truth objects for the supervised run and geometry-pseudo objects for the unsupervised run; it is not a sequence 08 validation metric.

| Variant | Best Epoch | Best Target mIoU | Final Epoch | Final Target mIoU | Final Loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| supervised | 28 | 86.50 | 29 | 86.50 | 0.5119 |
| unsupervised | 29 | 75.65 | 29 | 75.65 | 1.2264 |

## Deltas vs Official Click

Differences use the common parallel ranked-error-batch baseline. IoU values are percentage points; negative NoC is better.

| Variant | Delta IoU@1 | Delta IoU@5 | Delta IoU@10 | Delta NoC@80 | Delta NoC@85 | Delta NoC@90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| supervised-click | -1.48 | -2.80 | -2.80 | +0.61 | +1.23 | +1.74 |
| supervised-line | +1.82 | -3.19 | -3.64 | +0.31 | +1.21 | +2.08 |
| supervised-box | -8.10 | -2.71 | -3.68 | +0.61 | +1.22 | +2.05 |
| supervised-text | -22.10 | -27.19 | -26.62 | +7.19 | +6.83 | +4.68 |
| supervised-unified | +4.83 | -0.60 | -1.30 | -0.34 | -0.16 | +0.34 |
| unsupervised-click | -60.47 | -64.05 | -58.12 | +8.18 | +7.14 | +4.71 |
| unsupervised-line | -55.36 | -61.26 | -57.50 | +8.18 | +7.14 | +4.71 |
| unsupervised-box | -50.00 | -54.03 | -49.01 | +8.18 | +7.14 | +4.71 |
| unsupervised-text | -72.43 | -83.40 | -83.63 | +8.18 | +7.14 | +4.71 |
| unsupervised-unified | -48.39 | -53.63 | -47.86 | +8.18 | +7.14 | +4.71 |

## Artifacts

- Audited model, tokenizer, and dataset assets: `results/semantickitti_multi_interaction/assets.json`.
- Checkpoint paths, epoch/global-step integrity, sizes, and SHA-256 digests: `results/semantickitti_multi_interaction/checkpoint_metadata.json`.
- Baseline-relative machine-readable deltas: `results/semantickitti_multi_interaction/comparisons.json`.
- Spreadsheet table: `results/semantickitti_multi_interaction/metrics.csv`.
- Paper-ready table: `results/semantickitti_multi_interaction/metrics.tex`.
- Per-epoch convergence history: `results/semantickitti_multi_interaction/training_history.json` and `training_history.csv`.
- Interaction-curve gains, monotonicity checks, common-round rankings, and single-token rankings: `results/semantickitti_multi_interaction/analysis.json`.
- Python, CUDA, package, GPU, and Git provenance: `results/semantickitti_multi_interaction/environment.json`.
- Machine-readable end-to-end completion proof: `results/semantickitti_multi_interaction/completion_audit.json`.
- `official-click-released-object-serial` (released-object-serial): metrics `saved/SemanticKITTI-official-baseline-serial-full-run/csv/version_0/metrics.csv`; checkpoint `official released checkpoint`.
- `official-click-common-protocol` (parallel-ranked-error-batch): metrics `saved/SemanticKITTI-official-baseline-full-run/csv/version_2/metrics.csv`; checkpoint `official released checkpoint`.
- `supervised-click` (parallel-ranked-error-batch): metrics `saved/2026-07-20_160021-SemanticKITTI-supervised-click-eval/csv/version_0/metrics.csv`; checkpoint `saved/SemanticKITTI-supervised-multi-full-run/last.ckpt`.
- `supervised-line` (parallel-ranked-error-batch): metrics `saved/2026-07-20_180034-SemanticKITTI-supervised-line-eval/csv/version_0/metrics.csv`; checkpoint `saved/SemanticKITTI-supervised-multi-full-run/last.ckpt`.
- `supervised-box` (parallel-ranked-error-batch): metrics `saved/2026-07-20_195726-SemanticKITTI-supervised-box-eval/csv/version_0/metrics.csv`; checkpoint `saved/SemanticKITTI-supervised-multi-full-run/last.ckpt`.
- `supervised-text` (parallel-ranked-error-batch): metrics `saved/2026-07-20_221628-SemanticKITTI-supervised-text-eval/csv/version_0/metrics.csv`; checkpoint `saved/SemanticKITTI-supervised-multi-full-run/last.ckpt`.
- `supervised-unified` (parallel-ranked-error-batch): metrics `saved/2026-07-21_002020-SemanticKITTI-supervised-unified-eval/csv/version_0/metrics.csv`; checkpoint `saved/SemanticKITTI-supervised-multi-full-run/last.ckpt`.
- `unsupervised-click` (parallel-ranked-error-batch): metrics `saved/2026-07-21_160647-SemanticKITTI-unsupervised-click-eval/csv/version_0/metrics.csv`; checkpoint `saved/SemanticKITTI-unsupervised-multi-full-run/last.ckpt`.
- `unsupervised-line` (parallel-ranked-error-batch): metrics `saved/2026-07-21_181415-SemanticKITTI-unsupervised-line-eval/csv/version_0/metrics.csv`; checkpoint `saved/SemanticKITTI-unsupervised-multi-full-run/last.ckpt`.
- `unsupervised-box` (parallel-ranked-error-batch): metrics `saved/2026-07-21_201914-SemanticKITTI-unsupervised-box-eval/csv/version_0/metrics.csv`; checkpoint `saved/SemanticKITTI-unsupervised-multi-full-run/last.ckpt`.
- `unsupervised-text` (parallel-ranked-error-batch): metrics `saved/2026-07-21_224600-SemanticKITTI-unsupervised-text-eval/csv/version_0/metrics.csv`; checkpoint `saved/SemanticKITTI-unsupervised-multi-full-run/last.ckpt`.
- `unsupervised-unified` (parallel-ranked-error-batch): metrics `saved/2026-07-22_005329-SemanticKITTI-unsupervised-unified-eval/csv/version_0/metrics.csv`; checkpoint `saved/SemanticKITTI-unsupervised-multi-full-run/last.ckpt`.

## Logs

- Official baseline: `outputs/semantickitti/baseline.log`; recovery reruns are in `official-common_recovery.log`.
- Released object-serial baseline: `outputs/semantickitti/baseline_serial.log`; recovery reruns are in `official-serial_recovery.log`.
- Supervised training/evaluation: `outputs/semantickitti/supervised_train.log` and `outputs/semantickitti/supervised_eval.log`.
- Unsupervised training/evaluation: `outputs/semantickitti/unsupervised_train.log` and `outputs/semantickitti/unsupervised_eval.log`.
- Live pipeline health: `outputs/semantickitti/progress.json` and `outputs/semantickitti/watchdog.log`.
- Strict collection audit: `outputs/semantickitti/collect_results.log`.

## Reproduction

```bash
conda activate cm_inter4d
CUDA_VISIBLE_DEVICES=0 ./scripts/run_semantickitti_experiments.sh baseline
CUDA_VISIBLE_DEVICES=0 ./scripts/run_semantickitti_experiments.sh baseline-serial
./scripts/run_semantickitti_training_resilient.sh supervised 0 outputs/semantickitti/supervised_train.log
./scripts/run_semantickitti_training_resilient.sh unsupervised 1 outputs/semantickitti/unsupervised_train.log
./scripts/run_all_semantickitti_evaluations.sh supervised saved/SemanticKITTI-supervised-multi-full-run/last.ckpt 0
./scripts/run_all_semantickitti_evaluations.sh unsupervised saved/SemanticKITTI-unsupervised-multi-full-run/last.ckpt 1
python scripts/collect_semantickitti_results.py
```

The exact experiment definitions are in `conf/experiments/semantickitti_*.yaml`;
the protocol and individual-mode commands are documented in
`docs/semantickitti_multi_interaction_experiments.md`.
