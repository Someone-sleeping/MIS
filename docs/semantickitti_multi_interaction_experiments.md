# SemanticKITTI multi-interaction experiments

## Unsupervised open-vocabulary v4 result

The GPU 1 v4 run completed five CLIP-alignment epochs from the frozen
unsupervised interactive checkpoint. Only the 82,560 parameters in
`point_clip_projection` were trainable. A post-training comparison of 441
common checkpoint tensors found exactly four changed projection tensors and no
changed backbone or interaction-decoder tensor. The final checkpoint is
`saved/semantickitti-unsup-openvocab-v4-stable-20260803/last.ckpt` (SHA-256
`38e1646a3831f3c16bd9e58da401b2cba77530b5765882dadf7a2714136b06df`).

All rows below use all 4,071 sequence 08 frames and passed the strict coverage,
IoU@1-10, and NoC verification. IoU values are percentages.

| Mode | IoU@1 | IoU@2 | IoU@3 | IoU@4 | IoU@5 | IoU@6 | IoU@7 | IoU@8 | IoU@9 | IoU@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| click | 29.89 | 32.19 | 33.22 | 33.82 | 34.29 | 34.55 | 35.01 | 35.28 | 35.47 | 35.62 |
| line | 28.25 | 32.55 | 34.63 | 35.70 | 36.33 | 36.80 | 37.24 | 37.59 | 37.88 | 38.12 |
| box | 30.48 | 34.25 | 35.85 | 36.84 | 37.39 | 37.64 | 37.82 | 37.97 | 38.07 | 38.18 |
| text | 19.39 | 20.22 | 20.66 | 21.21 | 21.65 | 22.09 | 22.59 | 22.96 | 23.22 | 23.42 |
| unified | 32.46 | 34.49 | 35.29 | 35.77 | 36.12 | 36.22 | 36.29 | 36.32 | 36.35 | 36.30 |

Compared with the previous text prior, grounded text improves IoU@1 from 6.44
to 19.39 and IoU@10 from 11.63 to 23.42. The first-box local seed improves box
IoU@1 from 29.27 to 30.48 while preserving IoU@10 within 0.08 points. Unified
IoU@1 improves from 30.07 to 32.46, with IoU@10 changing from 36.74 to 36.30.
The full result and audit notes are in
`results/semantickitti_openvocab_v4/README.md`.

Launch the final checkpoint on GPU 1 with the rich SemanticKITTI scene:

```bash
./scripts/run_semantickitti_openvocab_v4_ui_gpu1.sh
```

All comparisons use sequence 08, one sweep, 0.1 m voxels, batch size 1 per GPU,
and the same ten-interaction budget. Reported IoU values are fractions internally
and are converted to percentages only in result tables.

Both trainable variants run the complete 30-epoch schedule over all 19,130
frames from SemanticKITTI sequences 00-07, 09, and 10
(`train_frame_stride=1`). The validation split is also not subsampled: all
4,071 frames from sequence 08 (000000-004070) are used. Final collection rejects
duplicate paths or any train/validation overlap.

The common evaluation performs ten ranked-error batches and reports IoU@1
through IoU@10 after ten forward passes. Each batch selects up to N highest
error regions, where N is the scene object count; it does not require exactly
one correction anchor for every object. This keeps the batch protocol aligned
across variants. The released checkpoint is additionally evaluated with
`evaluation.parallel_prompt_rounds=false` to reproduce the much slower original
object-serial simulator and its average-clicks-per-object counter exactly.

Each sampled correction anchor adds one token for every enabled modality. Click
tokens store points; line tokens store successive strokes; the first box for an
object covers its extent and later boxes cover local correction regions; text
tokens pair the class phrase with the current interaction location. Box features
pool all scene points inside the selected volume, including clutter, and never
use the target mask as the token feature set. `unified` emits all four token
types at each sampled anchor before the shared interaction encoder.

For reference, Table I of the official Interactive4D paper reports the 3D
multi-object SemanticKITTI model at IoU@1/2/3/4/5/10 of
77.4/84.9/87.0/88.3/89.1/91.2 percent and NoC@80/85/90 of
2.53/2.97/3.62. These published values are kept separate from all locally
rerun metrics. The source is
https://ilya-fradlin.github.io/Interactive4D/static/interactive4d.pdf.

## Variants

- `official-click-common-protocol`: the released SemanticKITTI sweep-1
  checkpoint and original click encoding under the common parallel
  ranked-error-batch protocol.
- `official-click-released-object-serial`: the same released checkpoint and
  click path under the original object-serial simulator.
- `supervised-multi`: starts from the released checkpoint and trains click,
  line, box, and CLIP-text prompts with SemanticKITTI panoptic labels.
- `unsupervised-multi`: never reads SemanticKITTI label files during training.
  It builds pseudo objects from connected components in the LiDAR range image,
  initializes from an unsupervised sparse-convolution backbone, and uses the
  frozen local CLIP text tower. The geometry-pseudo dataset removes every
  `label_filepath` from its in-memory training metadata, while separately
  constructed supervised and validation datasets retain their required labels.
  Semantic class phrases are supplied only at validation time as user prompts,
  never as training targets. Its training text is the generic phrase `object`
  and `text_alignment_coef=0`, so the unsupervised text row measures zero-shot
  transfer from the frozen CLIP text tower, not SemanticKITTI-trained semantic
  point-text alignment.

## Commands

```bash
conda activate cm_inter4d
./scripts/run_semantickitti_experiments.sh prepare
CUDA_VISIBLE_DEVICES=0 ./scripts/run_semantickitti_experiments.sh baseline
CUDA_VISIBLE_DEVICES=0 ./scripts/run_semantickitti_experiments.sh baseline-serial
CUDA_VISIBLE_DEVICES=0 ./scripts/run_semantickitti_experiments.sh train-supervised
CUDA_VISIBLE_DEVICES=1 ./scripts/run_semantickitti_experiments.sh train-unsupervised
```

For unattended full training with automatic resume from the latest epoch-level
checkpoint (up to three attempts), use:

```bash
./scripts/run_semantickitti_training_resilient.sh \
  supervised 0 outputs/semantickitti/supervised_train.log
./scripts/run_semantickitti_training_resilient.sh \
  unsupervised 1 outputs/semantickitti/unsupervised_train.log
```

For a machine-readable live health snapshot, or a five-minute watchdog loop:

```bash
python scripts/watch_semantickitti_pipeline.py
python scripts/watch_semantickitti_pipeline.py --watch --interval 300
```

The watchdog atomically updates `outputs/semantickitti/progress.json` with log
freshness, epoch progress, fatal-pattern counts, checkpoints, GPUs, tmux
sessions, completed evaluations, and final-result presence. A running training
session with no log update for 15 minutes is marked unhealthy. After both GPU
pipelines exit, the finalizer forces one fresh snapshot; the collector requires
both trainings complete, zero fatal patterns, no active pipeline sessions, and
all ten trained-model evaluation directories before writing results.

Evaluate each trained checkpoint with `click`, `line`, `box`, `text`, and `unified`:

```bash
CUDA_VISIBLE_DEVICES=0 ./scripts/run_semantickitti_experiments.sh evaluate \
  supervised saved/SemanticKITTI-supervised-multi-full-run/last.ckpt unified
```

Run all five prompt evaluations and summarize completed experiments:

```bash
./scripts/run_all_semantickitti_evaluations.sh \
  supervised saved/SemanticKITTI-supervised-multi-full-run/last.ckpt 0
./scripts/run_all_semantickitti_evaluations.sh \
  unsupervised saved/SemanticKITTI-unsupervised-multi-full-run/last.ckpt 1
python scripts/summarize_semantickitti_metrics.py \
  baseline=saved/SemanticKITTI-official-baseline-full-run \
  supervised-unified=saved/YYYY-MM-DD_HHMMSS-SemanticKITTI-supervised-unified-eval
```

`run_all_semantickitti_evaluations.sh` retries each full interaction-mode
evaluation up to three times (`EVAL_MAX_ATTEMPTS`) before stopping the pipeline.
A mode is accepted only after its protocol, checkpoint, all 4,071 sequence 08
frames, IoU@1-10, and NoC@50/65/80/85/90 pass the post-run verifier. Completed
modes are detected and skipped when the script is restarted. After both primary
GPU pipelines exit, the finalizer runs supervised and unsupervised recovery
passes in parallel on GPUs 0 and 1; these passes therefore compute only missing
or invalid modes. The released object-serial baseline and the common click
baseline use the same retry limit.

Validation compacts object IDs when an object vanishes during 0.1 m voxelization.
The same old-to-new mapping is applied to the quantized mask, original-resolution
mask, click dictionary, semantic lookup, and prompt-round object count before
inverse-map evaluation.
`evaluation.remap_full_labels_after_quantization=true` is a required protocol
field, so metrics produced before this mapping rule are rejected and rerun. The
regression audit includes sequence 08 frame `001622`, where a one-point object
is absent from the voxelized cloud, in addition to a deterministic synthetic case.

For unattended execution, `continue_semantickitti_gpu0.sh` waits for the common
official baseline, trains and evaluates the supervised model, and then runs the
released object-serial baseline. The GPU 1 counterpart waits for unsupervised
training and then evaluates that checkpoint. Both stop immediately if the
expected preceding result is missing or failed. After both GPU pipelines end,
`finalize_semantickitti_results.sh` requires all twelve complete metric sets and
both final checkpoints. It first verifies the two official baselines against
their exact protocol and 4,071-frame runtime coverage, automatically rerunning
either one up to three times on the now-idle GPU 0 if recovery is required. It
then runs a guarded geometry-pseudo data audit in
which any SemanticKITTI `.label` read is fatal, followed by an accumulated-token
interaction audit for click, line, box, and grounded text. A separate offline
CLIP audit verifies local model completeness, frozen text-tower parameters,
trainable task projection, finite deterministic English/Chinese encoding, and
non-collapsed text features. This is a pipeline-integrity check; semantic text
quality is measured only by the sequence 08 evaluation. The finalizer then
writes the audited table and machine-readable values under
`results/semantickitti_multi_interaction/`. The report includes absolute
IoU@1-10 and NoC values plus baseline-relative deltas; the same deltas are
available in `comparisons.json`.

The individual audits and strict final collection can also be run directly:

```bash
conda activate cm_inter4d
python scripts/audit_semantickitti_unsupervised_data.py --samples 9
python scripts/audit_semantickitti_interactions.py
python scripts/audit_semantickitti_text_encoder.py
python scripts/audit_semantickitti_evaluation_matrix.py
python scripts/audit_semantickitti_full_label_remap.py
python scripts/verify_semantickitti_evaluation.py \
  --variant official-common --mode click
python scripts/collect_semantickitti_results.py
```

The automatic finalizer stores the five audit results as parseable files at
`outputs/semantickitti/audit_unsupervised_data.json`,
`audit_interactions.json`, `audit_text_encoder.json`, and
`audit_evaluation_matrix.json`, plus `audit_full_label_remap.json`. The collector validates their critical fields
and records their complete payloads in `assets.json`; a missing, malformed, or
failed audit prevents publication of the final table.

The collector intentionally fails until both `epoch=29.ckpt` files, all ten
trained-model evaluations, both official baselines, and every IoU/NoC key are
present. Each evaluation must also contain exactly 4,071 per-frame point-count,
full-resolution IoU, and quantized-IoU records; this runtime coverage check
rejects truncated runs and frames that returned before metric computation. A
successful collection writes:

- `README.md`: the 12-row result table, protocol notes, convergence summary,
  baseline deltas, artifact paths, and reproduction commands.
- `metrics.json`: raw IoU fractions, NoC values, checkpoint paths, interaction
  modes, and prompt protocol for every row.
- `metrics.csv`: spreadsheet-ready IoU percentages and NoC values, including
  interaction modes and raw tokens per sampled correction anchor.
- `metrics.tex`: a CVPR-compatible LaTeX table using `booktabs` and `graphicx`.
- `comparisons.json`: supervised and unsupervised deltas relative to the local
  official common-protocol click baseline.
- `analysis.json`: IoU@1-10 means and gains, early/late interaction gains,
  monotonicity checks, common-round rankings restricted to the parallel
  ranked-error-batch protocol, and separate single-token rankings that exclude
  four-token unified prompts.
- `training_history.json` and `training_history.csv`: all 30 epoch summaries
  for both trainable variants, including target mIoU, loss, global step, and
  learning rate. If resilient training created multiple CSV logger versions,
  records are merged by epoch with the newest version taking precedence; each
  row retains its source CSV path and must end at the exact full-epoch step.
- `checkpoint_metadata.json`, `assets.json`, and `published_reference.json`:
  checkpoint path/epoch/global-step/optimizer/scheduler/state-tensor/size/SHA-256
  integrity, audited dependency
  paths/sizes/SHA-256 digests and splits, and the separately stored published
  reference values.
- `environment.json`: Python, CUDA, framework versions, GPU model/capability,
  conda environment, Git branch/commit, and the exact dirty-file list.
- `completion_audit.json`: machine-readable proof that all 12 rows, 4,071-frame
  coverage, 30 training epochs, final checkpoints, runtime audits, logs, and
  result artifacts passed their completion gates.

Training target mIoU is not a held-out SemanticKITTI semantic metric. It measures
ground-truth object targets for supervised training and geometry-generated pseudo
objects for unsupervised training. Final method comparisons must use the sequence
08 IoU@1-10 and NoC values in the result table.

During automatic sequence 08 evaluation, ground truth is available only to the
user simulator and metric computation. Text evaluation is grounded class text:
the class phrase is paired with each simulated correction anchor. A unified
batch emits click, line, box, and grounded-text tokens for those anchors, so
`IoU@k` compares ranked-error-batch iterations rather than an equal raw token
count.
