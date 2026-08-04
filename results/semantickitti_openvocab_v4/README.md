# SemanticKITTI unsupervised open-vocabulary v4

This result uses sequence 08, one sweep, 0.1 m evaluation voxels, batch size
one, parallel ranked-error prompt rounds, and all 4,071 validation frames.
IoU values in this table are percentages. Every row passed the strict runtime
coverage check and contains IoU@1-10 and NoC@50/65/80/85/90.

| Mode | IoU@1 | IoU@2 | IoU@3 | IoU@4 | IoU@5 | IoU@6 | IoU@7 | IoU@8 | IoU@9 | IoU@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| click | 29.89 | 32.19 | 33.22 | 33.82 | 34.29 | 34.55 | 35.01 | 35.28 | 35.47 | 35.62 |
| line | 28.25 | 32.55 | 34.63 | 35.70 | 36.33 | 36.80 | 37.24 | 37.59 | 37.88 | 38.12 |
| box | 30.48 | 34.25 | 35.85 | 36.84 | 37.39 | 37.64 | 37.82 | 37.97 | 38.07 | 38.18 |
| text | 19.39 | 20.22 | 20.66 | 21.21 | 21.65 | 22.09 | 22.59 | 22.96 | 23.22 | 23.42 |
| unified | 32.46 | 34.49 | 35.29 | 35.77 | 36.12 | 36.22 | 36.29 | 36.32 | 36.35 | 36.30 |

All NoC@50/65/80/85/90 values are 10.00 except click NoC@50 (9.90), line
NoC@50 (9.80), box NoC@50 (9.70), and unified NoC@50 (9.80).

## Main comparisons

- Box IoU@1 improves from 29.27 to 30.48 (+1.21 points); IoU@10 changes
  from 38.26 to 38.18 (-0.08).
- Grounded text IoU@1 improves from 6.44 to 19.39 (+12.95 points), and
  IoU@10 improves from 11.63 to 23.42 (+11.79).
- Unified IoU@1 improves from 30.07 to 32.46 (+2.39 points); IoU@10 changes
  from 36.74 to 36.30 (-0.44).

## Artifacts

- Checkpoint: `saved/semantickitti-unsup-openvocab-v4-stable-20260803/last.ckpt`
- Checkpoint SHA-256: `38e1646a3831f3c16bd9e58da401b2cba77530b5765882dadf7a2714136b06df`
- W&B training run: `semantickitti-unsup-openvocab-v4-stable-20260803`
- Evaluation summary: `outputs/semantickitti/openvocab_v4/evaluations/summary.txt`
- Audits: `outputs/semantickitti/openvocab_v4/audits/`

The final frozen-parameter audit compared 441 common tensors. Only the four
weights and biases in `point_clip_projection` changed; no backbone or
interactive-decoder tensor changed. The data audit observed zero retained label
paths and zero SemanticKITTI label reads across all 19,130 training frames.

## Interactive UI

```bash
cd /home/magic/magic/cm/codex/Interactive4D
./scripts/run_semantickitti_openvocab_v4_ui_gpu1.sh
```

The default rich scene is `interactive_scenes_semantickitti_rich`, containing
`scene_01_4049_4049`. The UI exposes click, line, box, and text modes. Text such
as `optimize the table segmentation` or the corresponding Chinese instruction
is normalized to a CLIP class phrase plus a refinement intent and grounded by
the selected object's 3D interaction anchor.
