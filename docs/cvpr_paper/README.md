# CVPR Paper Draft

This directory contains a CVPR-style LaTeX draft for UMI3D: an unsupervised
multi-interaction 3D interactive segmentation framework.

Files:

- `main.tex`: paper source
- `references.bib`: bibliography
- `figures/*.pdf`: generated framework, alignment, prompt, training-curve, and real S3DIS 3D qualitative figures
- `scripts/make_framework_figures.py`: regenerates the framework and pseudo-object alignment figures
- `scripts/make_qualitative_3d_prompts.py`: regenerates the real S3DIS 3D qualitative figure from local point-cloud and pseudo-object files
- `main.pdf`: compiled draft

The source uses the official `cvpr.sty` if it is placed in this directory. If
`cvpr.sty` is absent, `main.tex` falls back to a simple 10pt two-column layout so
the draft can still compile.

Compile:

```bash
cd $PROJECT_ROOT/docs/cvpr_paper
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

Important: the reported mIoU is pseudo-object mIoU, not S3DIS semantic
ground-truth mIoU.

The multi-prompt interface covers click, line, box, and text tokens. The
completed unsupervised run trains clicks directly, derives lines and boxes from
pseudo objects, and uses the conservative text token `object`; full
open-vocabulary language grounding is listed as future work rather than claimed
as a completed result.
