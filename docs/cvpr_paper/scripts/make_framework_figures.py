from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT_DIR = Path("/home/magic/magic/cm/codex/Interactive4D/docs/cvpr_paper/figures")


def box(ax, xy, wh, text, fc, ec="#243040", fs=9, weight="bold"):
    patch = FancyBboxPatch(
        xy,
        wh[0],
        wh[1],
        boxstyle="round,pad=0.02,rounding_size=0.025",
        linewidth=1.2,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(
        xy[0] + wh[0] / 2,
        xy[1] + wh[1] / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight=weight,
        color="#17202a",
        linespacing=1.15,
    )
    return patch


def arrow(ax, start, end, color="#596a7d", lw=1.7, rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=lw,
            color=color,
            connectionstyle=f"arc3,rad={rad}",
        )
    )


def make_framework() -> None:
    fig, ax = plt.subplots(figsize=(13.2, 4.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.94,
        "Unsupervised Multi-Interaction 3D Segmentation Framework",
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
    )

    xs = [0.035, 0.18, 0.325, 0.47, 0.615, 0.76, 0.895]
    y = 0.49
    w = 0.105
    h = 0.22
    labels = [
        "Raw 3D\nscene",
        "Unsupervised\n3D grouping",
        "Pseudo-object\nbank",
        "Prompt\nsimulation",
        "Unified\nprompt encoder",
        "3D mask\ndecoder",
        "Interactive\nobject masks",
    ]
    colors = ["#eef3f8", "#d9f2e4", "#eaf5ff", "#fff1c8", "#eee7ff", "#fde2e2", "#e4f6c6"]
    for x, label, color in zip(xs, labels, colors):
        box(ax, (x, y), (w, h), label, color)
    for i in range(len(xs) - 1):
        arrow(ax, (xs[i] + w, y + h / 2), (xs[i + 1], y + h / 2))

    box(ax, (0.34, 0.17), (0.43, 0.12), "click   line   box   text", "#f8fafc", fs=10)
    ax.text(0.555, 0.125, "all interactions become one token space before decoding", ha="center", fontsize=8.5, color="#54677a")
    arrow(ax, (0.525, 0.29), (0.525, 0.49), color="#8a6ad9", lw=1.5)

    ax.text(
        0.5,
        0.035,
        "Dense semantic annotations are excluded from optimization; supervision comes from pseudo-object consistency.",
        ha="center",
        fontsize=9.5,
        color="#3d5368",
    )

    fig.savefig(OUT_DIR / "framework_overview.pdf", bbox_inches="tight")
    plt.close(fig)


def make_alignment() -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.93, "Pseudo-object alignment contract", ha="center", va="center", fontsize=12, fontweight="bold")

    box(ax, (0.05, 0.60), (0.23, 0.16), "prepared\n3D room", "#eef3f8", fs=8.5)
    box(ax, (0.05, 0.25), (0.23, 0.16), "pseudo\nobject ids", "#d9f2e4", fs=8.5)
    box(ax, (0.38, 0.42), (0.23, 0.18), "same crop,\ncentering, 0.05 m grid", "#fff1c8", fs=8.3)
    box(ax, (0.70, 0.42), (0.22, 0.18), "length check\nthen compact ids", "#eee7ff", fs=8.3)

    arrow(ax, (0.28, 0.68), (0.38, 0.52))
    arrow(ax, (0.28, 0.33), (0.38, 0.48))
    arrow(ax, (0.61, 0.51), (0.70, 0.51))
    ax.text(0.5, 0.12, "Mismatched point-label pairs are rejected instead of silently entering the loss.", ha="center", fontsize=7.8, color="#54677a")

    fig.savefig(OUT_DIR / "pseudo_object_alignment.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_framework()
    make_alignment()
    print(f"wrote figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
