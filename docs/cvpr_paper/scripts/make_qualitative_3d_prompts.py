from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import MinkowskiEngine as ME
import numpy as np


ROOT = Path("/home/magic/magic/cm/codex")
REPO_ROOT = ROOT / "Interactive4D"
sys.path.insert(0, str(REPO_ROOT))

from interactive_tool.utils import read_ply as repo_read_ply

PLY_PATH = ROOT / "GrowSP/data/S3DIS/input/Area_1_conferenceRoom_2.ply"
PSEUDO_PATH = ROOT / "GrowSP/ckpt/S3DIS/pseudo_t1260/Area_1_conferenceRoom_2.npy"
OUT_PATH = REPO_ROOT / "docs/cvpr_paper/figures/qualitative_3d_prompts.pdf"


def read_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = repo_read_ply(str(path))
    coords = np.vstack((data["x"], data["y"], data["z"])).T.astype(np.float32)
    rgb = np.vstack((data["red"], data["green"], data["blue"])).T.astype(np.float32) / 255.0
    return coords, rgb


def center_clip(coords: np.ndarray, rgb: np.ndarray, clip_bound: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    centered = coords - coords.mean(axis=0, keepdims=True)
    bound_min = centered.min(axis=0)
    bound_max = centered.max(axis=0)
    bound_size = bound_max - bound_min
    if bound_size.max() < clip_bound:
        return centered, rgb
    center = bound_min + bound_size * 0.5
    keep = (
        (centered[:, 0] >= (-clip_bound + center[0]))
        & (centered[:, 0] < (clip_bound + center[0]))
        & (centered[:, 1] >= (-clip_bound + center[1]))
        & (centered[:, 1] < (clip_bound + center[1]))
        & (centered[:, 2] >= (-clip_bound + center[2]))
        & (centered[:, 2] < (clip_bound + center[2]))
    )
    return centered[keep], rgb[keep]


def quantize(coords: np.ndarray, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centered, rgb = center_clip(coords, rgb)
    quantized = np.floor(centered / 0.05)
    _, _, keep, _ = ME.utils.sparse_quantize(
        coordinates=np.ascontiguousarray(quantized),
        features=rgb,
        return_index=True,
        return_inverse=True,
    )
    keep = np.asarray(keep)
    return centered[keep], rgb[keep]


def compact_pseudo(labels: np.ndarray, min_points: int = 80) -> tuple[np.ndarray, list[int]]:
    compact = np.zeros_like(labels, dtype=np.int32)
    kept: list[int] = []
    next_id = 1
    for raw_id in sorted(int(v) for v in np.unique(labels) if int(v) >= 0):
        mask = labels == raw_id
        if int(mask.sum()) < min_points:
            continue
        compact[mask] = next_id
        kept.append(raw_id)
        next_id += 1
    return compact, kept


def topdown(ax, xyz, colors, size=0.15, alpha=0.85):
    ax.scatter(xyz[:, 0], xyz[:, 1], c=colors, s=size, alpha=alpha, linewidths=0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("white")


def main() -> None:
    xyz, rgb = read_ply(PLY_PATH)
    xyz, rgb = quantize(xyz, rgb)
    pseudo = np.load(PSEUDO_PATH)
    if len(pseudo) != len(xyz):
        raise RuntimeError(f"Pseudo-label length {len(pseudo)} does not match quantized points {len(xyz)}")

    compact, kept = compact_pseudo(pseudo)
    object_ids, counts = np.unique(compact[compact > 0], return_counts=True)
    selected = int(object_ids[np.argsort(counts)[-4]]) if len(object_ids) >= 4 else int(object_ids[-1])
    selected_mask = compact == selected

    palette = plt.get_cmap("tab20")(np.linspace(0, 1, 20))[:, :3]
    cluster_colors = np.full((len(compact), 3), 0.86, dtype=np.float32)
    for obj_id in object_ids:
        cluster_colors[compact == obj_id] = palette[(int(obj_id) - 1) % len(palette)]

    prompt_colors = np.full((len(compact), 3), 0.90, dtype=np.float32)
    prompt_colors[selected_mask] = np.array([0.10, 0.55, 0.88], dtype=np.float32)

    obj_xyz = xyz[selected_mask]
    mins = obj_xyz.min(axis=0)
    maxs = obj_xyz.max(axis=0)
    y_mid = (mins[1] + maxs[1]) / 2.0
    click_a = np.array([mins[0] + 0.25 * (maxs[0] - mins[0]), y_mid])
    click_b = np.array([mins[0] + 0.75 * (maxs[0] - mins[0]), y_mid])

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.0), constrained_layout=False)
    fig.subplots_adjust(left=0.035, right=0.985, top=0.80, bottom=0.18, wspace=0.20)
    fig.suptitle(
        "Real 3D scene used by unsupervised pseudo-object interaction training",
        fontsize=13,
        fontweight="bold",
        y=0.97,
    )

    topdown(axes[0], xyz, rgb, size=0.12, alpha=0.9)
    axes[0].set_title("(a) S3DIS RGB point cloud", fontsize=10, fontweight="bold")

    topdown(axes[1], xyz, cluster_colors, size=0.12, alpha=0.88)
    axes[1].set_title(f"(b) Pseudo objects ({len(object_ids)} clusters)", fontsize=10, fontweight="bold")

    topdown(axes[2], xyz, prompt_colors, size=0.10, alpha=0.55)
    axes[2].scatter(obj_xyz[:, 0], obj_xyz[:, 1], c="#2ca6df", s=0.25, alpha=0.9, linewidths=0)
    axes[2].plot([mins[0], maxs[0], maxs[0], mins[0], mins[0]], [mins[1], mins[1], maxs[1], maxs[1], mins[1]], color="#00c48c", linewidth=1.7)
    axes[2].plot([click_a[0], click_b[0]], [click_a[1], click_b[1]], color="#ffb000", linewidth=2.0)
    axes[2].scatter([click_a[0], click_b[0]], [click_a[1], click_b[1]], s=34, c="#ff4b4b", edgecolors="white", linewidths=0.8, zorder=4)
    axes[2].text(
        0.96,
        0.08,
        "text token: object",
        transform=axes[2].transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color="#5a35d6",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#5a35d6", "linewidth": 0.8},
    )
    axes[2].set_title("(c) Multi-interaction prompt example", fontsize=10, fontweight="bold")

    fig.text(
        0.5,
        0.08,
        "Top-down rendering of a prepared S3DIS room. The selected pseudo object is shown with two clicks, a line prompt, a box prompt, and a text token.",
        ha="center",
        va="center",
        fontsize=9,
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, bbox_inches="tight")
    print(f"wrote {OUT_PATH}")
    print(f"points={len(xyz)} compact_objects={len(object_ids)} selected_object={selected} selected_points={int(selected_mask.sum())}")


if __name__ == "__main__":
    main()
