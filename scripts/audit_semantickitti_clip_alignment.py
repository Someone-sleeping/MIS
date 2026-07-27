#!/usr/bin/env python3
"""Audit label isolation and CLIP-space consistency for v3 alignment."""

import argparse
import sys
import tempfile
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from transformers import CLIPModel, CLIPTokenizerFast

from datasets.lidar_semantickitti import SemanticKittiDataset
from datasets.utils import VoxelizeCollate
from models.text_encoder import TextEncoder
from trainer.trainer import ObjectSegmentation


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--full-clip",
        default="pretrained/hf/openai_clip-vit-base-patch32",
    )
    parser.add_argument(
        "--text-clip",
        default="pretrained/hf/openai_clip-vit-base-patch32-text",
    )
    parser.add_argument(
        "--projection",
        default="pretrained/hf/openai_clip-vit-base-patch32/text_projection.pt",
    )
    return parser.parse_args()


def audit_clip_projection(args):
    encoder = TextEncoder(
        output_dim=128,
        backend="hf_clip",
        model_name_or_path=args.text_clip,
        freeze=True,
        aligned_projection_path=args.projection,
    )
    reference = CLIPModel.from_pretrained(
        args.full_clip,
        local_files_only=True,
    )
    tokenizer = CLIPTokenizerFast.from_pretrained(
        args.full_clip,
        local_files_only=True,
    )
    prompts = ["a photo of a car", "a photo of a road"]
    actual = encoder.normalized_clip(prompts)
    encoded = tokenizer(prompts, padding=True, return_tensors="pt")
    expected = torch.nn.functional.normalize(
        reference.get_text_features(**encoded),
        dim=-1,
    )
    max_error = float((actual - expected).abs().max())
    if max_error > 1e-6:
        raise AssertionError(f"CLIP projection mismatch: {max_error}")
    return max_error


def audit_cache_and_label_isolation():
    geometry_config = {
        "num_rows": 64,
        "num_cols": 2048,
        "fov_up": 3.0,
        "fov_down": -25.0,
        "base_threshold": 0.35,
        "range_threshold": 0.025,
        "min_points": 30,
        "max_objects": 32,
    }
    with tempfile.TemporaryDirectory() as temporary_dir:
        cache_root = Path(temporary_dir)
        dataset = SemanticKittiDataset(
            mode="train",
            supervision="geometry_pseudo",
            geometry_pseudo=geometry_config,
            frame_stride=100000,
            clip_object_feature_dir=None,
        )
        scan = dataset.data[0][0]
        point_path = Path(scan["filepath"])
        points = np.fromfile(point_path, dtype=np.float32).reshape(-1, 4)
        labels, _, _, _ = dataset.generate_geometry_object_labels(
            points[:, :3],
            {},
            {},
            {},
        )
        object_ids = np.unique(labels)
        object_ids = object_ids[object_ids != 0].astype(np.int16)
        features = np.zeros((len(object_ids), 512), dtype=np.float16)
        features[:, 0] = 1.0
        output_path = cache_root / point_path.parent.parent.name / f"{point_path.stem}.npz"
        output_path.parent.mkdir(parents=True)
        np.savez_compressed(
            output_path,
            object_ids=object_ids,
            clip_features=features,
            visible_counts=np.full(len(object_ids), 16, dtype=np.int32),
        )

        dataset.clip_object_feature_dir = cache_root
        original_fromfile = np.fromfile

        def guarded_fromfile(path, *args, **kwargs):
            if "/labels/" in str(path):
                raise AssertionError(f"Semantic label access detected: {path}")
            return original_fromfile(path, *args, **kwargs)

        with mock.patch("numpy.fromfile", side_effect=guarded_fromfile):
            sample = dataset[0]
        _, target = VoxelizeCollate(
            mode="train",
            voxel_size=0.15,
            sweep_size=1,
        )([sample])
        remapped = ObjectSegmentation.remap_clip_object_features(
            None,
            target["labels"],
            [sample["click_idx"]],
            target["clip_object_features"],
        )
        if not remapped or not remapped[0]:
            raise AssertionError("CLIP object cache was lost during collation/remapping.")
        return len(remapped[0])


def main():
    args = parse_args()
    max_error = audit_clip_projection(args)
    retained_objects = audit_cache_and_label_isolation()
    print(
        "PASS "
        f"clip_max_abs_error={max_error:.3g} "
        f"retained_cached_objects={retained_objects} "
        "semantic_label_reads=0"
    )


if __name__ == "__main__":
    main()
