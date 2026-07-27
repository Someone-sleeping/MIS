#!/usr/bin/env python3
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trainer.trainer import ObjectSegmentation
from datasets.lidar_semantickitti import SemanticKittiDataset
from datasets.utils import voxelize


def audit_real_frame(frame_index=1622):
    dataset = SemanticKittiDataset(
        data_dir=str(ROOT / "datasets" / "jsons"),
        mode="validation",
        sweep=1,
        center_coordinates=True,
        supervision="supervised",
        frame_stride=1,
    )
    sample = dataset[frame_index]
    _, _, quantized, _, _ = voxelize(
        sample["coordinates"],
        sample["features"],
        sample["labels"],
        voxel_size=0.1,
    )
    full = torch.as_tensor(sample["labels"], dtype=quantized.dtype)
    quantized_ids_before = {int(value) for value in quantized.unique()}
    full_ids_before = {int(value) for value in full.unique()}
    lost_ids = sorted(full_ids_before - quantized_ids_before - {0})
    lost_points = int(sum((full == obj_id).sum().item() for obj_id in lost_ids))
    if not lost_ids:
        raise RuntimeError(
            f"Expected validation frame {frame_index} to contain a quantization-lost object."
        )

    click_idx, obj2label, quantized, full = (
        ObjectSegmentation.verify_labels_post_quantization(
            None,
            [quantized],
            [sample["click_idx"]],
            [sample["obj2label"][0]],
            batch_size=1,
            labels_full=[full],
        )
    )
    quantized_ids_after = sorted(int(value) for value in quantized[0].unique())
    full_ids_after = sorted(int(value) for value in full[0].unique())
    if quantized_ids_after != full_ids_after:
        raise RuntimeError(
            "Real-frame quantized/full object IDs diverged after remapping: "
            f"{quantized_ids_after} != {full_ids_after}"
        )
    expected_ids = list(range(len(quantized_ids_after)))
    if quantized_ids_after != expected_ids:
        raise RuntimeError(
            f"Real-frame object IDs are not compact: {quantized_ids_after} != {expected_ids}"
        )
    retained_object_count = sum(key != "0" for key in click_idx[0])
    if retained_object_count != len(quantized_ids_after) - 1:
        raise RuntimeError(
            "Real-frame prompt-round denominator does not match retained objects: "
            f"{retained_object_count} != {len(quantized_ids_after) - 1}"
        )
    return {
        "dataset_index": frame_index,
        "scan": sample["sequence"][0],
        "points": int(len(sample["labels"])),
        "quantized_points": int(len(quantized[0])),
        "lost_object_ids_before_remap": lost_ids,
        "lost_object_points_before_remap": lost_points,
        "quantized_ids_after_remap": quantized_ids_after,
        "full_ids_after_remap": full_ids_after,
        "click_ids_after_remap": sorted(int(key) for key in click_idx[0]),
        "prompt_round_object_count_after_remap": retained_object_count,
        "semantic_objects_after_remap": len(obj2label[0]),
    }


def main():
    quantized = [torch.tensor([0, 2, 3, 3], dtype=torch.long)]
    full = [torch.tensor([0, 1, 1, 2, 3, 3], dtype=torch.long)]
    click_idx = [
        {
            "0": [0],
            "1": [1],
            "2": [2],
            "3": [3],
        }
    ]
    obj2label = [{"1": 10, "2": 20, "3": 30}]

    click_idx, obj2label, quantized, full = (
        ObjectSegmentation.verify_labels_post_quantization(
            None,
            quantized,
            click_idx,
            obj2label,
            batch_size=1,
            labels_full=full,
        )
    )

    expected_quantized = [0, 1, 2, 2]
    expected_full = [0, 0, 0, 1, 2, 2]
    if quantized[0].tolist() != expected_quantized:
        raise RuntimeError(
            f"Unexpected quantized remap: {quantized[0].tolist()} != {expected_quantized}"
        )
    if full[0].tolist() != expected_full:
        raise RuntimeError(f"Unexpected full remap: {full[0].tolist()} != {expected_full}")
    if sorted(click_idx[0]) != ["0", "1", "2"]:
        raise RuntimeError(f"Unexpected click mapping: {click_idx[0]}")
    if obj2label[0] != {"1": 20, "2": 30}:
        raise RuntimeError(f"Unexpected semantic mapping: {obj2label[0]}")

    result = {
        "status": "passed",
        "quantized_ids": sorted(int(value) for value in quantized[0].unique()),
        "full_ids": sorted(int(value) for value in full[0].unique()),
        "removed_object_points_before_remap": 2,
        "removed_object_points_after_remap": int((full[0] == 3).sum()),
        "compacted_click_ids": sorted(int(key) for key in click_idx[0]),
        "compacted_obj2label": obj2label[0],
        "real_frame": audit_real_frame(),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
