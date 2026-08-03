#!/usr/bin/env python3
import argparse
import builtins
import copy
import csv
import json
import mmap
from pathlib import Path
import sys

import numpy as np
import torch
import yaml
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.lidar_semantickitti import SemanticKittiDataset
from datasets.utils import voxelize
from trainer.trainer import ObjectSegmentation
from utils.click_simulation import get_simulated_clicks
from utils.seg import get_objects_iou


def parse_args():
    parser = argparse.ArgumentParser(
        description="Verify that SemanticKITTI geometry-pseudo training samples never read label files."
    )
    parser.add_argument("--data-dir", default="datasets/jsons")
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument(
        "--experiment-dir",
        default="saved/SemanticKITTI-unsupervised-multi-full-run",
    )
    parser.add_argument(
        "--training-log",
        default="outputs/semantickitti/unsupervised_train.log",
    )
    parser.add_argument(
        "--data-only",
        action="store_true",
        help="Audit training samples and prompt provenance without requiring completed run artifacts.",
    )
    return parser.parse_args()


def audit_training_validation_isolation(experiment_dir, training_log):
    experiment_dir = Path(experiment_dir)
    training_log = Path(training_log)
    hparams_paths = sorted(experiment_dir.glob("csv/version_*/hparams.yaml"))
    metrics_paths = sorted(experiment_dir.glob("csv/version_*/metrics.csv"))
    if not hparams_paths or not metrics_paths:
        raise FileNotFoundError(
            f"Missing unsupervised training CSV records below {experiment_dir}"
        )

    invalid_hparams = []
    for path in hparams_paths:
        values = yaml.safe_load(path.read_text(encoding="utf-8"))
        expected = {
            "general_supervision": "geometry_pseudo",
            "trainer_max_epochs": 30,
            "trainer_check_val_every_n_epoch": 50,
            "trainer_num_sanity_val_steps": 0,
        }
        mismatches = {
            key: {"expected": expected_value, "actual": values.get(key)}
            for key, expected_value in expected.items()
            if values.get(key) != expected_value
        }
        if mismatches:
            invalid_hparams.append({"path": str(path), "mismatches": mismatches})
    if invalid_hparams:
        raise RuntimeError(
            f"Unsupervised training could schedule validation: {invalid_hparams}"
        )

    validation_metric_records = 0
    validation_metric_fields = set()
    for path in metrics_paths:
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            fields = [
                field
                for field in (reader.fieldnames or [])
                if field.startswith("validation/")
            ]
            validation_metric_fields.update(fields)
            for row in reader:
                validation_metric_records += sum(
                    row.get(field) not in (None, "") for field in fields
                )
    if validation_metric_records:
        raise RuntimeError(
            "Unsupervised training CSV contains validation metrics: "
            f"fields={sorted(validation_metric_fields)}, records={validation_metric_records}"
        )

    if not training_log.is_file() or training_log.stat().st_size == 0:
        raise FileNotFoundError(f"Unsupervised training log is missing: {training_log}")
    log_markers = (
        b"Validation:",
        b"validation/Interactive_metrics/",
        b"validation/full_mIoU",
        b"validation/quantized_mIoU",
    )
    marker_counts = {}
    with training_log.open("rb") as handle:
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as content:
            for marker in log_markers:
                count = 0
                offset = 0
                while True:
                    match = content.find(marker, offset)
                    if match < 0:
                        break
                    count += 1
                    offset = match + len(marker)
                marker_counts[marker.decode("ascii")] = count
    validation_log_markers = sum(marker_counts.values())
    if validation_log_markers:
        raise RuntimeError(
            f"Unsupervised training log contains validation markers: {marker_counts}"
        )
    return {
        "training_hparams_files": len(hparams_paths),
        "training_metrics_files": len(metrics_paths),
        "training_validation_metric_fields": sorted(validation_metric_fields),
        "training_validation_metric_records": validation_metric_records,
        "training_validation_log_markers": validation_log_markers,
    }


def representative_indices(length, count):
    if length <= 0:
        raise RuntimeError("SemanticKITTI training index is empty.")
    count = min(max(1, count), length)
    if count == 1:
        return [0]
    return sorted({round(index * (length - 1) / (count - 1)) for index in range(count)})


def main():
    args = parse_args()
    validation_isolation = (
        {
            "training_artifact_audit": "not_requested",
            "training_validation_metric_fields": [],
            "training_validation_metric_records": 0,
            "training_validation_log_markers": 0,
        }
        if args.data_only
        else audit_training_validation_isolation(
            args.experiment_dir, args.training_log
        )
    )
    dataset = SemanticKittiDataset(
        data_dir=args.data_dir,
        mode="train",
        sweep=1,
        supervision="geometry_pseudo",
        frame_stride=1,
    )
    retained_label_paths = [
        scan.get("label_filepath")
        for window in dataset.data
        for scan in window
        if "label_filepath" in scan
    ]
    if retained_label_paths:
        raise RuntimeError(
            "Geometry-pseudo dataset retained SemanticKITTI label paths: "
            f"{retained_label_paths[:3]}"
        )

    original_fromfile = np.fromfile
    original_open = builtins.open
    point_reads = []
    interaction_model = type("GeometryInteractionAuditModel", (), {})()
    interaction_model.config = OmegaConf.create(
        {
            "general": {"supervision": "geometry_pseudo"},
            "interactions": {"mode_dropout": 0.0},
        }
    )
    interaction_model.training = True
    interaction_model.dataset_type = "semantickitti"
    interaction_model.label_mapping = {}
    interaction_model.get_interaction_class_name = (
        lambda sample_obj2label, obj_id: ObjectSegmentation.get_interaction_class_name(
            interaction_model, sample_obj2label, obj_id
        )
    )
    interaction_model.stable_text_hash = ObjectSegmentation.stable_text_hash

    def is_label_path(path):
        try:
            return Path(path).suffix == ".label"
        except (TypeError, ValueError):
            return False

    def guarded_fromfile(path, *read_args, **read_kwargs):
        if is_label_path(path):
            raise RuntimeError(f"Geometry-pseudo training attempted to read label file: {path}")
        point_reads.append(str(path))
        return original_fromfile(path, *read_args, **read_kwargs)

    def guarded_open(path, *read_args, **read_kwargs):
        if is_label_path(path):
            raise RuntimeError(f"Geometry-pseudo training attempted to open label file: {path}")
        return original_open(path, *read_args, **read_kwargs)

    np.fromfile = guarded_fromfile
    builtins.open = guarded_open
    audited = []
    try:
        for index in representative_indices(len(dataset), args.samples):
            sample = dataset[index]
            semantic_ids = set(sample["obj2label"][0].values())
            if semantic_ids - {0}:
                raise RuntimeError(
                    f"Geometry-pseudo sample {index} exposed semantic ids: {sorted(semantic_ids)}"
                )

            _, quantized_features, pseudo_mask, _, _ = voxelize(
                sample["coordinates"],
                sample["features"],
                sample["labels"],
                voxel_size=0.1,
            )
            coordinates = quantized_features[:, :3]
            click_maps, obj2label_maps, masks, _ = (
                ObjectSegmentation.verify_labels_post_quantization(
                    None,
                    [pseudo_mask],
                    [copy.deepcopy(sample["click_idx"])],
                    [copy.deepcopy(sample["obj2label"][0])],
                    batch_size=1,
                )
            )
            pseudo_mask = masks[0].long()
            click_map = click_maps[0]
            obj2label_map = obj2label_maps[0]
            empty_prediction = torch.zeros_like(pseudo_mask)
            objects_info = get_objects_iou([empty_prediction], [pseudo_mask])[0]
            simulated_clicks, _, _, _, _ = get_simulated_clicks(
                empty_prediction,
                pseudo_mask,
                coordinates,
                current_num_clicks=0,
                current_click_idx=click_map,
                training=True,
                objects_info=objects_info,
                error_cluster_dict={},
                max_clicks_per_obj=20,
                rank_strategy="SI",
                initial_strategy="centroid",
                refinement_strategy="random",
            )
            if not simulated_clicks:
                raise RuntimeError(f"Geometry-pseudo sample {index} produced no initial simulated clicks.")

            click_count = 0
            for obj_id, click_ids in simulated_clicks.items():
                for click_id in click_ids:
                    if int(pseudo_mask[click_id]) != int(obj_id):
                        raise RuntimeError(
                            f"Simulated click {click_id} for object {obj_id} does not come from its geometry mask."
                        )
                    click_count += 1
            click_times = {
                obj_id: list(range(len(click_ids)))
                for obj_id, click_ids in simulated_clicks.items()
            }
            interactions = ObjectSegmentation.build_sample_interactions(
                interaction_model,
                sample_raw_coords=coordinates,
                sample_labels=pseudo_mask,
                sample_click_idx=simulated_clicks,
                sample_click_time_idx=click_times,
                sample_obj2label=obj2label_map,
                modes={"click", "line", "box", "text"},
                max_box_points=64,
            )
            interaction_counts = {mode: 0 for mode in ("click", "line", "box", "text")}
            for obj_id, tokens in interactions.items():
                expected_per_mode = len(simulated_clicks[obj_id])
                for mode in interaction_counts:
                    mode_tokens = [token for token in tokens if token["type"] == mode]
                    if len(mode_tokens) != expected_per_mode:
                        raise RuntimeError(
                            f"Geometry-pseudo {mode} token count mismatch for sample {index}, "
                            f"object {obj_id}: {len(mode_tokens)} != {expected_per_mode}"
                        )
                    interaction_counts[mode] += len(mode_tokens)
                for token in tokens:
                    if token["type"] == "line" and any(
                        int(pseudo_mask[point_id]) != int(obj_id)
                        for point_id in token["indices"]
                    ):
                        raise RuntimeError(
                            f"Geometry-pseudo line endpoint left object {obj_id} in sample {index}."
                        )
                    if token["type"] == "text" and token["text"] != "object":
                        raise RuntimeError(
                            f"Geometry-pseudo text exposed semantics in sample {index}: {token}"
                        )
                    if token["type"] == "box":
                        geometry = torch.tensor(token["anchor"] + token["extent"])
                        if not torch.isfinite(geometry).all():
                            raise RuntimeError(
                                f"Geometry-pseudo box is non-finite in sample {index}: {token}"
                            )
            if any(count != click_count for count in interaction_counts.values()):
                raise RuntimeError(
                    f"Geometry-pseudo interaction totals mismatch in sample {index}: "
                    f"clicks={click_count}, interactions={interaction_counts}"
                )
            audited.append(
                {
                    "index": index,
                    "points": int(len(sample["coordinates"])),
                    "quantized_points": int(len(pseudo_mask)),
                    "pseudo_objects": len(obj2label_map),
                    "semantic_ids": sorted(semantic_ids),
                    "initial_simulated_clicks": click_count,
                    "click_source": "geometry_pseudo_error_centroid",
                    "initial_interaction_tokens_per_mode": interaction_counts,
                    "text_prompt": "object",
                }
            )
    finally:
        np.fromfile = original_fromfile
        builtins.open = original_open

    if len(point_reads) != len(audited):
        raise RuntimeError(
            f"Expected one point-cloud read per sample, got {len(point_reads)} reads for {len(audited)} samples."
        )
    print(
        json.dumps(
            {
                "status": "passed",
                "training_frames": len(dataset),
                "retained_label_paths": 0,
                "label_reads": 0,
                **validation_isolation,
                "audited_samples": audited,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
