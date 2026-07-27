#!/usr/bin/env python3
import csv
from datetime import datetime
import hashlib
import importlib.metadata as importlib_metadata
import json
import math
import os
import platform
from pathlib import Path
import re
import subprocess

import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
SAVED = ROOT / "saved"
OUTPUT_DIR = ROOT / "results" / "semantickitti_multi_interaction"
MODES = ("click", "line", "box", "text", "unified")
PUBLISHED_REFERENCE = {
    "source": "https://ilya-fradlin.github.io/Interactive4D/static/interactive4d.pdf",
    "table": "Table I, SemanticKITTI to SemanticKITTI, 3D multi-object Interactive4D",
    "iou_percent": {"1": 77.4, "2": 84.9, "3": 87.0, "4": 88.3, "5": 89.1, "10": 91.2},
    "noc": {"80": 2.53, "85": 2.97, "90": 3.62},
}
IOU_KEYS = [f"validation/Interactive_metrics/IoU_{index}" for index in range(1, 11)]
NOC_KEYS = {
    50: "validation/Interactive_metrics/NoC_50_scene",
    65: "validation/Interactive_metrics/NoC_65_scene",
    80: "validation/Interactive_metrics/NoC_80_scene",
    85: "validation/Interactive_metrics/NoC_85_scene",
    90: "validation/Interactive_metrics/NoC_90_Scene",
}


def sha256_file(path, chunk_size=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def validate_required_assets():
    required_files = {
        "official_checkpoint": ROOT / "pretrained" / "interactive4d" / "interactive4d_sweep1.ckpt",
        "clip_config": ROOT / "pretrained" / "hf" / "openai_clip-vit-base-patch32-text" / "config.json",
        "clip_weights": ROOT / "pretrained" / "hf" / "openai_clip-vit-base-patch32-text" / "pytorch_model.bin",
        "clip_tokenizer": ROOT / "pretrained" / "hf" / "openai_clip-vit-base-patch32-text" / "tokenizer.json",
        "clip_vocab": ROOT / "pretrained" / "hf" / "openai_clip-vit-base-patch32-text" / "vocab.json",
        "clip_merges": ROOT / "pretrained" / "hf" / "openai_clip-vit-base-patch32-text" / "merges.txt",
        "growsp_checkpoint": Path(
            "/home/magic/magic/cm/codex/GrowSP/ckpt/S3DIS/ckpts/model_1270_checkpoint.pth"
        ),
        "training_index": ROOT / "datasets" / "jsons" / "semantickitti_train_list.json",
        "validation_index": ROOT
        / "datasets"
        / "jsons"
        / "semantickitti_validation_list.json",
        "semantic_kitti_mapping": ROOT / "conf" / "semantic-kitti.yaml",
        "supervised_experiment_config": ROOT
        / "conf"
        / "experiments"
        / "semantickitti_supervised_multi.yaml",
        "unsupervised_experiment_config": ROOT
        / "conf"
        / "experiments"
        / "semantickitti_unsupervised_multi.yaml",
        "common_baseline_config": ROOT
        / "conf"
        / "experiments"
        / "semantickitti_baseline.yaml",
        "serial_baseline_config": ROOT
        / "conf"
        / "experiments"
        / "semantickitti_baseline_serial.yaml",
    }
    metadata = {}
    for name, path in required_files.items():
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Required SemanticKITTI experiment asset is missing: {path}")
        metadata[name] = {
            "path": str(path.resolve()),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }

    data_root = (ROOT / "data" / "SemanticKITTI").resolve()
    required_data_dirs = (
        data_root / "sequences" / "00" / "velodyne",
        data_root / "sequences" / "00" / "labels",
        data_root / "sequences" / "08" / "velodyne",
        data_root / "sequences" / "08" / "labels",
    )
    missing_data_dirs = [str(path) for path in required_data_dirs if not path.is_dir()]
    if missing_data_dirs:
        raise FileNotFoundError(f"SemanticKITTI data directories are missing: {missing_data_dirs}")
    metadata["semantickitti_data_root"] = {"path": str(data_root)}
    return metadata


def validate_runtime_audits():
    audit_paths = {
        "unsupervised_data": ROOT / "outputs" / "semantickitti" / "audit_unsupervised_data.json",
        "interactions": ROOT / "outputs" / "semantickitti" / "audit_interactions.json",
        "text_encoder": ROOT / "outputs" / "semantickitti" / "audit_text_encoder.json",
        "evaluation_matrix": ROOT / "outputs" / "semantickitti" / "audit_evaluation_matrix.json",
        "full_label_remap": ROOT / "outputs" / "semantickitti" / "audit_full_label_remap.json",
    }
    audits = {}
    for name, path in audit_paths.items():
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Required runtime audit is missing: {path}")
        with path.open(encoding="utf-8") as handle:
            result = json.load(handle)
        if result.get("status") != "passed":
            raise RuntimeError(f"Runtime audit did not pass ({name}): {result}")
        audits[name] = {
            "path": str(path.relative_to(ROOT)),
            "result": result,
        }

    leakage = audits["unsupervised_data"]["result"]
    leakage_expected = {
        "training_frames": 19130,
        "retained_label_paths": 0,
        "label_reads": 0,
        "training_validation_metric_records": 0,
        "training_validation_log_markers": 0,
    }
    leakage_mismatches = {
        key: {"expected": value, "actual": leakage.get(key)}
        for key, value in leakage_expected.items()
        if leakage.get(key) != value
    }
    if leakage_mismatches or len(leakage.get("audited_samples", [])) < 9:
        raise RuntimeError(
            "Unsupervised data isolation audit is incomplete: "
            f"mismatches={leakage_mismatches}, samples={len(leakage.get('audited_samples', []))}"
        )
    invalid_geometry_interactions = []
    for sample in leakage["audited_samples"]:
        expected_count = sample.get("initial_simulated_clicks")
        expected_tokens = {
            mode: expected_count for mode in ("click", "line", "box", "text")
        }
        if (
            sample.get("semantic_ids") != [0]
            or sample.get("click_source") != "geometry_pseudo_error_centroid"
            or sample.get("text_prompt") != "object"
            or sample.get("initial_interaction_tokens_per_mode") != expected_tokens
            or int(sample.get("quantized_points", 0)) <= 0
        ):
            invalid_geometry_interactions.append(sample)
    if invalid_geometry_interactions:
        raise RuntimeError(
            "Unsupervised geometry interaction provenance audit failed: "
            f"{invalid_geometry_interactions[:2]}"
        )

    interactions = audits["interactions"]["result"]
    expected_mode_counts = {mode: 10 for mode in ("click", "line", "box", "text")}
    if interactions.get("full_evaluation_tokens_per_mode") != expected_mode_counts:
        raise RuntimeError(f"Ten-iteration interaction audit mismatch: {interactions}")
    if interactions.get("full_evaluation_unified_tokens_per_object") != 40:
        raise RuntimeError(f"Unified interaction token audit mismatch: {interactions}")
    if interactions.get("unsupervised_text") != "object":
        raise RuntimeError(f"Unsupervised text isolation audit mismatch: {interactions}")

    full_label_remap = audits["full_label_remap"]["result"]
    if full_label_remap.get("quantized_ids") != [0, 1, 2]:
        raise RuntimeError(f"Quantized object-ID remap audit mismatch: {full_label_remap}")
    if full_label_remap.get("full_ids") != [0, 1, 2]:
        raise RuntimeError(f"Full-resolution object-ID remap audit mismatch: {full_label_remap}")
    if full_label_remap.get("removed_object_points_after_remap") != 0:
        raise RuntimeError(f"Removed objects survived full-resolution remapping: {full_label_remap}")
    real_frame_remap = full_label_remap.get("real_frame", {})
    if real_frame_remap.get("dataset_index") != 1622:
        raise RuntimeError(f"Real-frame object-ID remap audit is missing frame 1622: {full_label_remap}")
    if real_frame_remap.get("lost_object_points_before_remap", 0) < 1:
        raise RuntimeError(f"Real-frame audit did not exercise a lost object: {full_label_remap}")
    if real_frame_remap.get("quantized_ids_after_remap") != real_frame_remap.get(
        "full_ids_after_remap"
    ):
        raise RuntimeError(f"Real-frame full/quantized IDs diverge: {full_label_remap}")
    if real_frame_remap.get("click_ids_after_remap") != real_frame_remap.get(
        "quantized_ids_after_remap"
    ):
        raise RuntimeError(f"Real-frame click/object IDs diverge: {full_label_remap}")
    expected_real_object_count = len(real_frame_remap.get("quantized_ids_after_remap", [])) - 1
    if real_frame_remap.get("prompt_round_object_count_after_remap") != expected_real_object_count:
        raise RuntimeError(f"Real-frame prompt-round denominator is stale: {full_label_remap}")
    if real_frame_remap.get("semantic_objects_after_remap") != expected_real_object_count:
        raise RuntimeError(f"Real-frame semantic object count is stale: {full_label_remap}")

    text_encoder = audits["text_encoder"]["result"]
    text_expected = {
        "backend": "hf_clip",
        "all_finite": True,
        "deterministic": True,
        "trainable_text_tower_parameters": 0,
    }
    text_mismatches = {
        key: {"expected": value, "actual": text_encoder.get(key)}
        for key, value in text_expected.items()
        if text_encoder.get(key) != value
    }
    if text_mismatches or int(text_encoder.get("frozen_text_tower_parameters", 0)) <= 0:
        raise RuntimeError(f"CLIP text encoder audit mismatch: {text_mismatches}")
    if int(text_encoder.get("trainable_projection_parameters", 0)) <= 0:
        raise RuntimeError("CLIP task projection is not trainable according to its audit.")

    evaluation_matrix = audits["evaluation_matrix"]["result"].get("experiments", [])
    expected_matrix = {
        (variant, mode)
        for variant in ("supervised", "unsupervised")
        for mode in MODES
    }
    actual_matrix = {
        (experiment.get("variant"), experiment.get("mode"))
        for experiment in evaluation_matrix
    }
    if actual_matrix != expected_matrix:
        raise RuntimeError(
            f"Evaluation audit matrix mismatch: expected={sorted(expected_matrix)}, actual={sorted(actual_matrix)}"
        )
    return audits


def validate_pipeline_health_snapshot():
    path = ROOT / "outputs" / "semantickitti" / "progress.json"
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Final pipeline health snapshot is missing: {path}")
    with path.open(encoding="utf-8") as handle:
        snapshot = json.load(handle)
    if not snapshot.get("healthy"):
        raise RuntimeError(
            f"Final pipeline health snapshot is unhealthy: {snapshot.get('unhealthy_reasons')}"
        )
    if snapshot.get("active_pipeline_sessions"):
        raise RuntimeError(
            "Final health snapshot still has active training/evaluation sessions: "
            f"{snapshot['active_pipeline_sessions']}"
        )
    for variant in ("supervised", "unsupervised"):
        training = snapshot.get("training", {}).get(variant, {})
        if not training.get("training_complete"):
            raise RuntimeError(f"Final health snapshot does not mark {variant} training complete.")
        fatal_counts = training.get("fatal_pattern_counts", {})
        if sum(int(value) for value in fatal_counts.values()) != 0:
            raise RuntimeError(
                f"Final health snapshot found fatal patterns in {variant}: {fatal_counts}"
            )
    evaluation = snapshot.get("evaluation", {})
    if evaluation.get("completed_count") != evaluation.get("expected_count") or evaluation.get(
        "expected_count"
    ) != 10:
        raise RuntimeError(f"Final health snapshot evaluation count mismatch: {evaluation}")
    return {
        "path": str(path.relative_to(ROOT)),
        "result": snapshot,
    }


def package_version(name):
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def git_output(*args):
    completed = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.rstrip("\r\n")


def collect_environment_metadata():
    dirty_files = [
        line
        for line in git_output("status", "--porcelain=v1").splitlines()
        if line
    ]
    gpu_devices = []
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        gpu_devices.append(
            {
                "index": index,
                "name": properties.name,
                "total_memory_bytes": int(properties.total_memory),
                "compute_capability": f"{properties.major}.{properties.minor}",
            }
        )
    return {
        "collected_at": datetime.now().astimezone().isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "conda_default_env": os.environ.get("CONDA_DEFAULT_ENV"),
        "packages": {
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "pytorch_lightning": package_version("pytorch-lightning"),
            "transformers": package_version("transformers"),
            "minkowski_engine": package_version("MinkowskiEngine"),
            "omegaconf": package_version("omegaconf"),
            "torchmetrics": package_version("torchmetrics"),
        },
        "gpu_devices": gpu_devices,
        "git": {
            "branch": git_output("branch", "--show-current"),
            "commit": git_output("rev-parse", "HEAD"),
            "dirty": bool(dirty_files),
            "dirty_files": dirty_files,
        },
    }


def latest_directory(pattern):
    candidates = [path for path in SAVED.glob(pattern) if path.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"No experiment directory matches saved/{pattern}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def latest_metrics_csv(experiment_dir):
    candidates = list(experiment_dir.glob("csv/version_*/metrics.csv"))
    if not candidates:
        raise FileNotFoundError(f"No metrics.csv found in {experiment_dir}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def read_values(path):
    values = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            for key, value in row.items():
                if value not in (None, ""):
                    values[key] = value
    return values


def validate_evaluation_coverage(path, expected_frames=4071):
    coverage_keys = (
        "scene_size/number_of_points_validation_step",
        "validation/full_mIoU_sweep_0_step",
        "validation/quantized_mIoU_step",
    )
    counts = {key: 0 for key in coverage_keys}
    observed_values = {key: [] for key in coverage_keys}
    invalid_values = {key: [] for key in coverage_keys}
    with path.open(newline="") as handle:
        for row_index, row in enumerate(csv.DictReader(handle), start=2):
            for key in coverage_keys:
                raw_value = row.get(key)
                if raw_value in (None, ""):
                    continue
                counts[key] += 1
                try:
                    value = float(raw_value)
                except (TypeError, ValueError):
                    if len(invalid_values[key]) < 3:
                        invalid_values[key].append(
                            {"row": row_index, "value": raw_value, "reason": "not-a-float"}
                        )
                    continue
                valid = math.isfinite(value)
                if key == "scene_size/number_of_points_validation_step":
                    valid = valid and value > 0
                    reason = "must-be-finite-and-positive"
                else:
                    valid = valid and 0.0 <= value <= 1.0
                    reason = "must-be-finite-in-[0,1]"
                if not valid:
                    if len(invalid_values[key]) < 3:
                        invalid_values[key].append(
                            {"row": row_index, "value": raw_value, "reason": reason}
                        )
                    continue
                observed_values[key].append(value)
    mismatches = {
        key: {"expected": expected_frames, "actual": count}
        for key, count in counts.items()
        if count != expected_frames
    }
    if mismatches:
        raise RuntimeError(f"Incomplete sequence 08 runtime coverage in {path}: {mismatches}")
    invalid_values = {
        key: examples for key, examples in invalid_values.items() if examples
    }
    if invalid_values:
        raise RuntimeError(f"Invalid per-frame evaluation values in {path}: {invalid_values}")
    return {
        "expected_frames": expected_frames,
        "processed_frames": expected_frames,
        "per_frame_metric_counts": counts,
        "per_frame_metric_ranges": {
            key: {"min": min(values), "max": max(values)}
            for key, values in observed_values.items()
        },
    }


def read_flat_hparams(experiment_dir):
    candidates = list(experiment_dir.glob("csv/version_*/hparams.yaml"))
    if not candidates:
        raise FileNotFoundError(f"No hparams.yaml found in {experiment_dir}")
    path = max(candidates, key=lambda item: item.stat().st_mtime)
    with path.open(encoding="utf-8") as handle:
        values = yaml.safe_load(handle)
    if not isinstance(values, dict):
        raise RuntimeError(f"Invalid hparams mapping in {path}")
    return values


def read_all_flat_hparams(experiment_dir):
    candidates = list(experiment_dir.glob("csv/version_*/hparams.yaml"))
    if not candidates:
        raise FileNotFoundError(f"No hparams.yaml found in {experiment_dir}")

    def version_key(path):
        match = re.fullmatch(r"version_(\d+)", path.parent.name)
        if match is None:
            raise RuntimeError(f"Unexpected CSV logger directory: {path.parent}")
        return int(match.group(1))

    records = []
    for path in sorted(candidates, key=version_key):
        with path.open(encoding="utf-8") as handle:
            values = yaml.safe_load(handle)
        if not isinstance(values, dict):
            raise RuntimeError(f"Invalid hparams mapping in {path}")
        records.append({"path": path, "values": values})
    return records


def training_metrics_paths(experiment_dir):
    experiment_dir = Path(experiment_dir).resolve()
    candidates = list(experiment_dir.glob("csv/version_*/metrics.csv"))
    if not candidates:
        raise FileNotFoundError(f"No training metrics.csv found in {experiment_dir}")

    def version_key(path):
        match = re.fullmatch(r"version_(\d+)", path.parent.name)
        if match is None:
            raise RuntimeError(f"Unexpected CSV logger directory: {path.parent}")
        return int(match.group(1))

    return sorted(candidates, key=version_key)


def read_training_records(experiment_dir):
    metrics_paths = training_metrics_paths(experiment_dir)
    records_by_epoch = {}
    for metrics_path in metrics_paths:
        latest_lr = None
        with metrics_path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                lr_values = [
                    value
                    for key, value in row.items()
                    if key.startswith("lr-") and value not in (None, "")
                ]
                if lr_values:
                    latest_lr = float(lr_values[-1])
                if row.get("mIoU_epoch") in (None, "") or row.get("loss_epoch") in (
                    None,
                    "",
                ):
                    continue
                record = {
                    "epoch": int(float(row["epoch"])),
                    "global_step": int(float(row["step"])),
                    "target_miou": float(row["mIoU_epoch"]),
                    "loss": float(row["loss_epoch"]),
                    "learning_rate": latest_lr,
                    "source_metrics_csv": str(metrics_path.relative_to(ROOT)),
                }
                finite_values = [record["target_miou"], record["loss"]]
                if record["learning_rate"] is not None:
                    finite_values.append(record["learning_rate"])
                if not all(math.isfinite(value) for value in finite_values):
                    raise RuntimeError(
                        f"Non-finite training history value in {metrics_path}: {record}"
                    )
                records_by_epoch[record["epoch"]] = record
    return {
        "metrics_csv": str(metrics_paths[-1].relative_to(ROOT)),
        "metrics_csv_files": [str(path.relative_to(ROOT)) for path in metrics_paths],
        "epochs": [records_by_epoch[epoch] for epoch in sorted(records_by_epoch)],
    }


def read_training_history(experiment_dir):
    result = read_training_records(experiment_dir)
    history = result["epochs"]

    expected_epochs = list(range(30))
    actual_epochs = [record["epoch"] for record in history]
    if actual_epochs != expected_epochs:
        raise RuntimeError(
            f"Expected one merged training summary for epochs 0-29 in {experiment_dir}, "
            f"found {actual_epochs}; sources={result['metrics_csv_files']}"
        )
    step_mismatches = {
        record["epoch"]: {
            "expected": (record["epoch"] + 1) * 19130 - 1,
            "actual": record["global_step"],
        }
        for record in history
        if record["global_step"] != (record["epoch"] + 1) * 19130 - 1
    }
    if step_mismatches:
        raise RuntimeError(
            f"Merged training history has incomplete epoch steps in {experiment_dir}: "
            f"{step_mismatches}"
        )
    return result


def summarize_training_history(histories):
    summaries = []
    for variant, history in histories.items():
        epochs = history["epochs"]
        best = max(epochs, key=lambda record: record["target_miou"])
        final = epochs[-1]
        summaries.append(
            {
                "variant": variant,
                "best_epoch": best["epoch"],
                "best_target_miou": best["target_miou"],
                "final_epoch": final["epoch"],
                "final_target_miou": final["target_miou"],
                "final_loss": final["loss"],
                "final_learning_rate": final["learning_rate"],
            }
        )
    return summaries


def resolved_config_path(value):
    if value in (None, ""):
        return None
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def validate_evaluation_protocol(
    experiment_dir,
    parallel_prompt_rounds=True,
    expected_modes=("click",),
    interactions_enabled=False,
    expected_supervision="supervised",
    expected_checkpoint=None,
):
    hparams = read_flat_hparams(experiment_dir)
    expected = {
        "general_mode": "validate",
        "general_dataset": "semantickitti",
        "general_supervision": expected_supervision,
        "general_seed": 42,
        "general_rank_error_strategy": "SI",
        "general_initial_clicking_strategy": "centroid",
        "general_refinement_clicking_strategy": "random",
        "general_max_num_clicks": 10,
        "general_max_clicks_per_obj": 40,
        "general_iou_targets": [0.5, 0.65, 0.8, 0.85, 0.9],
        "trainer_limit_val_batches": None,
        "trainer_num_devices": 1,
        "trainer_num_nodes": 1,
        "data_datasets_sweep": 1,
        "data_datasets_center_coordinates": True,
        "data_datasets_window_overlap": 0,
        "data_datasets_validation_frame_stride": 1,
        "data_dataloader_test_batch_size": 1,
        "data_dataloader_voxel_size": 0.1,
        "interactions_enabled": interactions_enabled,
        "interactions_modes": list(expected_modes),
        "evaluation_parallel_prompt_rounds": parallel_prompt_rounds,
        "evaluation_remap_full_labels_after_quantization": True,
    }
    if interactions_enabled:
        expected.update(
            {
                "interactions_mode_dropout": 0.0,
                "text_encoder_backend": "hf_clip",
                "text_encoder_freeze": True,
            }
        )
    if expected_checkpoint is None:
        expected.update(
            {
                "general_ckpt_path": None,
                "general_init_from_ckpt": "pretrained/interactive4d/interactive4d_sweep1.ckpt",
            }
        )
    else:
        expected.update({"general_init_from_ckpt": None})
    mismatches = {
        key: {"expected": expected_value, "actual": hparams.get(key)}
        for key, expected_value in expected.items()
        if hparams.get(key) != expected_value
    }
    if mismatches:
        raise RuntimeError(f"Evaluation protocol mismatch in {experiment_dir}: {mismatches}")
    if expected_checkpoint is not None:
        actual_checkpoint = resolved_config_path(hparams.get("general_ckpt_path"))
        if actual_checkpoint != expected_checkpoint.resolve():
            raise RuntimeError(
                f"Evaluation checkpoint mismatch in {experiment_dir}: "
                f"expected {expected_checkpoint.resolve()}, actual {actual_checkpoint}"
            )


def validate_training_protocol(experiment_dir, expected_supervision):
    experiment_dir = Path(experiment_dir).resolve()
    hparams_records = read_all_flat_hparams(experiment_dir)
    hparams = hparams_records[-1]["values"]
    expected = {
        "general_mode": "train",
        "general_dataset": "semantickitti",
        "general_supervision": expected_supervision,
        "general_seed": 42,
        "general_training_max_num_clicks": 3,
        "trainer_max_epochs": 30,
        "trainer_check_val_every_n_epoch": 50,
        "trainer_limit_train_batches": None,
        "trainer_limit_val_batches": None,
        "trainer_num_sanity_val_steps": 0,
        "trainer_checkpoint_every_n_epochs": 1,
        "trainer_checkpoint_save_top_k": 1,
        "trainer_num_devices": 1,
        "trainer_num_nodes": 1,
        "data_datasets_sweep": 1,
        "data_datasets_center_coordinates": True,
        "data_datasets_window_overlap": 0,
        "data_datasets_train_frame_stride": 1,
        "data_datasets_validation_frame_stride": 1,
        "data_dataloader_batch_size": 1,
        "data_dataloader_voxel_size": 0.1,
        "interactions_enabled": True,
        "interactions_modes": list(MODES[:-1]),
        "interactions_mode_dropout": 0.35,
        "text_encoder_backend": "hf_clip",
        "text_encoder_model_name_or_path": "pretrained/hf/openai_clip-vit-base-patch32-text",
        "text_encoder_freeze": True,
    }
    if expected_supervision == "supervised":
        expected.update(
            {
                "model_growsp_backbone_ckpt": None,
                "loss_text_alignment_coef": 0.2,
            }
        )
    else:
        expected.update(
            {
                "loss_text_alignment_coef": 0.0,
            }
        )
    mismatches = {
        key: {"expected": expected_value, "actual": hparams.get(key)}
        for key, expected_value in expected.items()
        if hparams.get(key) != expected_value
    }
    if mismatches:
        raise RuntimeError(f"Training protocol mismatch in {experiment_dir}: {mismatches}")

    expected_initial_checkpoint = (
        "pretrained/interactive4d/interactive4d_sweep1.ckpt"
        if expected_supervision == "supervised"
        else None
    )
    initial_records = [
        record
        for record in hparams_records
        if record["values"].get("general_ckpt_path") in (None, "")
        and record["values"].get("general_init_from_ckpt") == expected_initial_checkpoint
    ]
    if not initial_records:
        raise RuntimeError(
            f"Training initialization provenance is missing in {experiment_dir}: "
            f"expected init_from_ckpt={expected_initial_checkpoint!r}"
        )

    latest_ckpt = resolved_config_path(hparams.get("general_ckpt_path"))
    latest_init = hparams.get("general_init_from_ckpt")
    if latest_ckpt is None:
        if latest_init != expected_initial_checkpoint:
            raise RuntimeError(
                f"Latest training run has invalid initialization in {experiment_dir}: "
                f"expected {expected_initial_checkpoint!r}, found {latest_init!r}"
            )
    else:
        expected_resume = (experiment_dir / "last.ckpt").resolve()
        if latest_ckpt != expected_resume or latest_init is not None:
            raise RuntimeError(
                f"Latest training resume provenance mismatch in {experiment_dir}: "
                f"expected ckpt={expected_resume}, init_from_ckpt=None; "
                f"found ckpt={latest_ckpt}, init_from_ckpt={latest_init!r}"
            )
    if expected_supervision == "geometry_pseudo":
        growsp_checkpoint = resolved_config_path(hparams.get("model_growsp_backbone_ckpt"))
        if growsp_checkpoint is None or not growsp_checkpoint.is_file():
            raise RuntimeError(f"GrowSP initialization checkpoint is missing: {growsp_checkpoint}")


def validate_training_checkpoints(experiment_dir):
    experiment_dir = Path(experiment_dir).resolve()
    metadata = {}
    required_state_prefixes = (
        "interactive4d.interaction_type_embedding.",
        "interactive4d.interaction_geometry_mlp.",
        "interactive4d.text_encoder.proj.",
        "interactive4d.text_encoder.text_model.",
    )
    for filename in ("last.ckpt", "epoch=29.ckpt"):
        path = experiment_dir / filename
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Completed 30-epoch checkpoint missing: {path}")
        checkpoint = torch.load(path, map_location="cpu")
        if checkpoint.get("epoch") != 29:
            raise RuntimeError(f"Expected epoch 29 in {path}, found {checkpoint.get('epoch')}")
        if int(checkpoint.get("global_step", 0)) != 30 * 19130:
            raise RuntimeError(
                f"Expected global_step 573900 in {path}, found {checkpoint.get('global_step')}"
            )
        if not checkpoint.get("optimizer_states"):
            raise RuntimeError(f"Optimizer state is missing from {path}")
        if not checkpoint.get("lr_schedulers"):
            raise RuntimeError(f"Learning-rate scheduler state is missing from {path}")
        state_dict = checkpoint.get("state_dict", {})
        missing_prefixes = [
            prefix for prefix in required_state_prefixes if not any(key.startswith(prefix) for key in state_dict)
        ]
        if missing_prefixes:
            raise RuntimeError(f"Unified interaction state is incomplete in {path}: {missing_prefixes}")
        metadata[filename] = {
            "path": str(path.relative_to(ROOT)),
            "epoch": int(checkpoint["epoch"]),
            "global_step": int(checkpoint["global_step"]),
            "optimizer_state_count": len(checkpoint["optimizer_states"]),
            "lr_scheduler_state_count": len(checkpoint["lr_schedulers"]),
            "state_tensor_count": len(state_dict),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        del checkpoint

    if metadata["last.ckpt"]["global_step"] != metadata["epoch=29.ckpt"]["global_step"]:
        raise RuntimeError(f"last.ckpt and epoch=29.ckpt do not represent the same training step: {metadata}")
    return metadata


def collect_variant(
    name,
    experiment_dir,
    checkpoint=None,
    parallel_prompt_rounds=True,
    expected_modes=("click",),
    interactions_enabled=False,
    expected_supervision="supervised",
):
    experiment_dir = experiment_dir.resolve()
    checkpoint = None if checkpoint is None else checkpoint.resolve()
    validate_evaluation_protocol(
        experiment_dir,
        parallel_prompt_rounds=parallel_prompt_rounds,
        expected_modes=expected_modes,
        interactions_enabled=interactions_enabled,
        expected_supervision=expected_supervision,
        expected_checkpoint=checkpoint,
    )
    metrics_path = latest_metrics_csv(experiment_dir)
    values = read_values(metrics_path)
    coverage = validate_evaluation_coverage(metrics_path)
    missing = [key for key in IOU_KEYS + list(NOC_KEYS.values()) if key not in values]
    if missing:
        raise RuntimeError(f"Incomplete metrics for {name}: {missing}")
    iou = {
        str(index): float(values[key])
        for index, key in enumerate(IOU_KEYS, start=1)
    }
    noc = {
        str(threshold): float(values[key])
        for threshold, key in NOC_KEYS.items()
    }
    invalid_summary = {}
    for metric_name, metric_values, lower, upper in (
        ("iou", iou, 0.0, 1.0),
        ("noc", noc, 0.0, 10.0),
    ):
        invalid = {
            key: value
            for key, value in metric_values.items()
            if not math.isfinite(value) or not lower <= value <= upper
        }
        if invalid:
            invalid_summary[metric_name] = invalid
    if invalid_summary:
        raise RuntimeError(f"Invalid summary metrics for {name}: {invalid_summary}")
    return {
        "variant": name,
        "experiment_dir": str(experiment_dir.relative_to(ROOT)),
        "checkpoint": None if checkpoint is None else str(checkpoint.relative_to(ROOT)),
        "prompt_protocol": "parallel-ranked-error-batch" if parallel_prompt_rounds else "released-object-serial",
        "interaction_modes": list(expected_modes),
        "tokens_per_anchor": len(expected_modes),
        "round_unit": (
            "ranked-error-batch-iteration"
            if parallel_prompt_rounds
            else "average-clicks-per-object"
        ),
        "text_scope": (
            (
                "grounded-class-text;zero-shot-from-generic-object-training"
                if expected_supervision == "geometry_pseudo"
                else "grounded-class-text;class-aligned-supervised-training"
            )
            if "text" in expected_modes
            else None
        ),
        "validation_coverage": coverage,
        "metrics_csv": str(metrics_path.relative_to(ROOT)),
        "iou": iou,
        "noc": noc,
    }


def build_comparisons(results):
    baseline = next(result for result in results if result["variant"] == "official-click-common-protocol")
    comparisons = []
    for result in results:
        if not result["variant"].startswith(("supervised-", "unsupervised-")):
            continue
        comparisons.append(
            {
                "variant": result["variant"],
                "baseline": baseline["variant"],
                "delta_iou": {
                    str(index): result["iou"][str(index)] - baseline["iou"][str(index)]
                    for index in range(1, 11)
                },
                "delta_noc": {
                    str(threshold): result["noc"][str(threshold)] - baseline["noc"][str(threshold)]
                    for threshold in (50, 65, 80, 85, 90)
                },
            }
        )
    return comparisons


def build_interaction_analysis(results):
    curves = []
    for result in results:
        values = [result["iou"][str(index)] for index in range(1, 11)]
        step_gains = [values[index] - values[index - 1] for index in range(1, len(values))]
        curves.append(
            {
                "variant": result["variant"],
                "prompt_protocol": result["prompt_protocol"],
                "tokens_per_anchor": result["tokens_per_anchor"],
                "mean_iou_1_10": sum(values) / len(values),
                "gain_iou_1_to_10": values[-1] - values[0],
                "early_gain_iou_1_to_3": values[2] - values[0],
                "late_gain_iou_5_to_10": values[-1] - values[4],
                "step_gains": {
                    f"{index}_to_{index + 1}": gain
                    for index, gain in enumerate(step_gains, start=1)
                },
                "monotonicity_violations": [
                    {
                        "from_round": index,
                        "to_round": index + 1,
                        "delta": gain,
                    }
                    for index, gain in enumerate(step_gains, start=1)
                    if gain < -1e-8
                ],
                "iou_at_10": values[-1],
                "noc_at_90": result["noc"]["90"],
            }
        )

    comparable = [
        curve
        for curve in curves
        if curve["prompt_protocol"] == "parallel-ranked-error-batch"
    ]
    single_token_comparable = [
        curve for curve in comparable if curve["tokens_per_anchor"] == 1
    ]

    def ranked(curves_to_rank, key, reverse=False):
        return [
            curve["variant"]
            for curve in sorted(
                curves_to_rank,
                key=lambda item: item[key],
                reverse=reverse,
            )
        ]

    rankings = {
        "common_round_mean_iou_1_10": ranked(
            comparable, "mean_iou_1_10", reverse=True
        ),
        "common_round_iou_at_10": ranked(comparable, "iou_at_10", reverse=True),
        "common_round_noc_at_90": ranked(comparable, "noc_at_90"),
        "single_token_mean_iou_1_10": ranked(
            single_token_comparable, "mean_iou_1_10", reverse=True
        ),
        "single_token_iou_at_10": ranked(
            single_token_comparable, "iou_at_10", reverse=True
        ),
        "single_token_noc_at_90": ranked(single_token_comparable, "noc_at_90"),
    }
    return {"curves": curves, "rankings": rankings}


def render_markdown(results, comparisons, training_summaries, interaction_analysis):
    columns = ["Variant"] + [f"IoU@{index} (%)" for index in range(1, 11)] + [
        "NoC@50",
        "NoC@65",
        "NoC@80",
        "NoC@85",
        "NoC@90",
    ]
    lines = [
        "# SemanticKITTI Multi-Interaction Results",
        "",
        "Sequence 08, all 4,071 frames, one sweep, and 0.1 m voxels.",
        "The released object-serial click baseline is reported separately; all other rows use ten parallel ranked-error batches for direct comparison.",
        "IoU values are percentages in this table; raw fractions are retained in `metrics.json`.",
        "",
        "Published Table I reference for the 3D multi-object model: IoU@1/2/3/4/5/10 =",
        "77.4/84.9/87.0/88.3/89.1/91.2%, and NoC@80/85/90 = 2.53/2.97/3.62.",
        "These are reference values only; every row below is collected from the local full reruns.",
        "",
        "## Protocol Notes",
        "",
        "- Under the common protocol, `IoU@k` means k batched correction iterations. Each iteration selects up to N highest-ranked error regions, where N is the scene object count; this need not give exactly one anchor to every object.",
        "- Click, line, and box rows emit the corresponding modality at each sampled correction anchor and accumulate prompt history.",
        "- Text is grounded class text: the class phrase is paired with the simulated user's object anchor; it is not ungrounded global category retrieval.",
        "- Supervised text uses class-alignment loss. Unsupervised training uses only the generic phrase `object` with zero text-alignment weight, so its text results measure zero-shot transfer from the frozen CLIP tower rather than SemanticKITTI-trained semantic alignment.",
        "- A unified round contains click, line, box, and grounded-text tokens together, so it uses a larger token budget than a single-mode round.",
        "- Ground-truth masks are used only by the evaluation user simulator and metric computation, never as model inputs or training targets in the unsupervised run.",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(columns) - 1)) + " |",
    ]
    for result in results:
        cells = [result["variant"]]
        cells.extend(f"{100.0 * result['iou'][str(index)]:.2f}" for index in range(1, 11))
        cells.extend(f"{result['noc'][str(threshold)]:.2f}" for threshold in (50, 65, 80, 85, 90))
        lines.append("| " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## Interaction Curve Analysis",
            "",
            "Round rankings use only the common parallel ranked-error-batch protocol. Mean IoU is the arithmetic mean over iterations 1-10. Unified rows use four tokens per anchor; separate single-token rankings exclude them.",
            "",
            "| Variant | Mean IoU@1-10 (%) | Gain @1 to @10 | Early Gain @1 to @3 | Late Gain @5 to @10 | Decreasing Steps |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for curve in interaction_analysis["curves"]:
        violations = curve["monotonicity_violations"]
        violation_text = ", ".join(
            f"{item['from_round']}->{item['to_round']} ({100.0 * item['delta']:+.2f})"
            for item in violations
        ) or "none"
        lines.append(
            "| "
            + " | ".join(
                [
                    curve["variant"],
                    f"{100.0 * curve['mean_iou_1_10']:.2f}",
                    f"{100.0 * curve['gain_iou_1_to_10']:+.2f}",
                    f"{100.0 * curve['early_gain_iou_1_to_3']:+.2f}",
                    f"{100.0 * curve['late_gain_iou_5_to_10']:+.2f}",
                    violation_text,
                ]
            )
            + " |"
        )

    rankings = interaction_analysis["rankings"]
    lines.extend(
        [
            "",
            f"- Best mean IoU@1-10 by common-protocol round: `{rankings['common_round_mean_iou_1_10'][0]}`.",
            f"- Best IoU@10 by common-protocol round: `{rankings['common_round_iou_at_10'][0]}`.",
            f"- Best NoC@90 by common-protocol round: `{rankings['common_round_noc_at_90'][0]}` (lower is better).",
            f"- Best single-token mean IoU@1-10: `{rankings['single_token_mean_iou_1_10'][0]}`.",
            f"- Best single-token IoU@10: `{rankings['single_token_iou_at_10'][0]}`.",
            f"- Best single-token NoC@90: `{rankings['single_token_noc_at_90'][0]}` (lower is better).",
        ]
    )

    lines.extend(
        [
            "",
            "## Training Convergence",
            "",
            "Training target mIoU measures supervised ground-truth objects for the supervised run and geometry-pseudo objects for the unsupervised run; it is not a sequence 08 validation metric.",
            "",
            "| Variant | Best Epoch | Best Target mIoU | Final Epoch | Final Target mIoU | Final Loss |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for summary in training_summaries:
        lines.append(
            "| "
            + " | ".join(
                [
                    summary["variant"],
                    str(summary["best_epoch"]),
                    f"{100.0 * summary['best_target_miou']:.2f}",
                    str(summary["final_epoch"]),
                    f"{100.0 * summary['final_target_miou']:.2f}",
                    f"{summary['final_loss']:.4f}",
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Deltas vs Official Click",
            "",
            "Differences use the common parallel ranked-error-batch baseline. IoU values are percentage points; negative NoC is better.",
            "",
            "| Variant | Delta IoU@1 | Delta IoU@5 | Delta IoU@10 | Delta NoC@80 | Delta NoC@85 | Delta NoC@90 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for comparison in comparisons:
        lines.append(
            "| "
            + " | ".join(
                [
                    comparison["variant"],
                    f"{100.0 * comparison['delta_iou']['1']:+.2f}",
                    f"{100.0 * comparison['delta_iou']['5']:+.2f}",
                    f"{100.0 * comparison['delta_iou']['10']:+.2f}",
                    f"{comparison['delta_noc']['80']:+.2f}",
                    f"{comparison['delta_noc']['85']:+.2f}",
                    f"{comparison['delta_noc']['90']:+.2f}",
                ]
            )
            + " |"
        )

    lines.extend(["", "## Artifacts", ""])
    lines.append("- Audited model, tokenizer, and dataset assets: `results/semantickitti_multi_interaction/assets.json`.")
    lines.append("- Checkpoint paths, epoch/global-step integrity, sizes, and SHA-256 digests: `results/semantickitti_multi_interaction/checkpoint_metadata.json`.")
    lines.append("- Baseline-relative machine-readable deltas: `results/semantickitti_multi_interaction/comparisons.json`.")
    lines.append("- Spreadsheet table: `results/semantickitti_multi_interaction/metrics.csv`.")
    lines.append("- Paper-ready table: `results/semantickitti_multi_interaction/metrics.tex`.")
    lines.append("- Per-epoch convergence history: `results/semantickitti_multi_interaction/training_history.json` and `training_history.csv`.")
    lines.append("- Interaction-curve gains, monotonicity checks, common-round rankings, and single-token rankings: `results/semantickitti_multi_interaction/analysis.json`.")
    lines.append("- Python, CUDA, package, GPU, and Git provenance: `results/semantickitti_multi_interaction/environment.json`.")
    lines.append("- Machine-readable end-to-end completion proof: `results/semantickitti_multi_interaction/completion_audit.json`.")
    for result in results:
        checkpoint = result["checkpoint"] or "official released checkpoint"
        lines.append(
            f"- `{result['variant']}` ({result['prompt_protocol']}): metrics `{result['metrics_csv']}`; checkpoint `{checkpoint}`."
        )
    lines.extend(
        [
            "",
            "## Logs",
            "",
            "- Official baseline: `outputs/semantickitti/baseline.log`; recovery reruns are in `official-common_recovery.log`.",
            "- Released object-serial baseline: `outputs/semantickitti/baseline_serial.log`; recovery reruns are in `official-serial_recovery.log`.",
            "- Supervised training/evaluation: `outputs/semantickitti/supervised_train.log` and `outputs/semantickitti/supervised_eval.log`.",
            "- Unsupervised training/evaluation: `outputs/semantickitti/unsupervised_train.log` and `outputs/semantickitti/unsupervised_eval.log`.",
            "- Live pipeline health: `outputs/semantickitti/progress.json` and `outputs/semantickitti/watchdog.log`.",
            "- Strict collection audit: `outputs/semantickitti/collect_results.log`.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "conda activate cm_inter4d",
            "CUDA_VISIBLE_DEVICES=0 ./scripts/run_semantickitti_experiments.sh baseline",
            "CUDA_VISIBLE_DEVICES=0 ./scripts/run_semantickitti_experiments.sh baseline-serial",
            "./scripts/run_semantickitti_training_resilient.sh supervised 0 outputs/semantickitti/supervised_train.log",
            "./scripts/run_semantickitti_training_resilient.sh unsupervised 1 outputs/semantickitti/unsupervised_train.log",
            "./scripts/run_all_semantickitti_evaluations.sh supervised saved/SemanticKITTI-supervised-multi-full-run/last.ckpt 0",
            "./scripts/run_all_semantickitti_evaluations.sh unsupervised saved/SemanticKITTI-unsupervised-multi-full-run/last.ckpt 1",
            "python scripts/collect_semantickitti_results.py",
            "```",
            "",
            "The exact experiment definitions are in `conf/experiments/semantickitti_*.yaml`;",
            "the protocol and individual-mode commands are documented in",
            "`docs/semantickitti_multi_interaction_experiments.md`.",
            "",
        ]
    )
    return "\n".join(lines)


def write_csv_table(path, results):
    fieldnames = [
        "variant",
        "prompt_protocol",
        "interaction_modes",
        "tokens_per_anchor",
        "round_unit",
        "text_scope",
        "processed_validation_frames",
    ]
    fieldnames.extend(f"iou_at_{index}_percent" for index in range(1, 11))
    fieldnames.extend(f"noc_at_{threshold}" for threshold in (50, 65, 80, 85, 90))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            row = {
                "variant": result["variant"],
                "prompt_protocol": result["prompt_protocol"],
                "interaction_modes": "+".join(result["interaction_modes"]),
                "tokens_per_anchor": result["tokens_per_anchor"],
                "round_unit": result["round_unit"],
                "text_scope": result["text_scope"] or "",
                "processed_validation_frames": result["validation_coverage"]["processed_frames"],
            }
            row.update(
                {
                    f"iou_at_{index}_percent": f"{100.0 * result['iou'][str(index)]:.4f}"
                    for index in range(1, 11)
                }
            )
            row.update(
                {
                    f"noc_at_{threshold}": f"{result['noc'][str(threshold)]:.4f}"
                    for threshold in (50, 65, 80, 85, 90)
                }
            )
            writer.writerow(row)


def render_latex_table(results):
    headers = ["Variant", "Protocol"]
    headers.extend(f"IoU@{index}" for index in range(1, 11))
    headers.extend(f"NoC@{threshold}" for threshold in (50, 65, 80, 85, 90))
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Interactive segmentation on SemanticKITTI sequence 08. IoU is reported in percent.}",
        "\\label{tab:semantickitti_multi_interaction}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{ll" + "r" * 15 + "}",
        "\\toprule",
        " & ".join(headers) + " \\\\",
        "\\midrule",
    ]
    for result in results:
        cells = [result["variant"], result["prompt_protocol"]]
        cells.extend(f"{100.0 * result['iou'][str(index)]:.2f}" for index in range(1, 11))
        cells.extend(f"{result['noc'][str(threshold)]:.2f}" for threshold in (50, 65, 80, 85, 90))
        lines.append(" & ".join(cells) + " \\\\")
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def write_training_history_csv(path, histories):
    fieldnames = [
        "variant",
        "epoch",
        "global_step",
        "target_miou",
        "loss",
        "learning_rate",
        "source_metrics_csv",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for variant, history in histories.items():
            for record in history["epochs"]:
                writer.writerow({"variant": variant, **record})


def validate_dataset_indexes():
    validation_index = ROOT / "datasets" / "jsons" / "semantickitti_validation_list.json"
    training_index = ROOT / "datasets" / "jsons" / "semantickitti_train_list.json"
    with training_index.open(encoding="utf-8") as handle:
        training_frames = json.load(handle)
    with validation_index.open(encoding="utf-8") as handle:
        validation_frames = json.load(handle)

    training_count = len(training_frames)
    validation_count = len(validation_frames)
    if training_count != 19130:
        raise RuntimeError(f"Expected 19,130 training frames, found {training_count}")
    if validation_count != 4071:
        raise RuntimeError(f"Expected 4,071 validation frames, found {validation_count}")

    training_scenes = {int(frame["scene"]) for frame in training_frames.values()}
    validation_scenes = {int(frame["scene"]) for frame in validation_frames.values()}
    expected_training_scenes = set(range(8)) | {9, 10}
    if training_scenes != expected_training_scenes:
        raise RuntimeError(
            f"SemanticKITTI training split mismatch: expected {sorted(expected_training_scenes)}, "
            f"found {sorted(training_scenes)}"
        )
    if validation_scenes != {8}:
        raise RuntimeError(f"SemanticKITTI validation split must contain only sequence 08: {validation_scenes}")

    training_paths = [frame["filepath"] for frame in training_frames.values()]
    validation_paths = [frame["filepath"] for frame in validation_frames.values()]
    if len(set(training_paths)) != training_count or len(set(validation_paths)) != validation_count:
        raise RuntimeError("SemanticKITTI train or validation index contains duplicate point-cloud paths.")
    overlap = set(training_paths) & set(validation_paths)
    if overlap:
        raise RuntimeError(f"SemanticKITTI train/validation leakage detected: {sorted(overlap)[:3]}")
    validation_ids = {Path(path).stem for path in validation_paths}
    expected_validation_ids = {f"{index:06d}" for index in range(4071)}
    if validation_ids != expected_validation_ids:
        raise RuntimeError("SemanticKITTI sequence 08 index does not cover frames 000000 through 004070 exactly.")

    indexed_files = {
        "training_points": [Path(frame["filepath"]) for frame in training_frames.values()],
        "training_labels": [Path(frame["label_filepath"]) for frame in training_frames.values()],
        "validation_points": [Path(frame["filepath"]) for frame in validation_frames.values()],
        "validation_labels": [Path(frame["label_filepath"]) for frame in validation_frames.values()],
    }
    missing_or_empty = {
        group: [str(path) for path in paths if not path.is_file() or path.stat().st_size == 0]
        for group, paths in indexed_files.items()
    }
    missing_or_empty = {
        group: paths[:3] for group, paths in missing_or_empty.items() if paths
    }
    if missing_or_empty:
        raise FileNotFoundError(
            f"SemanticKITTI index references missing or empty files: {missing_or_empty}"
        )
    duplicate_label_paths = {
        group: len(paths) - len(set(paths))
        for group, paths in indexed_files.items()
        if group.endswith("labels") and len(paths) != len(set(paths))
    }
    if duplicate_label_paths:
        raise RuntimeError(
            f"SemanticKITTI index contains duplicate label files: {duplicate_label_paths}"
        )
    return {
        "training_frames": training_count,
        "training_sequences": sorted(training_scenes),
        "validation_frames": validation_count,
        "validation_sequences": sorted(validation_scenes),
        "overlap": 0,
        "verified_nonempty_files": {
            group: len(paths) for group, paths in indexed_files.items()
        },
    }


def build_completion_audit(
    results,
    checkpoint_metadata,
    training_histories,
    asset_metadata,
    artifact_paths,
):
    expected_variants = [
        "official-click-released-object-serial",
        "official-click-common-protocol",
        *[f"supervised-{mode}" for mode in MODES],
        *[f"unsupervised-{mode}" for mode in MODES],
    ]
    result_variants = [result["variant"] for result in results]
    coverage_keys = {
        "scene_size/number_of_points_validation_step",
        "validation/full_mIoU_sweep_0_step",
        "validation/quantized_mIoU_step",
    }
    checks = {
        "exact_twelve_result_rows": result_variants == expected_variants,
        "all_sequence08_frames_evaluated": all(
            result["validation_coverage"].get("processed_frames") == 4071
            and result["validation_coverage"].get("per_frame_metric_counts")
            == {key: 4071 for key in coverage_keys}
            for result in results
        ),
        "all_iou_1_to_10_present": all(
            set(result["iou"]) == {str(index) for index in range(1, 11)}
            and all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in result["iou"].values())
            for result in results
        ),
        "all_noc_targets_present": all(
            set(result["noc"]) == {"50", "65", "80", "85", "90"}
            and all(math.isfinite(value) and 0.0 <= value <= 10.0 for value in result["noc"].values())
            for result in results
        ),
        "both_training_histories_have_30_epochs": all(
            [record["epoch"] for record in training_histories[variant]["epochs"]]
            == list(range(30))
            for variant in ("supervised", "unsupervised")
        ),
        "both_final_checkpoints_are_epoch_29": all(
            checkpoint_metadata[supervision][filename]["epoch"] == 29
            and checkpoint_metadata[supervision][filename]["global_step"] == 30 * 19130
            for supervision in ("supervised", "geometry_pseudo")
            for filename in ("last.ckpt", "epoch=29.ckpt")
        ),
        "train_validation_split_is_disjoint": asset_metadata["split"].get("overlap") == 0,
        "unsupervised_training_read_no_labels": (
            asset_metadata["runtime_audits"]["unsupervised_data"]["result"].get("label_reads") == 0
            and asset_metadata["runtime_audits"]["unsupervised_data"]["result"].get(
                "retained_label_paths"
            )
            == 0
        ),
        "all_runtime_audits_passed": all(
            audit["result"].get("status") == "passed"
            for audit in asset_metadata["runtime_audits"].values()
        ),
        "final_pipeline_health_passed": asset_metadata["pipeline_health"]["result"].get(
            "healthy"
        )
        is True,
    }

    log_groups = {
        "official_common": (
            ROOT / "outputs" / "semantickitti" / "baseline.log",
            ROOT / "outputs" / "semantickitti" / "official-common_recovery.log",
        ),
        "official_serial": (
            ROOT / "outputs" / "semantickitti" / "baseline_serial.log",
            ROOT / "outputs" / "semantickitti" / "official-serial_recovery.log",
        ),
        "supervised_training": (
            ROOT / "outputs" / "semantickitti" / "supervised_train.log",
        ),
        "unsupervised_training": (
            ROOT / "outputs" / "semantickitti" / "unsupervised_train.log",
        ),
        "supervised_evaluation": (
            ROOT / "outputs" / "semantickitti" / "supervised_eval.log",
            ROOT / "outputs" / "semantickitti" / "supervised_eval_recovery.log",
        ),
        "unsupervised_evaluation": (
            ROOT / "outputs" / "semantickitti" / "unsupervised_eval.log",
            ROOT / "outputs" / "semantickitti" / "unsupervised_eval_recovery.log",
        ),
        "watchdog": (ROOT / "outputs" / "semantickitti" / "watchdog.log",),
        "collector": (ROOT / "outputs" / "semantickitti" / "collect_results.log",),
    }
    log_metadata = {
        name: [
            {
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
            }
            for path in paths
            if path.is_file() and path.stat().st_size > 0
        ]
        for name, paths in log_groups.items()
    }
    checks["all_required_log_groups_present"] = all(log_metadata.values())

    artifacts = {}
    for path in artifact_paths:
        if path.is_file() and path.stat().st_size > 0:
            artifacts[path.name] = {
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
    checks["all_result_artifacts_present"] = len(artifacts) == len(artifact_paths)

    failed_checks = sorted(name for name, passed in checks.items() if not passed)
    if failed_checks:
        raise RuntimeError(f"SemanticKITTI completion audit failed: {failed_checks}")
    return {
        "status": "passed",
        "checks": checks,
        "result_variants": result_variants,
        "result_row_count": len(results),
        "trained_model_evaluation_count": sum(
            result["variant"].startswith(("supervised-", "unsupervised-"))
            for result in results
        ),
        "official_baseline_count": sum(
            result["variant"].startswith("official-") for result in results
        ),
        "logs": log_metadata,
        "artifacts": artifacts,
    }


def main():
    asset_metadata = validate_required_assets()
    asset_metadata["split"] = validate_dataset_indexes()
    asset_metadata["runtime_audits"] = validate_runtime_audits()
    asset_metadata["pipeline_health"] = validate_pipeline_health_snapshot()
    environment_metadata = collect_environment_metadata()
    baseline_dir = SAVED / "SemanticKITTI-official-baseline-full-run"
    serial_baseline_dir = SAVED / "SemanticKITTI-official-baseline-serial-full-run"
    supervised_checkpoint = SAVED / "SemanticKITTI-supervised-multi-full-run" / "last.ckpt"
    unsupervised_checkpoint = SAVED / "SemanticKITTI-unsupervised-multi-full-run" / "last.ckpt"
    if not supervised_checkpoint.is_file() or not unsupervised_checkpoint.is_file():
        raise FileNotFoundError("Both final supervised and unsupervised checkpoints are required.")
    checkpoint_metadata = {}
    training_histories = {}
    for training_dir, supervision in (
        (supervised_checkpoint.parent, "supervised"),
        (unsupervised_checkpoint.parent, "geometry_pseudo"),
    ):
        validate_training_protocol(training_dir, supervision)
        checkpoint_metadata[supervision] = validate_training_checkpoints(training_dir)
        variant = "supervised" if supervision == "supervised" else "unsupervised"
        training_histories[variant] = read_training_history(training_dir)

    results = [
        collect_variant(
            "official-click-released-object-serial",
            serial_baseline_dir,
            parallel_prompt_rounds=False,
            expected_modes=("click",),
        ),
        collect_variant(
            "official-click-common-protocol",
            baseline_dir,
            expected_modes=("click",),
        ),
    ]
    for variant, checkpoint in (
        ("supervised", supervised_checkpoint),
        ("unsupervised", unsupervised_checkpoint),
    ):
        for mode in MODES:
            experiment_dir = latest_directory(f"*-SemanticKITTI-{variant}-{mode}-eval")
            expected_modes = MODES[:-1] if mode == "unified" else (mode,)
            expected_supervision = "supervised" if variant == "supervised" else "geometry_pseudo"
            results.append(
                collect_variant(
                    f"{variant}-{mode}",
                    experiment_dir,
                    checkpoint,
                    expected_modes=expected_modes,
                    interactions_enabled=True,
                    expected_supervision=expected_supervision,
                )
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    comparisons = build_comparisons(results)
    interaction_analysis = build_interaction_analysis(results)
    training_summaries = summarize_training_history(training_histories)
    json_path = OUTPUT_DIR / "metrics.json"
    comparisons_path = OUTPUT_DIR / "comparisons.json"
    reference_path = OUTPUT_DIR / "published_reference.json"
    assets_path = OUTPUT_DIR / "assets.json"
    checkpoint_metadata_path = OUTPUT_DIR / "checkpoint_metadata.json"
    markdown_path = OUTPUT_DIR / "README.md"
    csv_path = OUTPUT_DIR / "metrics.csv"
    latex_path = OUTPUT_DIR / "metrics.tex"
    training_history_path = OUTPUT_DIR / "training_history.json"
    training_history_csv_path = OUTPUT_DIR / "training_history.csv"
    analysis_path = OUTPUT_DIR / "analysis.json"
    environment_path = OUTPUT_DIR / "environment.json"
    completion_audit_path = OUTPUT_DIR / "completion_audit.json"
    json_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    comparisons_path.write_text(json.dumps(comparisons, indent=2) + "\n", encoding="utf-8")
    reference_path.write_text(json.dumps(PUBLISHED_REFERENCE, indent=2) + "\n", encoding="utf-8")
    assets_path.write_text(json.dumps(asset_metadata, indent=2) + "\n", encoding="utf-8")
    checkpoint_metadata_path.write_text(
        json.dumps(checkpoint_metadata, indent=2) + "\n", encoding="utf-8"
    )
    training_history_path.write_text(
        json.dumps(training_histories, indent=2) + "\n", encoding="utf-8"
    )
    analysis_path.write_text(
        json.dumps(interaction_analysis, indent=2) + "\n", encoding="utf-8"
    )
    environment_path.write_text(
        json.dumps(environment_metadata, indent=2) + "\n", encoding="utf-8"
    )
    markdown_path.write_text(
        render_markdown(results, comparisons, training_summaries, interaction_analysis),
        encoding="utf-8",
    )
    write_csv_table(csv_path, results)
    latex_path.write_text(render_latex_table(results), encoding="utf-8")
    write_training_history_csv(training_history_csv_path, training_histories)
    artifact_paths = (
        markdown_path,
        json_path,
        csv_path,
        latex_path,
        comparisons_path,
        reference_path,
        assets_path,
        checkpoint_metadata_path,
        training_history_path,
        training_history_csv_path,
        analysis_path,
        environment_path,
    )
    completion_audit = build_completion_audit(
        results,
        checkpoint_metadata,
        training_histories,
        asset_metadata,
        artifact_paths,
    )
    completion_audit_path.write_text(
        json.dumps(completion_audit, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"checkpoint_metadata": checkpoint_metadata}, indent=2))
    print(markdown_path)
    print(json_path)
    print(comparisons_path)
    print(reference_path)
    print(assets_path)
    print(checkpoint_metadata_path)
    print(csv_path)
    print(latex_path)
    print(training_history_path)
    print(training_history_csv_path)
    print(analysis_path)
    print(environment_path)
    print(completion_audit_path)


if __name__ == "__main__":
    main()
