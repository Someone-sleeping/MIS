#!/usr/bin/env python3
"""Cache label-free CLIP image features for SemanticKITTI geometry objects."""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from datasets.lidar_semantickitti import SemanticKittiDataset


DEFAULT_GEOMETRY_CONFIG = {
    "num_rows": 64,
    "num_cols": 2048,
    "fov_up": 3.0,
    "fov_down": -25.0,
    "base_threshold": 0.35,
    "range_threshold": 0.025,
    "min_points": 30,
    "max_objects": 32,
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        default="datasets/jsons/semantickitti_train_list.json",
    )
    parser.add_argument(
        "--data-root",
        default="data/SemanticKITTI",
    )
    parser.add_argument(
        "--model",
        default="pretrained/hf/openai_clip-vit-base-patch32",
    )
    parser.add_argument(
        "--output-dir",
        default="data/SemanticKITTI/clip_object_features",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--min-visible-points", type=int, default=8)
    parser.add_argument("--crop-padding", type=float, default=0.12)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_calibration(path):
    matrices = {}
    with open(path) as handle:
        for line in handle:
            key, values = line.split(":", maxsplit=1)
            matrices[key] = np.fromstring(values, sep=" ", dtype=np.float64)

    transform_values = matrices.get("Tr", matrices.get("Tr_velo_to_cam"))
    if transform_values is None:
        raise KeyError(
            f"Missing LiDAR-to-camera transform in {path}. "
            "Install the official KITTI odometry calibration files "
            "(data_odometry_calib.zip)."
        )

    transform = np.eye(4, dtype=np.float64)
    transform[:3, :4] = transform_values.reshape(3, 4)
    projections = {}
    for camera_name in ("P2", "P3"):
        projections[camera_name] = matrices[camera_name].reshape(3, 4) @ transform
    return projections


def project_points(points, projection, image_size):
    homogeneous = np.concatenate(
        [points.astype(np.float64), np.ones((points.shape[0], 1), dtype=np.float64)],
        axis=1,
    )
    camera = homogeneous @ projection.T
    depth = camera[:, 2]
    uv = camera[:, :2] / np.maximum(depth[:, None], 1e-8)
    width, height = image_size
    valid = (
        (depth > 0)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < width)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < height)
    )
    return uv, valid


def crop_for_object(image, uv, valid, object_mask, padding):
    visible = valid & object_mask
    visible_count = int(visible.sum())
    if visible_count == 0:
        return None, visible_count

    object_uv = uv[visible]
    lower = object_uv.min(axis=0)
    upper = object_uv.max(axis=0)
    extent = np.maximum(upper - lower, 12.0)
    lower -= padding * extent
    upper += padding * extent

    width, height = image.size
    left = max(0, int(np.floor(lower[0])))
    top = max(0, int(np.floor(lower[1])))
    right = min(width, int(np.ceil(upper[0])) + 1)
    bottom = min(height, int(np.ceil(upper[1])) + 1)
    if right - left < 4 or bottom - top < 4:
        return None, visible_count
    return image.crop((left, top, right, bottom)).convert("RGB"), visible_count


def encode_crops(model, processor, records, device, batch_size):
    features = []
    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            inputs = processor(
                images=[record["crop"] for record in batch],
                return_tensors="pt",
            )
            pixel_values = inputs["pixel_values"].to(device)
            image_features = model.get_image_features(pixel_values=pixel_values)
            image_features = torch.nn.functional.normalize(image_features, dim=-1)
            features.extend(image_features.cpu().numpy())
    return features


def save_frame(path, object_features):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp.npz")
    if not object_features:
        np.savez_compressed(
            temporary_path,
            object_ids=np.zeros(0, dtype=np.int16),
            clip_features=np.zeros((0, 512), dtype=np.float16),
            visible_counts=np.zeros(0, dtype=np.int32),
        )
        temporary_path.replace(path)
        return

    object_ids = np.asarray(sorted(object_features), dtype=np.int16)
    features = []
    visible_counts = []
    for object_id in object_ids:
        records = object_features[int(object_id)]
        weights = np.asarray(
            [record["visible_count"] for record in records],
            dtype=np.float32,
        )
        stacked = np.stack([record["feature"] for record in records])
        feature = np.average(stacked, axis=0, weights=weights)
        feature /= max(np.linalg.norm(feature), 1e-8)
        features.append(feature.astype(np.float16))
        visible_counts.append(int(weights.sum()))

    np.savez_compressed(
        temporary_path,
        object_ids=object_ids,
        clip_features=np.stack(features),
        visible_counts=np.asarray(visible_counts, dtype=np.int32),
    )
    temporary_path.replace(path)


def main():
    args = parse_args()
    device = torch.device(args.device)
    data_root = Path(args.data_root).resolve()
    output_dir = Path(args.output_dir)

    with open(args.manifest) as handle:
        manifest = json.load(handle)
    scans = list(manifest.values())[:: max(1, args.frame_stride)]
    if args.max_frames is not None:
        scans = scans[: args.max_frames]

    model = CLIPModel.from_pretrained(args.model, local_files_only=True).to(device)
    processor = CLIPProcessor.from_pretrained(args.model, local_files_only=True)
    model.eval()

    geometry_segmenter = object.__new__(SemanticKittiDataset)
    geometry_segmenter.geometry_pseudo = DEFAULT_GEOMETRY_CONFIG
    calibration_cache = {}
    cached = 0
    skipped = 0

    for scan_index, scan in enumerate(scans):
        point_path = Path(scan["filepath"])
        sequence = point_path.parent.parent.name
        frame = point_path.stem
        output_path = output_dir / sequence / f"{frame}.npz"
        if output_path.exists() and not args.overwrite:
            skipped += 1
            continue

        image_paths = [
            data_root / "sequences" / sequence / "image_2" / f"{frame}.png",
            data_root / "sequences" / sequence / "image_3" / f"{frame}.png",
        ]
        if not all(path.exists() for path in image_paths):
            raise FileNotFoundError(
                f"Missing KITTI odometry images for sequence {sequence}, frame {frame}"
            )

        if sequence not in calibration_cache:
            calibration_cache[sequence] = load_calibration(
                data_root / "sequences" / sequence / "calib.txt"
            )

        points = np.fromfile(point_path, dtype=np.float32).reshape(-1, 4)[:, :3]
        object_labels, _, _, _ = (
            SemanticKittiDataset.generate_geometry_object_labels(
                geometry_segmenter,
                points,
                {},
                {},
                {},
            )
        )
        records = []
        for image_path, projection_name in zip(image_paths, ("P2", "P3")):
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                uv, valid = project_points(
                    points,
                    calibration_cache[sequence][projection_name],
                    image.size,
                )
                for object_id in np.unique(object_labels):
                    if object_id == 0:
                        continue
                    crop, visible_count = crop_for_object(
                        image,
                        uv,
                        valid,
                        object_labels == object_id,
                        args.crop_padding,
                    )
                    if crop is None or visible_count < args.min_visible_points:
                        continue
                    records.append(
                        {
                            "object_id": int(object_id),
                            "crop": crop,
                            "visible_count": visible_count,
                        }
                    )

        if not records:
            save_frame(output_path, {})
            cached += 1
            continue
        encoded = encode_crops(
            model,
            processor,
            records,
            device,
            args.batch_size,
        )
        object_features = {}
        for record, feature in zip(records, encoded):
            record["feature"] = feature
            object_features.setdefault(record["object_id"], []).append(record)
        save_frame(output_path, object_features)
        cached += 1

        if cached % 100 == 0:
            print(
                f"cached={cached} skipped={skipped} "
                f"processed={scan_index + 1}/{len(scans)}",
                flush=True,
            )

    print(f"completed cached={cached} skipped={skipped} total={len(scans)}")


if __name__ == "__main__":
    main()
