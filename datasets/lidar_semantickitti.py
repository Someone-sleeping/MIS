import numpy as np
import volumentations as V
import yaml
import json
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from torch.utils.data import Dataset
from pathlib import Path
from typing import Optional
from random import random, shuffle


class SemanticKittiDataset(Dataset):
    def __init__(
        self,
        data_dir: Optional[str] = "datasets/jsons/",
        mode: Optional[str] = "train",
        volume_augmentations_path: Optional[str] = None,
        sweep: Optional[int] = 1,
        center_coordinates=True,
        window_overlap=0,
        supervision="supervised",
        geometry_pseudo=None,
        frame_stride=1,
        clip_object_feature_dir=None,
    ):
        super(SemanticKittiDataset, self).__init__()

        self.mode = mode
        self.data_dir = data_dir
        self.sweep = sweep
        self.center_coordinates = center_coordinates
        self.supervision = supervision
        self.geometry_pseudo = geometry_pseudo or {}
        self.frame_stride = max(1, int(frame_stride))
        self.clip_object_feature_dir = (
            Path(clip_object_feature_dir)
            if clip_object_feature_dir
            else None
        )
        self.config = self._load_yaml("conf/semantic-kitti.yaml")

        if self.supervision == "geometry_pseudo" and sweep != 1:
            raise ValueError("Geometry-pseudo SemanticKITTI training currently requires sweep=1.")

        if sweep > 1:
            self.drop_outliers = True
        else:
            self.drop_outliers = False

        # loading database file
        database_path = Path(self.data_dir)
        database_file = database_path.joinpath(f"semantickitti_{mode}_list.json")
        if not database_file.exists():
            raise FileNotFoundError(f"Database file not found at {database_file}")
        with open(database_file) as json_file:
            self.data = json.load(json_file)
        if self.supervision == "geometry_pseudo":
            for sample in self.data.values():
                sample.pop("label_filepath", None)

        # reformulating in sweeps
        data = [[]]
        scene_names = list(self.data.keys())
        last_scene = self.data[scene_names[0]]["scene"]
        for scene_name in scene_names:
            x = self.data[scene_name]  # get the actual sample from the dictionary
            if x["scene"] == last_scene:
                data[-1].append(x)
            else:
                last_scene = x["scene"]
                data.append([x])
        for i in range(len(data)):
            data[i] = list(self.chunks(data[i], sweep, overlap=window_overlap))
        self.data = [val for sublist in data for val in sublist]
        self.data = self.data[:: self.frame_stride]

        # augmentations
        self.volume_augmentations = V.NoOp()
        if volume_augmentations_path is not None:
            self.volume_augmentations = V.load(volume_augmentations_path, data_format="yaml")

    def chunks(self, lst, n, overlap=0):
        if "train" in self.mode or n == 1:
            for i in range(len(lst) - n + 1):
                yield lst[i : i + n]
        else:
            if overlap == 0:
                # Non-overlapping chunks
                for i in range(0, len(lst) - n, n):
                    yield lst[i : i + n]
                # Ensure the last chunk is also of size n, taking the last n elements
                yield lst[-n:]

            # overlapping chunks
            else:
                step = n - overlap  # Determine the step size based on the overlap
                for i in range(0, len(lst) - n, step):
                    yield lst[i : i + n]
                # Ensure the last chunk is also of size n, taking the last n elements
                yield lst[-n:]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        coordinates_list = []
        features_list = []
        labels_list = []
        acc_num_points = []
        num_obj_in_scene = []
        obj2label_maps_list = []
        file_paths = []
        clip_object_features_list = []

        # for debugging can specify idx = 1397 (for scene 1397)
        label2obj_map, obj2label_map, click_idx = {}, {}, {}
        for time, scan in enumerate(self.data[idx]):
            file_paths.append(scan["filepath"])
            points = np.fromfile(scan["filepath"], dtype=np.float32).reshape(-1, 4)
            sensor_coordinates = points[:, :3]
            coordinates = sensor_coordinates.copy()
            # rotate and translate
            pose = np.array(scan["pose"]).T
            coordinates = coordinates @ pose[:3, :3] + pose[3, :3]

            # features
            features = points[:, 3:4]  # intensity
            time_array = np.ones((features.shape[0], 1)) * time
            features = np.hstack((time_array, features))  # (time, intensity)

            # labels
            if self.supervision == "geometry_pseudo":
                labels, obj2label_map, click_idx, label2obj_map = self.generate_geometry_object_labels(
                    sensor_coordinates,
                    label2obj_map,
                    obj2label_map,
                    click_idx,
                )
                obj2label_maps_list.append(obj2label_map)
                num_obj_in_scene.append(len(np.unique(labels)) - int(np.any(labels == 0)))
                clip_object_features_list.append(
                    self.load_clip_object_features(scan["filepath"])
                    if "train" in self.mode
                    else None
                )
            elif "test" in self.mode:
                labels = np.zeros_like(features).astype(np.int64)
                obj2label_maps_list.append({})
                clip_object_features_list.append(None)
            else:
                # Convert the panoptic labels into object labels
                labels, obj2label_map, click_idx, label2obj_map = self.generate_object_labels(scan, label2obj_map, obj2label_map, click_idx)
                obj2label_maps_list.append(obj2label_map)
                unique_labels = np.unique(labels)
                unique_labels = unique_labels[unique_labels != 0]
                num_obj_in_scene.append(len(unique_labels))
                clip_object_features_list.append(None)

            if self.drop_outliers:
                # Create a boolean mask where labels are not 0
                mask = labels != 0
                # Apply the mask to each array
                labels = labels[mask]
                coordinates = coordinates[mask]
                features = features[mask]

            acc_num_points.append(len(labels))
            labels_list.append(labels)
            coordinates_list.append(coordinates)
            features_list.append(features)

        coordinates = np.vstack(coordinates_list)
        if self.center_coordinates:
            coordinates -= coordinates.mean(0)
        features = np.vstack(features_list)
        labels = np.hstack(labels_list)

        # Enrich the features with the distance to the center
        center_coordinate = coordinates.mean(0)
        features = np.hstack((features, np.linalg.norm(coordinates - center_coordinate, axis=1)[:, np.newaxis]))

        # volume and image augmentations for train
        if "train" in self.mode:
            coordinates -= coordinates.mean(0)
            if 0.5 > random():
                coordinates += np.random.uniform(coordinates.min(0), coordinates.max(0)) / 2
            aug = self.volume_augmentations(points=coordinates)
            coordinates = aug["points"]

        # stack coordinates and features: ((coordinates),(time, intensity, distance))
        features = np.hstack((coordinates, features))

        return {
            "sequence": file_paths,
            "num_points": acc_num_points,
            "num_obj": num_obj_in_scene,
            "coordinates": coordinates,
            "features": features,
            "labels": labels,
            "click_idx": click_idx,
            "obj2label": obj2label_maps_list,
            "clip_object_features": clip_object_features_list,
        }

    def load_clip_object_features(self, point_filepath):
        if self.clip_object_feature_dir is None:
            return None
        point_path = Path(point_filepath)
        sequence = point_path.parent.parent.name
        cache_path = self.clip_object_feature_dir / sequence / f"{point_path.stem}.npz"
        if not cache_path.exists():
            raise FileNotFoundError(
                f"Missing CLIP object feature cache: {cache_path}"
            )
        with np.load(cache_path) as cache:
            object_ids = cache["object_ids"]
            clip_features = cache["clip_features"].astype(np.float32)
            visible_counts = cache["visible_counts"].astype(np.int64)
        return {
            str(int(object_id)): {
                "feature": feature,
                "visible_count": int(visible_count),
            }
            for object_id, feature, visible_count in zip(
                object_ids,
                clip_features,
                visible_counts,
            )
        }

    def generate_object_labels(self, scan, label2obj_map, obj2label_map, click_idx):
        # Extract semantic labels
        panoptic_labels = np.fromfile(scan["label_filepath"], dtype=np.uint32)
        semantic_labels = panoptic_labels & 0xFFFF
        updated_semantic_labels = np.vectorize(self.config["learning_map"].__getitem__)(semantic_labels)
        # Update semantic labels according to the learning map
        panoptic_labels &= np.array(~0xFFFF).astype(np.uint32)  # Clear lower 16 bits
        panoptic_labels |= updated_semantic_labels.astype(np.uint32)  # Set lower 16 bits with updated semantic labels

        unique_panoptic_labels = np.unique(panoptic_labels)
        unique_panoptic_labels = unique_panoptic_labels[unique_panoptic_labels != 0].tolist()  # Drop 0 (outlier class)
        shuffle(unique_panoptic_labels)

        obj_labels = np.zeros(panoptic_labels.shape)
        if label2obj_map == {}:
            # This is the first scene we are generating object labels
            for obj_idx, label in enumerate(unique_panoptic_labels):
                obj_idx += 1  # 0 is background
                obj_labels[panoptic_labels == label] = int(obj_idx)
                obj2label_map[str(int(obj_idx))] = int(label)
                label2obj_map[label] = int(obj_idx)
                click_idx[str(obj_idx)] = []
            # Background
            click_idx["0"] = []
        else:
            # We have already generated object labels for previous scene in the sweep, now need to update for new object
            current_obj_idx = max(label2obj_map.values()) + 1  # In case there are new objects in the scene, add them as the following index
            for label in unique_panoptic_labels:
                if label in label2obj_map.keys():
                    defined_obj_id = label2obj_map[label]
                    obj_labels[panoptic_labels == label] = int(defined_obj_id)
                else:
                    # a new obj is introduced
                    obj2label_map[str(int(current_obj_idx))] = int(label)
                    label2obj_map[label] = int(current_obj_idx)
                    obj_labels[panoptic_labels == label] = int(current_obj_idx)
                    click_idx[str(current_obj_idx)] = []
                    current_obj_idx += 1

        return obj_labels, obj2label_map, click_idx, label2obj_map

    def generate_geometry_object_labels(self, coordinates, label2obj_map, obj2label_map, click_idx):
        """Create pseudo objects from LiDAR geometry without loading semantic labels."""
        if label2obj_map:
            raise ValueError("Geometry pseudo labels do not support multi-sweep association.")

        num_rows = int(self.geometry_pseudo.get("num_rows", 64))
        num_cols = int(self.geometry_pseudo.get("num_cols", 2048))
        fov_up = np.deg2rad(float(self.geometry_pseudo.get("fov_up", 3.0)))
        fov_down = np.deg2rad(float(self.geometry_pseudo.get("fov_down", -25.0)))
        base_threshold = float(self.geometry_pseudo.get("base_threshold", 0.35))
        range_threshold = float(self.geometry_pseudo.get("range_threshold", 0.025))
        min_points = int(self.geometry_pseudo.get("min_points", 30))
        max_objects = int(self.geometry_pseudo.get("max_objects", 32))

        ranges = np.linalg.norm(coordinates, axis=1)
        valid = ranges > 1e-3
        yaw = np.arctan2(coordinates[:, 1], coordinates[:, 0])
        pitch = np.arcsin(np.clip(coordinates[:, 2] / np.maximum(ranges, 1e-3), -1.0, 1.0))
        cols = np.floor(0.5 * (1.0 - yaw / np.pi) * num_cols).astype(np.int64) % num_cols
        rows = np.floor((1.0 - (pitch - fov_down) / (fov_up - fov_down)) * num_rows).astype(np.int64)
        valid &= (rows >= 0) & (rows < num_rows)

        point_ids = np.flatnonzero(valid)
        pixels = rows[valid] * num_cols + cols[valid]
        order = np.lexsort((ranges[valid], pixels))
        sorted_pixels = pixels[order]
        keep = np.r_[True, sorted_pixels[1:] != sorted_pixels[:-1]]
        projected_ids = point_ids[order[keep]]
        projected_pixels = sorted_pixels[keep]

        grid = np.full(num_rows * num_cols, -1, dtype=np.int64)
        grid[projected_pixels] = np.arange(projected_ids.size, dtype=np.int64)
        grid = grid.reshape(num_rows, num_cols)

        edge_sources = []
        edge_targets = []
        for shifted in (np.roll(grid, -1, axis=1), np.pad(grid[1:], ((0, 1), (0, 0)), constant_values=-1)):
            source = grid.reshape(-1)
            target = shifted.reshape(-1)
            pair_valid = (source >= 0) & (target >= 0)
            source = source[pair_valid]
            target = target[pair_valid]
            source_points = coordinates[projected_ids[source]]
            target_points = coordinates[projected_ids[target]]
            distances = np.linalg.norm(source_points - target_points, axis=1)
            local_ranges = np.minimum(ranges[projected_ids[source]], ranges[projected_ids[target]])
            connected = distances <= base_threshold + range_threshold * local_ranges
            edge_sources.append(source[connected])
            edge_targets.append(target[connected])

        if projected_ids.size == 0:
            component_ids = np.zeros(0, dtype=np.int64)
        else:
            source = np.concatenate(edge_sources)
            target = np.concatenate(edge_targets)
            adjacency = coo_matrix(
                (np.ones(source.size * 2, dtype=np.uint8), (np.r_[source, target], np.r_[target, source])),
                shape=(projected_ids.size, projected_ids.size),
            )
            _, component_ids = connected_components(adjacency, directed=False)

        pixel_components = np.full(num_rows * num_cols, -1, dtype=np.int64)
        pixel_components[projected_pixels] = component_ids
        raw_components = np.full(coordinates.shape[0], -1, dtype=np.int64)
        raw_components[valid] = pixel_components[pixels]

        component_values, component_sizes = np.unique(raw_components[raw_components >= 0], return_counts=True)
        eligible = component_values[component_sizes >= min_points]
        eligible_sizes = component_sizes[component_sizes >= min_points]
        selected = eligible[np.argsort(eligible_sizes)[::-1][:max_objects]]

        obj_labels = np.zeros(coordinates.shape[0], dtype=np.int64)
        click_idx["0"] = []
        for obj_id, component_id in enumerate(selected, start=1):
            obj_labels[raw_components == component_id] = obj_id
            obj2label_map[str(obj_id)] = 0
            label2obj_map[int(component_id)] = obj_id
            click_idx[str(obj_id)] = []

        return obj_labels, obj2label_map, click_idx, label2obj_map

    def augment(self, point_cloud):
        if np.random.random() > 0.5:
            # Flipping along the YZ plane
            point_cloud[:, 0] = -1 * point_cloud[:, 0]

        if np.random.random() > 0.5:
            # Flipping along the XZ plane
            point_cloud[:, 1] = -1 * point_cloud[:, 1]

        # Rotation along up-axis/Z-axis
        rot_angle_pre = np.random.choice([0, np.pi / 2, np.pi, np.pi / 2 * 3])
        rot_mat_pre = self.rotz(rot_angle_pre)
        point_cloud[:, 0:3] = np.dot(point_cloud[:, 0:3], np.transpose(rot_mat_pre))

        rot_angle = (np.random.random() * 2 * np.pi) - np.pi  # -180 ~ +180 degree
        rot_mat = self.rotz(rot_angle)
        point_cloud[:, 0:3] = np.dot(point_cloud[:, 0:3], np.transpose(rot_mat))

        return point_cloud

    def rotz(self, t):
        """Rotation about the z-axis."""
        c = np.cos(t)
        s = np.sin(t)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    @staticmethod
    def _load_yaml(filepath):
        with open(filepath) as f:
            file = yaml.safe_load(f)
        return file
