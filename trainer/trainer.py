import wandb
import math
import copy
import random
import warnings
import hashlib
import MinkowskiEngine as ME
import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader
from pytorch_lightning.utilities.warnings import PossibleUserWarning
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment

import utils.misc as utils
import datasets.datasets_info as datasets_info
from utils.utils import generate_wandb_objects3d, save_clicks_to_json, save_predictions
from utils.seg import mean_iou, mean_iou_validation, mean_iou_scene, cal_click_loss_weights, get_objects_iou, get_class_name, get_obj_ids_per_scan, get_things_stuff_miou
from utils.click_simulation import extend_clicks, get_simulated_clicks
from datasets.utils import VoxelizeCollate
from datasets.lidar_semantickitti import SemanticKittiDataset
from datasets.lidar_nuscenes import NuscenesDataset
from datasets.lidar_kitti360 import Kitti360Dataset
from datasets.lidar_s3dis import S3DISDataset
from datasets.lidar_s3dis_growsp import GrowSPPseudoS3DISDataset
from models import Interactive4D
from models.criterion import SetCriterion
from models.metrics.utils import IoU_at_numClicks, NumClicks_for_IoU, NumClicks_for_IoU_class, mIoU_per_class_metric, mIoU_metric, losses_metric


class ObjectSegmentation(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.config = config

        # Setup Model
        self.interactive4d = Interactive4D(
            num_heads=8,
            num_decoders=3,
            hidden_dim=128,
            dim_feedforward=1024,
            shared_decoder=False,
            num_bg_queries=10,
            dropout=0.0,
            pre_norm=False,
            aux=True,
            voxel_size=config.data.dataloader.voxel_size,
            sample_sizes=[4000, 8000, 16000, 32000],
            sweep_size=self.config.data.datasets.sweep,
            text_encoder_backend=config.text_encoder.get("backend", "hash_ngram"),
            text_encoder_model_name_or_path=config.text_encoder.get("model_name_or_path", None),
            text_encoder_aligned_projection_path=config.text_encoder.get(
                "aligned_projection_path", None
            ),
            freeze_text_encoder=config.text_encoder.get("freeze", False),
            text_encoder_vocab_size=config.text_encoder.get("vocab_size", 8192),
            text_encoder_dim=config.text_encoder.get("embedding_dim", 256),
            backbone_type=config.model.get("backbone_type", "interactive4d_unet"),
            freeze_backbone=config.model.get("freeze_backbone", False),
            affinity_prior_scale=config.model.get("affinity_prior_scale", 0.0),
            affinity_prior_threshold=config.model.get("affinity_prior_threshold", 0.5),
            decoder_residual_scale=config.model.get("decoder_residual_scale", 1.0),
            clip_embedding_dim=config.model.get("clip_embedding_dim", 512),
            text_affinity_scale=config.model.get("text_affinity_scale", 0.0),
            text_affinity_threshold=config.model.get("text_affinity_threshold", 0.2),
            text_anchor_neighbors=config.model.get("text_anchor_neighbors", 16),
            box_seed_neighbors=config.model.get("box_seed_neighbors", 16),
            clip_prompt_templates=config.text_encoder.get("clip_prompt_templates", None),
        )

        self.dataset_type = self.config.general.dataset
        if self.config.general.dataset == "semantickitti":
            self.label_mapping = datasets_info.semantickitti_label_mapping
        elif self.config.general.dataset == "nuScenes_general":
            self.label_mapping = datasets_info.nuScenes_general_label_mapping
        elif self.config.general.dataset == "nuScenes_challenge":
            self.label_mapping = datasets_info.nuScenes_challenge_label_mapping
        elif self.config.general.dataset == "kitti360":
            self.label_mapping = datasets_info.label_name_mapping_kitti360
        elif self.config.general.dataset == "s3dis":
            self.label_mapping = datasets_info.s3dis_label_mapping
        else:
            raise ValueError(f"Unknown dataset type: {self.config.general.dataset}")

        # Setup Loss
        weight_dict = {
            "loss_bce": self.config.loss.bce_loss_coef,
            "loss_dice": self.config.loss.dice_loss_coef,
        }
        if self.config.loss.get("text_alignment_coef", 0.0) > 0:
            weight_dict["loss_text_alignment"] = self.config.loss.text_alignment_coef
        if self.config.loss.get("clip_distillation_coef", 0.0) > 0:
            weight_dict["loss_clip_distillation"] = self.config.loss.clip_distillation_coef
        if config.loss.aux:
            aux_weight_dict = {}
            for i in range(self.interactive4d.num_decoders):
                aux_weight_dict.update({k + f"_{i}": v for k, v in weight_dict.items() if k in {"loss_bce", "loss_dice"}})
            weight_dict.update(aux_weight_dict)
        self.criterion = SetCriterion(losses=["bce", "dice"], weight_dict=weight_dict)

        # adjust max_num_clicks to the max number of clicks
        self.config.general.max_num_clicks *= self.config.data.datasets.sweep
        self.config.general.max_clicks_per_obj *= self.config.data.datasets.sweep

        # adjust clicks of interest according to the max number of clicks
        self.clicks_of_interest = list(range(1, self.config.general.max_num_clicks + 1))

        # Setup clicking strategies
        self.rank_error_strategy = config.general.rank_error_strategy
        self.initial_clicking_strategy = config.general.initial_clicking_strategy
        self.refinement_clicking_strategy = config.general.refinement_clicking_strategy
        self.parallel_prompt_rounds = config.get("evaluation", {}).get("parallel_prompt_rounds", False)

        # Initiate the Training metrics
        self.log("mIoU_monitor", 0, sync_dist=True, logger=False)
        self.losses_metric = losses_metric()
        self.mIoU_metric = mIoU_metric()
        self.mIoU_per_class_metric = mIoU_per_class_metric(training=True, label_mapping=self.label_mapping)

        # Initiate the Validation metrics
        self.iou_at_numClicks = IoU_at_numClicks(num_clicks=self.clicks_of_interest)
        self.iou_at_numClicks_weighted = IoU_at_numClicks(num_clicks=self.clicks_of_interest)
        self.numClicks_for_IoU = NumClicks_for_IoU(iou_thresholds=self.config.general.iou_targets)
        self.numClicks_for_IoU_obj = NumClicks_for_IoU(iou_thresholds=self.config.general.iou_targets)
        # iou@K for each class
        self.iou_at_numClicks_class = {}
        for class_type in self.label_mapping.values():
            self.iou_at_numClicks_class[class_type] = IoU_at_numClicks(num_clicks=self.clicks_of_interest)
        self.numClicks_for_IoU_class = NumClicks_for_IoU_class(iou_thresholds=self.config.general.iou_targets, label_mapping=self.label_mapping)
        self.iou_tracking = {click_of_interest: {} for click_of_interest in self.clicks_of_interest}
        self.validation_metric_logger = utils.MetricLogger(delimiter="  ")

        semantic_classes = int(self.config.model.get("growsp_semantic_classes", 19))
        self.register_buffer("growsp_semantic_confusion", torch.zeros(semantic_classes, semantic_classes, dtype=torch.long))

        # Filter out the known warning messages
        warnings.filterwarnings("ignore", message=".*when logging on epoch level in distributed setting to accumulate the metric across devices.*", category=PossibleUserWarning)
        warnings.filterwarnings("ignore", message=".*but the value needs to be floating point.*")

        self.save_hyperparameters()
        self.initialize_growsp_backbone()
        self.initialize_from_checkpoint()
        self.configure_clip_distillation_only()

    def configure_clip_distillation_only(self):
        if not self.config.model.get("clip_distillation_only", False):
            return
        if self.config.loss.get("clip_distillation_coef", 0.0) <= 0:
            raise ValueError("clip_distillation_only requires a positive clip_distillation_coef")
        for parameter in self.interactive4d.parameters():
            parameter.requires_grad = False
        for parameter in self.interactive4d.point_clip_projection.parameters():
            parameter.requires_grad = True
        trainable = sum(
            parameter.numel()
            for parameter in self.interactive4d.parameters()
            if parameter.requires_grad
        )
        print(f"CLIP distillation-only training: trainable_parameters={trainable}")

    def initialize_growsp_backbone(self):
        ckpt_path = self.config.get("model", {}).get("growsp_backbone_ckpt", None)
        if not ckpt_path:
            return
        checkpoint = torch.load(ckpt_path, map_location="cpu")
        state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
        target_state = self.interactive4d.backbone.state_dict()
        load_state = {}
        adapted = []
        skipped = []
        for key, value in state_dict.items():
            clean_key = key
            for prefix in ("module.", "model.", "backbone."):
                if clean_key.startswith(prefix):
                    clean_key = clean_key[len(prefix):]
            if clean_key not in target_state:
                skipped.append(clean_key)
                continue
            target_value = target_state[clean_key]
            if value.shape == target_value.shape:
                load_state[clean_key] = value
            elif (
                self.config.get("model", {}).get("adapt_growsp_input", True)
                and clean_key == "conv0p1s1.kernel"
                and value.ndim == 3
                and target_value.ndim == 3
                and value.shape[0] == target_value.shape[0]
                and value.shape[2] == target_value.shape[2]
                and value.shape[1] >= target_value.shape[1]
                and target_value.shape[1] == 2
            ):
                adapted_value = torch.empty_like(target_value)
                adapted_value[:, 0, :] = value[:, :3, :].mean(dim=1)
                adapted_value[:, 1, :] = value[:, 3:, :].mean(dim=1)
                load_state[clean_key] = adapted_value
                adapted.append(clean_key)
            else:
                skipped.append(clean_key)
        missing, unexpected = self.interactive4d.backbone.load_state_dict(load_state, strict=False)
        if self.config.model.get("backbone_type") == "growsp_fpn18":
            if missing or skipped or unexpected or adapted:
                raise RuntimeError(
                    "GrowSP FPN18 checkpoint must load exactly: "
                    f"missing={missing}, skipped={skipped}, unexpected={unexpected}, adapted={adapted}"
                )
            if self.config.model.get("freeze_backbone", False):
                for parameter in self.interactive4d.backbone.parameters():
                    parameter.requires_grad = False
        print(
            f"Initialized Interactive4D backbone from GrowSP checkpoint {ckpt_path}: "
            f"loaded={len(load_state)}, adapted={adapted}, missing={len(missing)}, skipped={len(skipped)}, unexpected={len(unexpected)}"
        )
        self.initialize_growsp_classifier()

    def initialize_growsp_classifier(self):
        classifier_path = self.config.get("model", {}).get("growsp_classifier_ckpt", None)
        if not classifier_path:
            return
        checkpoint = torch.load(classifier_path, map_location="cpu")
        state_dict = (
            checkpoint["state_dict"]
            if isinstance(checkpoint, dict) and "state_dict" in checkpoint
            else checkpoint
        )
        primitive_centers = state_dict["weight"].float()
        semantic_classes = int(self.config.model.get("growsp_semantic_classes", 19))
        cluster_ids = KMeans(
            n_clusters=semantic_classes,
            n_init=10,
            random_state=0,
        ).fit_predict(primitive_centers.numpy())
        centroids = torch.stack(
            [
                primitive_centers[torch.from_numpy(cluster_ids == cluster_id)].mean(dim=0)
                for cluster_id in range(semantic_classes)
            ]
        )
        self.interactive4d.set_growsp_semantic_centroids(centroids)
        print(
            f"Initialized {semantic_classes} GrowSP semantic centroids from {classifier_path}"
        )

    def initialize_from_checkpoint(self):
        init_from_ckpt = self.config.general.get("init_from_ckpt", None)
        if not init_from_ckpt:
            return
        checkpoint = torch.load(init_from_ckpt, map_location="cpu")
        state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
        target_state = self.interactive4d.state_dict()
        interactive_state = {}
        skipped_keys = []
        preserve_growsp_backbone = self.config.model.get("backbone_type") == "growsp_fpn18"
        for key, value in state_dict.items():
            if not key.startswith("interactive4d."):
                continue
            clean_key = key.replace("interactive4d.", "", 1)
            if preserve_growsp_backbone and (
                clean_key.startswith("backbone.")
                or clean_key.startswith("lin_squeeze_head.")
            ):
                skipped_keys.append(clean_key)
                continue
            if clean_key not in target_state or target_state[clean_key].shape != value.shape:
                skipped_keys.append(clean_key)
                continue
            interactive_state[clean_key] = value
        missing_keys, unexpected_keys = self.interactive4d.load_state_dict(interactive_state, strict=False)
        ignored_missing = [
            key
            for key in missing_keys
            if key.startswith(("text_encoder", "backbone", "lin_squeeze_head"))
            or key == "text_null_embedding"
        ]
        relevant_missing = [key for key in missing_keys if key not in ignored_missing]
        unexpected_keys = [
            key
            for key in unexpected_keys
            if not (key.startswith("text_hash_embedding") or key.startswith("text_encoder"))
        ]
        if relevant_missing:
            print(f"Missing pretrained Interactive4D keys: {relevant_missing}")
        if unexpected_keys:
            print(f"Unexpected pretrained Interactive4D keys: {unexpected_keys}")
        print(
            f"Initialized {len(interactive_state)} compatible Interactive4D decoder weights "
            f"from {init_from_ckpt}; skipped={len(skipped_keys)}"
        )

    def setup(self, stage):
        if self.config.general.dataset == "s3dis" and self.config.general.get("supervision", "supervised") == "growsp_pseudo":
            self.train_dataset = GrowSPPseudoS3DISDataset(
                growsp_data_dir=self.config.data.datasets.growsp_data_dir,
                pseudo_label_dir=self.config.data.datasets.growsp_pseudo_label_dir,
                sweep=self.config.data.datasets.sweep,
                volume_augmentations_path=self.config.data.datasets.volume_augmentations_path,
                mode="train",
                center_coordinates=self.config.data.datasets.center_coordinates,
                validation_area=self.config.data.datasets.s3dis_validation_area,
                max_points_per_room=self.config.data.datasets.s3dis_max_points_per_room,
                growsp_voxel_size=self.config.data.datasets.get("growsp_voxel_size", 0.05),
                clip_bound=self.config.data.datasets.get("growsp_clip_bound", 4.0),
            )
        elif self.config.general.dataset == "s3dis":
            self.train_dataset = S3DISDataset(
                data_dir=self.config.data.datasets.s3dis_raw_dir,
                sweep=self.config.data.datasets.sweep,
                volume_augmentations_path=self.config.data.datasets.volume_augmentations_path,
                mode="train",
                center_coordinates=self.config.data.datasets.center_coordinates,
                window_overlap=self.config.data.datasets.window_overlap,
                validation_area=self.config.data.datasets.s3dis_validation_area,
                max_points_per_room=self.config.data.datasets.s3dis_max_points_per_room,
            )
        else:
            self.train_dataset = SemanticKittiDataset(
                data_dir=self.config.data.datasets.data_dir,
                sweep=self.config.data.datasets.sweep,
                volume_augmentations_path=self.config.data.datasets.volume_augmentations_path,
                mode="train",
                center_coordinates=self.config.data.datasets.center_coordinates,
                window_overlap=self.config.data.datasets.window_overlap,
                supervision=self.config.general.get("supervision", "supervised"),
                geometry_pseudo=self.config.data.datasets.get("geometry_pseudo", {}),
                frame_stride=self.config.data.datasets.get("train_frame_stride", 1),
                clip_object_feature_dir=self.config.data.datasets.get(
                    "clip_object_feature_dir", None
                ),
            )
        if self.config.general.dataset == "semantickitti":
            self.validation_dataset = SemanticKittiDataset(
                data_dir=self.config.data.datasets.data_dir,
                sweep=self.config.data.datasets.sweep,
                mode="validation",
                center_coordinates=self.config.data.datasets.center_coordinates,
                window_overlap=self.config.data.datasets.window_overlap,
                frame_stride=self.config.data.datasets.get("validation_frame_stride", 1),
            )
        elif "nuScenes" in self.config.general.dataset:
            self.validation_dataset = NuscenesDataset(
                data_dir=self.config.data.datasets.data_dir,
                mode="validation",
                sweep=self.config.data.datasets.sweep,
                center_coordinates=self.config.data.datasets.center_coordinates,
                dataset_type=self.config.general.dataset,
                window_overlap=self.config.data.datasets.window_overlap,
            )
        elif self.config.general.dataset == "kitti360":
            self.validation_dataset = Kitti360Dataset(
                data_dir=self.config.data.datasets.data_dir,
                mode="validation",
                sweep=self.config.data.datasets.sweep,
                center_coordinates=self.config.data.datasets.center_coordinates,
                window_overlap=self.config.data.datasets.window_overlap,
            )
        elif self.config.general.dataset == "s3dis":
            self.validation_dataset = S3DISDataset(
                data_dir=self.config.data.datasets.s3dis_raw_dir,
                mode="validation",
                sweep=self.config.data.datasets.sweep,
                center_coordinates=self.config.data.datasets.center_coordinates,
                window_overlap=self.config.data.datasets.window_overlap,
                validation_area=self.config.data.datasets.s3dis_validation_area,
                max_points_per_room=self.config.data.datasets.s3dis_max_points_per_room,
            )
        else:
            raise ValueError(f"Unknown dataset type: {self.config.general.dataset}")

    def train_dataloader(self):
        effective_batch_size = self.config.data.dataloader.batch_size * self.config.trainer.num_devices * self.config.trainer.num_nodes
        print(f"num devices (self.trainer.num_devices): {self.trainer.num_devices}")
        print(f"train_dataloader - batch_size: {self.config.data.dataloader.batch_size}, effective_batch_size: {effective_batch_size}, num_workers: {self.config.data.dataloader.num_workers}")
        c_fn = VoxelizeCollate(mode="train", voxel_size=self.config.data.dataloader.voxel_size, sweep_size=self.config.data.datasets.sweep)
        return DataLoader(self.train_dataset, shuffle=True, pin_memory=self.config.data.dataloader.pin_memory, num_workers=self.config.data.dataloader.num_workers, batch_size=self.config.data.dataloader.batch_size, collate_fn=c_fn)

    def val_dataloader(self):
        effective_batch_size = self.config.data.dataloader.test_batch_size * self.config.trainer.num_devices * self.config.trainer.num_nodes
        print(f"val_dataloader - batch_size: {self.config.data.dataloader.test_batch_size}, effective_batch_size: {effective_batch_size}, num_workers: {self.config.data.dataloader.num_workers}")
        c_fn = VoxelizeCollate(mode="validation", voxel_size=self.config.data.dataloader.voxel_size, sweep_size=self.config.data.datasets.sweep)
        return DataLoader(self.validation_dataset, shuffle=False, pin_memory=self.config.data.dataloader.pin_memory, num_workers=self.config.data.dataloader.num_workers, batch_size=self.config.data.dataloader.test_batch_size, collate_fn=c_fn)

    def configure_optimizers(self):
        # Optimizer: Adjust the learning rate based on the number of GPUs
        self.config.optimizer.lr = self.config.optimizer.lr * self.config.trainer.num_nodes
        trainable_parameters = [parameter for parameter in self.parameters() if parameter.requires_grad]
        optimizer = AdamW(params=trainable_parameters, lr=self.config.optimizer.lr)
        # Scehduler:
        steps_per_epoch = math.ceil(len(self.train_dataloader()) / (self.config.trainer.num_devices * self.config.trainer.num_nodes))
        print(f"optimizer_lr: {self.config.optimizer.lr}, scheduler_steps_per_epoch:{steps_per_epoch}")
        lr_scheduler = OneCycleLR(max_lr=self.config.optimizer.lr, epochs=self.config.trainer.max_epochs, steps_per_epoch=steps_per_epoch, optimizer=optimizer)
        scheduler_config = {"scheduler": lr_scheduler, "interval": "step"}

        return [optimizer], [scheduler_config]

    def training_step(self, batch, batch_idx):
        data, target = batch

        coords = data["coordinates"]
        raw_coords = data["raw_coordinates"]
        feats = data["features"]
        labels = target["labels"]
        click_idx = data["click_idx"]
        obj2label = [mapping[0] for mapping in target["obj2labels"]]
        batch_indicators = coords[:, 0]
        batch_size = batch_indicators.max() + 1
        clip_object_features = self.remap_clip_object_features(
            labels,
            click_idx,
            target.get("clip_object_features"),
        )

        self.log("scene_size/number_of_points_training", data["number_of_points"], on_step=True)
        self.log("scene_size/number_of_voxels_training", data["number_of_voxels"], prog_bar=True, on_step=True)

        # Check if there is more than just the background in the scene (after quantization)
        click_idx, obj2label, labels, _ = self.verify_labels_post_quantization(
            labels, click_idx, obj2label, batch_size
        )
        for idx in range(batch_size):
            if len(labels[idx].unique()) < 2:
                # If there is only the background in the scene, skip the scene
                print("after quantization, only background in the scene")
                print(f"From Rank: {self.global_rank}, The corrupted scene is: '{data['scene_names'][idx]}'!")
                return None

        geometry_labels = [sample_labels.clone() for sample_labels in labels]
        data = ME.SparseTensor(coordinates=coords, features=feats, device=self.device)
        pcd_features, aux, coordinates, pos_encodings_pcd = self.interactive4d.forward_backbone(data, raw_coordinates=raw_coords)

        if self.config.model.get("clip_distillation_only", False):
            clip_loss = self.clip_distillation_loss(
                pcd_features,
                geometry_labels,
                clip_object_features,
            )
            if clip_loss is None:
                return None
            weighted_clip_loss = (
                float(self.config.loss.clip_distillation_coef) * clip_loss
            )
            self.log(
                "trainer/loss_clip_distillation",
                clip_loss,
                on_step=True,
                on_epoch=True,
                batch_size=int(batch_size),
            )
            self.log(
                "trainer/loss",
                weighted_clip_loss,
                prog_bar=True,
                on_step=True,
                on_epoch=True,
                batch_size=int(batch_size),
            )
            return weighted_clip_loss

        semantic_predictions = self.interactive4d.predict_growsp_semantics(pcd_features)
        if (
            semantic_predictions is not None
            and self.config.general.get("supervision") == "geometry_pseudo"
            and self.config.interactions.get("refine_pseudo_with_growsp", False)
        ):
            labels, click_idx, obj2label = self.refine_geometry_pseudo_with_growsp(
                labels,
                semantic_predictions,
            )

        if (
            self.config.general.get("supervision") == "geometry_pseudo"
            and self.config.interactions.get("fast_pseudo_prompt_sampling", False)
        ):
            click_idx, click_time_idx = self.sample_pseudo_clicks(
                labels,
                raw_coords,
                batch_indicators,
            )
        else:
            click_time_idx = copy.deepcopy(click_idx)
            click_idx, click_time_idx = self.pre_interactive_sampling(
                pcd_features=pcd_features,
                aux=aux,
                coordinates=coordinates,
                raw_coords=raw_coords,
                batch_indicators=batch_indicators,
                pos_encodings_pcd=pos_encodings_pcd,
                labels=labels,
                click_idx=click_idx,
                click_time_idx=click_time_idx,
                scan_numbers=data.F[:, 0],
                rank_strategy=self.rank_error_strategy,
                initial_strategy=self.initial_clicking_strategy,
                refinement_strategy=self.refinement_clicking_strategy,
            )
        self.interactive4d.train()

        #########  2. real forward pass  #########
        interactions = self.build_interactions(batch_indicators, raw_coords, labels, click_idx, click_time_idx, obj2label)
        outputs = self.interactive4d.forward_mask(pcd_features, aux, coordinates, pos_encodings_pcd, click_idx=click_idx, click_time_idx=click_time_idx, scan_numbers=data.F[:, 0], interactions=interactions)

        ######### 3. loss back propagation #########
        click_weights = cal_click_loss_weights(batch_indicators, raw_coords, torch.cat(labels), click_idx, self.config.loss.w_min, self.config.loss.w_max, self.config.loss.delta)
        loss_dict = self.criterion(outputs, labels, obj2label, click_weights)
        text_alignment_loss = self.text_alignment_loss(outputs["backbone_features"], labels, obj2label)
        if text_alignment_loss is not None:
            loss_dict["loss_text_alignment"] = text_alignment_loss
        clip_distillation_loss = self.clip_distillation_loss(
            outputs["backbone_features"],
            geometry_labels,
            clip_object_features,
        )
        if clip_distillation_loss is not None:
            loss_dict["loss_clip_distillation"] = clip_distillation_loss
        weight_dict = self.criterion.weight_dict
        losses = sum(loss_dict[k] * weight_dict[k] for k in loss_dict.keys() if k in weight_dict)

        loss_dict_reduced = utils.reduce_dict(loss_dict)
        loss_dict_reduced_scaled = {k: v * weight_dict[k] for k, v in loss_dict_reduced.items() if k in weight_dict}
        losses_reduced_scaled = sum(loss_dict_reduced_scaled.values())
        for loss_name, loss_value in loss_dict_reduced.items():
            self.log(
                f"trainer/{loss_name}",
                loss_value,
                on_step=True,
                on_epoch=True,
                batch_size=int(batch_size),
            )

        loss_value = losses_reduced_scaled.item()
        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict_reduced)
            exit(1)

        with torch.no_grad():
            pred_logits = outputs["pred_masks"]
            pred = [p.argmax(-1) for p in pred_logits]
            general_miou, label_miou_dict = mean_iou(pred, labels, obj2label, self.dataset_type)
            label_miou_dict = {"trainer/" + k: v for k, v in label_miou_dict.items()}

        self.log("trainer/loss", losses, prog_bar=True, on_step=True)
        self.log("trainer/mIoU", general_miou, prog_bar=True, on_step=True)
        self.losses_metric.update(losses)
        self.mIoU_metric.update(general_miou)
        self.mIoU_per_class_metric.update(label_miou_dict)

        return losses

    def on_train_epoch_end(self):
        if self.config.model.get("clip_distillation_only", False):
            return
        miou_epoch = self.mIoU_metric.compute()
        miou_per_class_epoch = self.mIoU_per_class_metric.compute()
        losses_epoch = self.losses_metric.compute()
        print(f"End Epoch mIoU: {miou_epoch},  loss: {losses_epoch}, class_mIoU: {miou_per_class_epoch}", flush=True)

        self.log_dict(miou_per_class_epoch)
        self.log("mIoU_epoch", miou_epoch)
        self.log("loss_epoch", losses_epoch)

        self.mIoU_metric.reset()
        self.mIoU_per_class_metric.reset()
        self.losses_metric.reset()

    def on_train_batch_end(self, outputs, batch, batch_idx):
        interval = int(self.config.trainer.get("cuda_empty_cache_interval", 0))
        if (
            interval > 0
            and torch.cuda.is_available()
            and (batch_idx + 1) % interval == 0
        ):
            torch.cuda.empty_cache()

    def validation_step(self, batch, batch_idx):
        data, target = batch
        scene_names, coords, raw_coords, full_raw_coords, feats = data["scene_names"], data["coordinates"], data["raw_coordinates"], data["full_coordinates"], data["features"]
        labels, labels_full = target["labels"], [torch.from_numpy(l).to(coords) for l in target["labels_full"]]
        num_points_split = data["num_points"]
        click_idx = data["click_idx"]
        inverse_maps = target["inverse_maps"]
        unique_maps = target["unique_maps"]
        batch_indicators, batch_size = coords[:, 0], coords[:, 0].max() + 1

        cache_interval = int(
            self.config.get("evaluation", {}).get(
                "cuda_empty_cache_interval",
                0,
            )
        )
        if (
            cache_interval > 0
            and batch_idx % cache_interval == 0
            and torch.cuda.is_available()
        ):
            torch.cuda.empty_cache()

        self.log("scene_size/number_of_points_validation", float(data["number_of_points"]), on_step=True, batch_size=batch_size)
        self.log("scene_size/number_of_voxels_validation", float(data["number_of_voxels"]), prog_bar=True, on_step=True, batch_size=batch_size)

        error_cluster_dict = {}

        obj2label = [mapping[0] for mapping in target["obj2labels"]]
        current_num_clicks = 0

        # Remove objects which are not in the scene (due to quantization)
        click_idx, obj2label, labels, labels_full = self.verify_labels_post_quantization(
            labels,
            click_idx,
            obj2label,
            batch_size,
            labels_full=labels_full,
        )
        num_obj = [sum(key != "0" for key in sample_clicks) for sample_clicks in click_idx]
        click_time_idx = copy.deepcopy(click_idx)

        # Check if there is more than just the background in the scene
        for idx in range(batch_size):
            if len(labels[idx].unique()) < 2:
                # If there is only the background in the scene, skip the scene
                print(
                    f"EARLY RETURN: after quantization, only background in the scene. Rank: {self.global_rank}, batch_idx: {batch_idx}",
                    flush=True,
                )
                return

        ###### interactive evaluation ######
        data = ME.SparseTensor(coordinates=coords, features=feats, device=self.device)
        pcd_features, aux, coordinates, pos_encodings_pcd = self.interactive4d.forward_backbone(data, raw_coordinates=raw_coords)
        self.update_growsp_semantic_confusion(pcd_features, labels, obj2label)

        iou_targets = self.config.general.iou_targets
        if iou_targets[-1] != 9999:
            iou_targets.append(9999)  # serving as a stop condition
        max_num_clicks = num_obj[0] * self.config.general.max_num_clicks
        next_iou_target_indices = {idx: 0 for idx in range(batch_size)}

        obj_ids_per_scan = get_obj_ids_per_scan(labels_full, num_points_split)
        next_iou_target_indices_obj = {}
        considered_clicks_per_obj = {}
        for idx in range(batch_size):
            next_iou_target_indices_obj[idx] = {}
            considered_clicks_per_obj[idx] = {}
            for obj_id in click_idx[idx].keys():
                considered_clicks_per_obj[idx][obj_id] = {}
                for threshold in iou_targets:
                    considered_clicks_per_obj[idx][obj_id][threshold] = 0
            for sweep_number in range(self.config.data.datasets.sweep):
                next_iou_target_indices_obj[idx][sweep_number] = {}
                for obj_id in obj_ids_per_scan[idx][sweep_number]:
                    obj_id_str = str(obj_id)
                    if obj_id_str == "0":
                        continue
                    next_iou_target_indices_obj[idx][sweep_number][obj_id_str] = 0

        loss_dict = None  # Initialize loss_dict to None to aggregate losses over click simulation iterations

        while current_num_clicks <= max_num_clicks:
            if current_num_clicks == 0:
                pred = [torch.zeros(l.shape).to(coords) for l in labels]
            else:
                interactions = self.build_interactions(batch_indicators, raw_coords, labels, click_idx, click_time_idx, obj2label)
                outputs = self.interactive4d.forward_mask(pcd_features, aux, coordinates, pos_encodings_pcd, click_idx=click_idx, click_time_idx=click_time_idx, scan_numbers=data.F[:, 0], interactions=interactions)
                pred_logits = outputs["pred_masks"]
                pred = [p.argmax(-1) for p in pred_logits]

            if current_num_clicks != 0:
                if loss_dict is None:
                    click_weights = cal_click_loss_weights(
                        batch_indicators,
                        raw_coords,
                        torch.cat(labels),
                        click_idx,
                        self.config.loss.w_min,
                        self.config.loss.w_max,
                        self.config.loss.delta,
                    )
                    loss_dict = self.criterion(
                        outputs, labels, obj2label, click_weights
                    )
                    loss_dict["iteration_num"] = 1

                else:
                    loss_dict_agg = self.criterion(
                        outputs, labels, obj2label, click_weights
                    )
                    for key in loss_dict:
                        if key == "iteration_num":
                            loss_dict[key] += 1
                        else:
                            loss_dict[key] += loss_dict_agg[key]
                            
            updated_pred = []

            for idx in range(batch_size):
                sample_mask = batch_indicators == idx
                sample_pred = pred[idx]

                if current_num_clicks != 0:
                    # update prediction with sparse gt
                    for obj_id, cids in click_idx[idx].items():
                        sample_pred[cids] = int(obj_id)
                    updated_pred.append(sample_pred)

                sample_labels = labels[idx]
                sample_raw_coords = raw_coords[sample_mask]
                sample_pred_full = sample_pred[inverse_maps[idx]]
                sample_labels_full = labels_full[idx]

                ##################################################################
                #################  Split the superimposed scans  #################
                ##################################################################
                start_index = 0
                assert sum(num_points_split[idx]) == len(sample_labels_full)
                for sweep_number, split_size in enumerate(num_points_split[idx]):
                    end_index = start_index + split_size
                    assert (end_index - start_index) == split_size
                    scan_sample_labels_full = sample_labels_full[start_index:end_index]
                    scan_sample_pred_full = sample_pred_full[start_index:end_index]

                    # mean_iou_scene here is calculated for the entire scene (with all the points! not just the ones responsible for the quantized values)
                    sample_iou, per_obj_iou = mean_iou_scene(scan_sample_pred_full, scan_sample_labels_full)
                    self.log(f"validation/full_mIoU_sweep_{sweep_number}", sample_iou, on_step=True, on_epoch=True, batch_size=batch_size, prog_bar=True)

                    # Logging IoU@1, IoU@2, IoU@3, IoU@4, IoU@5
                    # And logging tracking_IoU@XX
                    average_clicks_per_obj = current_num_clicks / num_obj[idx]
                    if average_clicks_per_obj in self.clicks_of_interest:
                        # save the predictions into a file in the same format as the labels for pq / lstq metric calculation
                        if self.config.logging.save_predictions:
                            save_predictions(scan_sample_pred_full, obj2label[idx], scene_names[idx], sweep_number, int(average_clicks_per_obj), self.config.general.prediction_dir, self.config.general.dataset)
                            if sweep_number == 0:
                                # save the clicks into a json file
                                current_scan_id = scene_names[idx][sweep_number].split("/")[-1].split(".")[0]
                                save_clicks_to_json(int(average_clicks_per_obj), click_idx[idx], click_time_idx[idx], unique_maps[idx], current_scan_id, self.config.data.datasets.sweep, self.config.general.prediction_dir)

                        self.iou_at_numClicks.update(iou=sample_iou.item(), noc=average_clicks_per_obj)
                        for obj_id in click_idx[idx].keys():
                            if obj_id == "0" or int(obj_id) not in per_obj_iou:
                                continue
                            self.iou_at_numClicks_weighted.update(iou=sample_iou.item(), noc=average_clicks_per_obj)
                            class_type = get_class_name(self.config.general.dataset, obj2label, idx, str(obj_id), self.label_mapping)
                            # iou_tensor = torch.tensor(per_obj_iou[int(obj_id)], dtype=torch.float32, device=self.device)
                            # average_clicks_per_obj_tensor = torch.tensor(average_clicks_per_obj, dtype=torch.float32, device=self.device)
                            self.iou_at_numClicks_class[class_type].update(iou=per_obj_iou[int(obj_id)], noc=average_clicks_per_obj)
                            current_panoptic_label = obj2label[idx][obj_id]
                            self.iou_tracking[int(average_clicks_per_obj)][current_panoptic_label] = per_obj_iou[int(obj_id)]

                    # Logging NoC@ , NoC@65, NoC@80, NoC@85, NoC@90
                    if iou_targets[next_iou_target_indices[idx]] < sample_iou:
                        while iou_targets[next_iou_target_indices[idx]] < sample_iou:
                            self.numClicks_for_IoU.update(iou=iou_targets[next_iou_target_indices[idx]], noc=average_clicks_per_obj)
                            next_iou_target_indices[idx] += 1
                            if next_iou_target_indices[idx] == len(iou_targets) - 1:
                                break

                    # Logging NoC_obj@50, NoC_obj@65, NoC_obj@80, NoC_obj@85, NoC_obj@90
                    for obj_id in click_idx[idx].keys():
                        if obj_id == "0" or int(obj_id) not in per_obj_iou:
                            continue
                        current_obj_click_count = len(click_idx[idx][obj_id])
                        if iou_targets[next_iou_target_indices_obj[idx][sweep_number][obj_id]] < per_obj_iou[int(obj_id)]:
                            while iou_targets[next_iou_target_indices_obj[idx][sweep_number][obj_id]] < per_obj_iou[int(obj_id)]:
                                current_threshold = iou_targets[next_iou_target_indices_obj[idx][sweep_number][obj_id]]
                                effective_clicks_per_obj = current_obj_click_count - considered_clicks_per_obj[idx][obj_id][current_threshold]
                                required_noc = min(effective_clicks_per_obj, self.config.general.max_num_clicks)
                                self.numClicks_for_IoU_obj.update(iou=iou_targets[next_iou_target_indices_obj[idx][sweep_number][obj_id]], noc=required_noc)
                                class_type = get_class_name(self.config.general.dataset, obj2label, idx, obj_id, self.label_mapping)
                                self.numClicks_for_IoU_class.update(iou=iou_targets[next_iou_target_indices_obj[idx][sweep_number][obj_id]], noc=required_noc, class_type=class_type)
                                next_iou_target_indices_obj[idx][sweep_number][obj_id] += 1
                                considered_clicks_per_obj[idx][obj_id][current_threshold] = current_obj_click_count
                                if next_iou_target_indices_obj[idx][sweep_number][obj_id] == len(iou_targets) - 1:
                                    break

                    start_index = end_index

                ##################################################################
                ############### continue in the superimposed setup  ##############
                ##################################################################

                if updated_pred == []:
                    objects_info = get_objects_iou(pred, labels)
                else:
                    objects_info = get_objects_iou(updated_pred, labels)

                if average_clicks_per_obj < 10:
                    new_clicks, new_clicks_num, new_click_pos, new_click_time, error_cluster_dict = get_simulated_clicks(
                        sample_pred,
                        sample_labels,
                        sample_raw_coords,
                        current_num_clicks,
                        objects_info=objects_info[idx],
                        current_click_idx=click_idx[idx],
                        training=self.parallel_prompt_rounds,
                        error_cluster_dict=error_cluster_dict,
                        max_clicks_per_obj=self.config.general.max_clicks_per_obj,
                        rank_strategy=self.rank_error_strategy,
                        initial_strategy=self.initial_clicking_strategy,
                        refinement_strategy=self.refinement_clicking_strategy,
                    )
                else:
                    # To speed up evaluation, after the 10 click per object we sample multiple clicks and no longer one by one
                    new_clicks, new_clicks_num, new_click_pos, new_click_time, error_cluster_dict = get_simulated_clicks(
                        sample_pred,
                        sample_labels,
                        sample_raw_coords,
                        current_num_clicks,
                        objects_info=objects_info[idx],
                        current_click_idx=click_idx[idx],
                        training=True,
                        error_cluster_dict=error_cluster_dict,
                        max_clicks_per_obj=self.config.general.max_clicks_per_obj,
                        rank_strategy=self.rank_error_strategy,
                        initial_strategy=self.initial_clicking_strategy,
                        refinement_strategy=self.refinement_clicking_strategy,
                    )

                ### add new clicks ###
                if new_clicks is not None:
                    click_idx[idx], click_time_idx[idx] = extend_clicks(click_idx[idx], click_time_idx[idx], new_clicks, new_click_time)

            if current_num_clicks != 0:
                # mean_iou here is calculated just with the points responsible for the quantized values!
                # the full_iou which is calculated for all points was calculated for the individual scans
                general_miou, label_miou_dict, objects_info = mean_iou_validation(updated_pred, labels, obj2label, self.label_mapping, self.dataset_type)

                label_miou_dict = {"validation/" + k: v for k, v in label_miou_dict.items()}
                self.log("validation/quantized_mIoU", general_miou, on_step=True, on_epoch=True, batch_size=batch_size, prog_bar=True)
                self.validation_metric_logger.update(mIoU_quantized=general_miou)

            if self.parallel_prompt_rounds or current_num_clicks == 0 or average_clicks_per_obj >= 10:
                new_clicks_num = num_obj[idx]
            else:
                new_clicks_num = 1
            current_num_clicks += new_clicks_num

        if loss_dict is not None and "iteration_num" in loss_dict:
            # Extract iteration_num before reducing
            iteration_num = loss_dict["iteration_num"]
            
            # Create a copy without iteration_num for reduction
            loss_dict_for_reduction = {k: v for k, v in loss_dict.items() if k != "iteration_num"}
            
            # Average the losses by iteration_num
            for key in loss_dict_for_reduction:
                loss_dict_for_reduction[key] = loss_dict_for_reduction[key] / iteration_num
            
            weight_dict = self.criterion.weight_dict
            loss_dict_reduced = utils.reduce_dict(loss_dict_for_reduction)
            loss_dict_reduced_scaled = {
                k: v * weight_dict[k]
                for k, v in loss_dict_reduced.items()
                if k in weight_dict
            }
            loss_dict_reduced_unscaled = {
                f"{k}_unscaled": v for k, v in loss_dict_reduced.items()
            }
            
            self.validation_metric_logger.update(
                loss=sum(loss_dict_reduced_scaled.values()),
                **loss_dict_reduced_scaled,
                **loss_dict_reduced_unscaled,
            )
            # print(f"Rank {self.global_rank} after updating loss", flush=True)
        else:
            print(
                f"Rank {self.global_rank} skipping loss averaging - no iteration_num tracked", flush=True
            )

        pred = 0

        # Update NoC@target for all the targets that have not been reached
        for idx in range(batch_size):
            while next_iou_target_indices[idx] != len(iou_targets) - 1:
                self.numClicks_for_IoU.update(iou=iou_targets[next_iou_target_indices[idx]], noc=self.config.general.max_num_clicks)
                next_iou_target_indices[idx] += 1

        # Update NoC_obj@target for all the targets that have not been reached
        for idx in range(batch_size):
            start_index = 0
            for sweep_number, split_size in enumerate(num_points_split[idx]):
                end_index = start_index + split_size
                scan_sample_labels_full = sample_labels_full[start_index:end_index]
                scan_sample_pred_full = sample_pred_full[start_index:end_index]
                for obj_id in click_idx[idx].keys():
                    if obj_id == "0" or int(obj_id) not in obj_ids_per_scan[idx][sweep_number]:
                        continue
                    while next_iou_target_indices_obj[idx][sweep_number][obj_id] != len(iou_targets) - 1:
                        self.numClicks_for_IoU_obj.update(iou=iou_targets[next_iou_target_indices_obj[idx][sweep_number][obj_id]], noc=self.config.general.max_num_clicks)
                        class_type = get_class_name(self.config.general.dataset, obj2label, idx, obj_id, self.label_mapping)
                        self.numClicks_for_IoU_class.update(iou=iou_targets[next_iou_target_indices_obj[idx][sweep_number][obj_id]], noc=self.config.general.max_num_clicks, class_type=class_type)
                        next_iou_target_indices_obj[idx][sweep_number][obj_id] += 1
                start_index = end_index

        # logging visualization into wandb
        if (
            self.global_rank == 0
            and self.config.logging.get("use_wandb", True)
            and self.config.logging.visualization_frequency is not None
            and batch_idx % self.config.logging.visualization_frequency == 0
        ):
            # choose a random scene to visualize from the batch
            chosen_scene_idx = random.randint(0, batch_size - 1)
            scene_name = scene_names[chosen_scene_idx][0]
            scene_name = scene_name.split("/")[-1].split(".")[0]
            sample_raw_coords_full = full_raw_coords[chosen_scene_idx]
            sample_mask = batch_indicators == chosen_scene_idx
            sample_raw_coords = raw_coords[sample_mask]
            sample_pred = updated_pred[chosen_scene_idx]
            sample_labels = labels[chosen_scene_idx]
            sample_click_idx = click_idx[chosen_scene_idx]

            gt_scene, gt_full_scene, pred_scene, pred_full_scene = generate_wandb_objects3d(sample_raw_coords, sample_raw_coords_full, sample_labels, sample_labels_full, sample_pred, sample_pred_full, sample_click_idx, objects_info)
            wandb.log({f"point_scene/ground_truth_ quantized_{scene_name}": gt_scene})
            wandb.log({f"point_scene/ground_truth_full_{scene_name}": gt_full_scene})
            wandb.log({f"point_scene/prediction_{scene_name}_full_sample_iou_{sample_iou:.2f}": pred_full_scene})
            wandb.log({f"point_scene/prediction_{scene_name}_quantized_iou_{general_miou:.2f}": pred_scene})

    def update_growsp_semantic_confusion(self, pcd_features, labels, obj2label):
        semantic_predictions = self.interactive4d.predict_growsp_semantics(pcd_features)
        if semantic_predictions is None:
            return
        semantic_classes = self.growsp_semantic_confusion.shape[0]
        for sample_labels, sample_predictions, sample_obj2label in zip(
            labels,
            semantic_predictions,
            obj2label,
        ):
            semantic_targets = torch.full_like(sample_labels, -1)
            for obj_id, panoptic_label in sample_obj2label.items():
                semantic_id = (int(panoptic_label) & 0xFFFF) - 1
                if 0 <= semantic_id < semantic_classes:
                    semantic_targets[sample_labels == int(obj_id)] = semantic_id
            valid = semantic_targets >= 0
            if not valid.any():
                continue
            bins = semantic_classes * semantic_targets[valid].long() + sample_predictions[valid].long()
            self.growsp_semantic_confusion += torch.bincount(
                bins,
                minlength=semantic_classes * semantic_classes,
            ).reshape(semantic_classes, semantic_classes)

    def log_growsp_semantic_metrics(self):
        confusion = self.growsp_semantic_confusion.clone()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(confusion)
        self.growsp_semantic_confusion.zero_()
        if confusion.sum() == 0:
            return

        confusion_float = confusion.float()
        cost = confusion_float.max() - confusion_float
        _, matched_columns = linear_sum_assignment(cost.cpu().numpy())
        matched = confusion_float[:, torch.as_tensor(matched_columns, device=confusion.device)]
        true_positive = matched.diag()
        false_positive = matched.sum(dim=0) - true_positive
        false_negative = matched.sum(dim=1) - true_positive
        class_iou = true_positive / (true_positive + false_positive + false_negative).clamp_min(1)
        mean_iou = class_iou.mean()
        overall_accuracy = true_positive.sum() / matched.sum().clamp_min(1)
        self.log(
            "validation/backbone_semantic_mIoU",
            mean_iou,
            prog_bar=True,
            sync_dist=False,
        )
        self.log(
            "validation/backbone_semantic_oAcc",
            overall_accuracy,
            sync_dist=False,
        )

    def on_validation_epoch_end(self):
        self.log_growsp_semantic_metrics()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()
        if self.global_rank == 0:
            print("\n")
            print("--------- Evaluating Validation Performance  -----------")
        warnings.filterwarnings("ignore", message="The ``compute`` method of metric NumClicks_for_IoU was called before the ``update`` method", category=UserWarning)
        print(f"global_rank {self.global_rank} reached on_validation_epoch_end", flush=True)
        results_dict = {}
        results_dict["mIoU_quantized"] = self.validation_metric_logger.meters["mIoU_quantized"].global_avg
        # Evaluate the NoC@IoU Metric
        metrics_dictionary, iou_thresholds = self.numClicks_for_IoU.compute()
        metrics_dictionary_obj, iou_thresholds_obj = self.numClicks_for_IoU_obj.compute()
        metrics_dictionary_class, iou_thresholds_class = self.numClicks_for_IoU_class.compute()
        for iou in iou_thresholds:
            noc = metrics_dictionary[iou]["noc"]
            count = metrics_dictionary[iou]["count"]
            results_dict[f"scenes_reached_{iou}_iou"] = count.item()
            if count == 0:
                results_dict[f"NoC@{iou}"] = 0  # or return a default value or raise an error
            else:
                results_dict[f"NoC@{iou}"] = (noc / count).item()

        for iou in iou_thresholds_obj:
            noc = metrics_dictionary_obj[iou]["noc"]
            count = metrics_dictionary_obj[iou]["count"]
            results_dict[f"scenes_reached_{iou}_iou"] = count.item()
            if count == 0:
                results_dict[f"NoC_obj@{iou}"] = 0  # or return a default value or raise an error
            else:
                results_dict[f"NoC_obj@{iou}"] = (noc / count).item()

        class_noc = {}
        for iou in iou_thresholds_class:
            for class_type in self.label_mapping.values():
                noc = metrics_dictionary_class[class_type][iou]["noc"]
                count = metrics_dictionary_class[class_type][iou]["count"]
                if count == 0:
                    tmp = 0
                else:
                    tmp = (noc / count).item()
                class_noc[f"validation/noc_class/NoC_{class_type}@{iou}"] = tmp

        # Evaluate the IoU@NoC Metric
        metrics_dictionary, evaluated_num_clicks = self.iou_at_numClicks.compute()
        metrics_dictionary_weighted, evaluated_num_clicks_weighted = self.iou_at_numClicks_weighted.compute()
        for noc in evaluated_num_clicks:
            iou = metrics_dictionary[noc]["iou"]
            count = metrics_dictionary[noc]["count"]
            iou_weighted = metrics_dictionary_weighted[noc]["iou"]
            count_weighted = metrics_dictionary_weighted[noc]["count"]
            if count == 0:
                results_dict[f"IoU@{noc}"] = 0  # or return a default value or raise an error
            else:
                results_dict[f"IoU@{noc}"] = (iou / count).item()
            if count_weighted == 0:
                results_dict[f"IoU_weighted@{noc}"] = 0  # or return a default value or raise an error
            else:
                results_dict[f"IoU_weighted@{noc}"] = (iou_weighted / count_weighted).item()

        # evaluate the IoU@NoC per class
        class_IoU_weighted_results = {}
        class_IoU_weighted_results_extended = {}
        for class_type in self.label_mapping.values():
            class_IoU_weighted_results_extended[class_type] = {}
            self.iou_at_numClicks_class[class_type].to(self.device)
            metrics_dictionary, evaluated_num_clicks = self.iou_at_numClicks_class[class_type].compute()
            for noc in evaluated_num_clicks:
                iou = metrics_dictionary[noc]["iou"]
                count = metrics_dictionary[noc]["count"]
                if count == 0:
                    class_IoU_weighted_results[f"IoU_{class_type}@{noc}"] = -1  # or return a default value or raise an error
                    class_IoU_weighted_results_extended[class_type][f"IoU@{noc}"] = None
                    # print(f"The count is 0 for the class type: {class_type}")
                else:
                    class_IoU_weighted_results[f"validation/IoU_per_class/IoU_{class_type}@{noc}"] = (iou / count).item()
                    class_IoU_weighted_results_extended[class_type][f"IoU@{noc}"] = (iou / count).item()

        classwise_mIoU_score = get_things_stuff_miou(self.dataset_type, class_IoU_weighted_results_extended, self.label_mapping, self.clicks_of_interest)

        # print(class_IoU_weighted_results)
        # print("\n")
        # print(results_dict)
        self.log_dict(class_IoU_weighted_results)
        self.log_dict(classwise_mIoU_score)

        stats = {k: meter.global_avg for k, meter in self.validation_metric_logger.meters.items()}
        stats.update(results_dict)
        if "IoU@6" in stats.keys():
            self.log_dict(
                {
                    "validation/epoch": self.current_epoch,
                    "validation/loss_epoch": stats["loss"],
                    "validation/loss_bce_epoch": stats["loss_bce"],
                    "validation/loss_dice_epoch": stats["loss_dice"],
                    "validation/mIoU_quantized_epoch": stats["mIoU_quantized"],
                    "validation/Interactive_metrics/NoC_50_scene": stats["NoC@50"],
                    "validation/Interactive_metrics/NoC_obj_50_scene": stats["NoC_obj@50"],
                    "validation/Interactive_metrics/NoC_65_scene": stats["NoC@65"],
                    "validation/Interactive_metrics/NoC_obj_65_scene": stats["NoC_obj@65"],
                    "validation/Interactive_metrics/NoC_80_scene": stats["NoC@80"],
                    "validation/Interactive_metrics/NoC_obj_80_scene": stats["NoC_obj@80"],
                    "validation/Interactive_metrics/NoC_85_scene": stats["NoC@85"],
                    "validation/Interactive_metrics/NoC_obj@85": stats["NoC_obj@85"],
                    "validation/Interactive_metrics/NoC_90_Scene": stats["NoC@90"],
                    "validation/Interactive_metrics/NoC_obj_90_Scene": stats["NoC_obj@90"],
                    "validation/Interactive_metrics/IoU_1": stats["IoU@1"],
                    "validation/Interactive_metrics/IoU_2": stats["IoU@2"],
                    "validation/Interactive_metrics/IoU_3": stats["IoU@3"],
                    "validation/Interactive_metrics/IoU_4": stats["IoU@4"],
                    "validation/Interactive_metrics/IoU_5": stats["IoU@5"],
                    "validation/Interactive_metrics/IoU_6": stats["IoU@6"],
                    "validation/Interactive_metrics/IoU_7": stats["IoU@7"],
                    "validation/Interactive_metrics/IoU_8": stats["IoU@8"],
                    "validation/Interactive_metrics/IoU_9": stats["IoU@9"],
                    "validation/Interactive_metrics/IoU_10": stats["IoU@10"],
                }
            )
            # Initialize a dictionary to store the metrics
            metrics_to_log_iou_weighted = {}
            # Iterate through the stats dictionary
            for key, value in stats.items():
                # Check if the key starts with "IoU_weighted@"
                if key.startswith("IoU_weighted@"):
                    # Extract the number from the key
                    number = key.split("@")[1]
                    # Create the new key for wandb
                    new_key = f"validation/Interactive_metrics/IoU_weighted_{number}"
                    # Add to the dictionary
                    metrics_to_log_iou_weighted[new_key] = value

            # Log the dictionary to wandb
            # print(metrics_to_log_iou_weighted)
            self.log_dict(metrics_to_log_iou_weighted)

        else:
            self.log_dict(
                {
                    "validation/epoch": self.current_epoch,
                    "validation/loss_epoch": stats["loss"],
                    "validation/loss_bce_epoch": stats["loss_bce"],
                    "validation/loss_dice_epoch": stats["loss_dice"],
                    "validation/mIoU_quantized_epoch": stats["mIoU_quantized"],
                    "validation/Interactive_metrics/NoC_50_scene": stats["NoC@50"],
                    "validation/Interactive_metrics/NoC_obj_50_scene": stats["NoC_obj@50"],
                    "validation/Interactive_metrics/NoC_65_scene": stats["NoC@65"],
                    "validation/Interactive_metrics/NoC_obj_65_scene": stats["NoC_obj@65"],
                    "validation/Interactive_metrics/NoC_80_scene": stats["NoC@80"],
                    "validation/Interactive_metrics/NoC_obj_80_scene": stats["NoC_obj@80"],
                    "validation/Interactive_metrics/NoC_85_scene": stats["NoC@85"],
                    "validation/Interactive_metrics/NoC_obj_85_scene": stats["NoC_obj@85"],
                    "validation/Interactive_metrics/NoC_90_Scene": stats["NoC@90"],
                    "validation/Interactive_metrics/NoC_obj_90_Scene": stats["NoC_obj@90"],
                    "validation/Interactive_metrics/IoU_1": stats["IoU@1"],
                    "validation/Interactive_metrics/IoU_2": stats["IoU@2"],
                    "validation/Interactive_metrics/IoU_3": stats["IoU@3"],
                    "validation/Interactive_metrics/IoU_4": stats["IoU@4"],
                    "validation/Interactive_metrics/IoU_5": stats["IoU@5"],
                }
            )
        # self.validation_step_outputs.clear()  # free memory
        self.log_dict(class_noc)

        # evaluate iou tracking
        # print("IoU Tracking Results:")
        for click_of_interest in self.clicks_of_interest:
            # print(f"Tracking IoU at Number of Clicks: {click_of_interest}")
            total_iou = 0
            total_count = 0
            for panoptic_label, iou in self.iou_tracking[click_of_interest].items():
                # print(f"{panoptic_label}: {iou}")
                total_iou += iou
                total_count += 1
            tmp = total_iou / total_count
            click_of_interest_int = int(click_of_interest)
            self.log_dict({f"validation/Interactive_metrics/Tracking_IoU_{click_of_interest_int}": tmp})
        self.validation_metric_logger = utils.MetricLogger(delimiter="  ")  # reset metric

        self.iou_at_numClicks.reset()
        self.iou_at_numClicks_weighted.reset()
        self.numClicks_for_IoU.reset()
        self.numClicks_for_IoU_obj.reset()
        self.numClicks_for_IoU_class.reset()
        for class_type in self.label_mapping.values():
            self.iou_at_numClicks_class[class_type].reset()

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()

    def refine_geometry_pseudo_with_growsp(self, labels, semantic_predictions):
        refined_labels = []
        refined_clicks = []
        refined_obj2label = []
        min_points = int(self.config.interactions.get("pseudo_min_points", 20))
        max_objects = int(self.config.interactions.get("pseudo_max_objects", 32))

        for sample_labels, sample_semantics in zip(labels, semantic_predictions):
            candidates = []
            for geometry_id in sample_labels.unique():
                geometry_id = int(geometry_id.item())
                if geometry_id == 0:
                    continue
                geometry_mask = sample_labels == geometry_id
                for semantic_id in sample_semantics[geometry_mask].unique():
                    pair_mask = geometry_mask & (sample_semantics == semantic_id)
                    point_count = int(pair_mask.sum().item())
                    if point_count >= min_points:
                        candidates.append((point_count, pair_mask))

            if not candidates:
                refined_labels.append(sample_labels)
                object_ids = [int(value.item()) for value in sample_labels.unique() if int(value.item()) != 0]
                refined_clicks.append(
                    {"0": [], **{str(obj_id): [] for obj_id in object_ids}}
                )
                refined_obj2label.append({str(obj_id): 0 for obj_id in object_ids})
                continue

            candidates.sort(key=lambda item: item[0], reverse=True)
            sample_refined = torch.zeros_like(sample_labels)
            sample_clicks = {"0": []}
            sample_obj2label = {}
            for obj_id, (_, pair_mask) in enumerate(candidates[:max_objects], start=1):
                sample_refined[pair_mask] = obj_id
                sample_clicks[str(obj_id)] = []
                sample_obj2label[str(obj_id)] = 0
            refined_labels.append(sample_refined)
            refined_clicks.append(sample_clicks)
            refined_obj2label.append(sample_obj2label)

        return refined_labels, refined_clicks, refined_obj2label

    def sample_pseudo_clicks(self, labels, raw_coords, batch_indicators):
        max_rounds = int(
            self.config.general.get(
                "training_max_num_clicks",
                self.config.general.max_num_clicks,
            )
        )
        prompt_rounds = random.randint(1, max(1, max_rounds))
        click_indices = []
        click_times = []

        for sample_idx, sample_labels in enumerate(labels):
            sample_coords = raw_coords[batch_indicators == sample_idx]
            sample_clicks = {"0": []}
            sample_times = {"0": []}
            object_ids = [
                int(value.item())
                for value in sample_labels.unique()
                if int(value.item()) != 0
            ]
            for obj_id in object_ids:
                object_indices = torch.nonzero(
                    sample_labels == obj_id,
                    as_tuple=False,
                ).flatten()
                object_coords = sample_coords[object_indices]
                centroid = object_coords.mean(dim=0)
                first_local = ((object_coords - centroid) ** 2).sum(dim=1).argmin()
                selected_local = [int(first_local.item())]

                for _ in range(1, prompt_rounds):
                    selected_coords = object_coords[
                        torch.as_tensor(selected_local, device=object_coords.device)
                    ]
                    min_distances = torch.cdist(
                        object_coords,
                        selected_coords,
                    ).min(dim=1).values
                    selected_local.append(int(min_distances.argmax().item()))

                sample_clicks[str(obj_id)] = [
                    int(object_indices[local_idx].item())
                    for local_idx in selected_local
                ]
                sample_times[str(obj_id)] = list(range(prompt_rounds))
            click_indices.append(sample_clicks)
            click_times.append(sample_times)

        return click_indices, click_times

    def pre_interactive_sampling(
        self,
        pcd_features,
        aux,
        coordinates,
        raw_coords,
        batch_indicators,
        pos_encodings_pcd,
        labels,
        click_idx,
        click_time_idx,
        scan_numbers=None,
        rank_strategy="boundary_dependent",
        initial_strategy="centroid",
        refinement_strategy="random",
    ):
        batch_size = batch_indicators.max() + 1
        current_num_iter = 0
        error_cluster_dict = {}
        training_max_num_clicks = int(
            self.config.general.get("training_max_num_clicks", self.config.general.max_num_clicks)
        )
        num_forward_iters = random.randint(0, max(1, training_max_num_clicks) - 1)

        with torch.no_grad():
            self.interactive4d.eval()
            eval_model = self.interactive4d
            while current_num_iter <= num_forward_iters:
                if current_num_iter == 0:
                    pred = [torch.zeros(l.shape).to(raw_coords) for l in labels]
                else:
                    outputs = eval_model.forward_mask(
                        pcd_features,
                        aux,
                        coordinates,
                        pos_encodings_pcd,
                        click_idx=click_idx,
                        click_time_idx=click_time_idx,
                        scan_numbers=scan_numbers,
                        interactions=self.build_interactions(batch_indicators, raw_coords, labels, click_idx, click_time_idx),
                    )
                    pred_logits = outputs["pred_masks"]
                    pred = [p.argmax(-1) for p in pred_logits]

                for idx in range(batch_size):
                    sample_mask = batch_indicators == idx
                    sample_pred = pred[idx]

                    if current_num_iter != 0:
                        # update prediction with sparse gt
                        for obj_id, cids in click_idx[idx].items():
                            sample_pred[cids] = int(obj_id)

                    sample_labels = labels[idx]
                    sample_raw_coords = raw_coords[sample_mask]

                    objects_info = get_objects_iou(pred, labels)

                    new_clicks, new_clicks_num, new_click_pos, new_click_time, error_cluster_dict = get_simulated_clicks(
                        sample_pred,
                        sample_labels,
                        sample_raw_coords,
                        current_num_iter,
                        objects_info=objects_info[idx],
                        current_click_idx=click_idx[idx],
                        training=True,
                        error_cluster_dict=error_cluster_dict,
                        max_clicks_per_obj=self.config.general.max_clicks_per_obj,
                        rank_strategy=rank_strategy,
                        initial_strategy=initial_strategy,
                        refinement_strategy=refinement_strategy,
                    )

                    ### add new clicks ###
                    if new_clicks is not None:
                        click_idx[idx], click_time_idx[idx] = extend_clicks(click_idx[idx], click_time_idx[idx], new_clicks, new_click_time)

                current_num_iter += 1

            return click_idx, click_time_idx

    def remap_clip_object_features(self, labels, click_idx, cached_features):
        if not cached_features:
            return None
        remapped = []
        for sample_idx, sample_labels in enumerate(labels):
            sample_cache_list = cached_features[sample_idx]
            sample_cache = (
                sample_cache_list[0]
                if sample_cache_list
                else None
            )
            if not sample_cache:
                remapped.append({})
                continue

            retained_ids = {int(value) for value in sample_labels.unique()}
            retained_keys = [
                key
                for key in sorted(click_idx[sample_idx], key=int)
                if key == "0" or int(key) in retained_ids
            ]
            id_mapping = {
                old_key: str(new_id)
                for new_id, old_key in enumerate(retained_keys)
            }
            remapped.append(
                {
                    id_mapping[old_key]: sample_cache[old_key]
                    for old_key in retained_keys
                    if old_key != "0" and old_key in sample_cache
                }
            )
        return remapped

    def clip_distillation_loss(
        self,
        pcd_features,
        geometry_labels,
        clip_object_features,
    ):
        if self.config.loss.get("clip_distillation_coef", 0.0) <= 0:
            return None
        if not clip_object_features:
            return None

        point_feature_splits = pcd_features.decomposed_features
        point_embeddings = []
        teacher_embeddings = []
        point_alignment_losses = []
        max_points_per_object = int(
            self.config.loss.get("clip_distillation_points_per_object", 128)
        )
        for sample_features, sample_labels, sample_cache in zip(
            point_feature_splits,
            geometry_labels,
            clip_object_features,
        ):
            sample_labels = sample_labels.to(sample_features.device)
            for object_id, cache_entry in sample_cache.items():
                object_mask = sample_labels == int(object_id)
                if not object_mask.any():
                    continue
                object_features = sample_features[object_mask]
                if (
                    max_points_per_object > 0
                    and object_features.shape[0] > max_points_per_object
                ):
                    sample_indices = torch.linspace(
                        0,
                        object_features.shape[0] - 1,
                        steps=max_points_per_object,
                        device=object_features.device,
                    ).long()
                    object_features = object_features[sample_indices]
                projected_points = self.interactive4d.project_points_to_clip(
                    object_features
                )
                teacher = F.normalize(
                    torch.as_tensor(
                        cache_entry["feature"],
                        dtype=sample_features.dtype,
                        device=sample_features.device,
                    ),
                    dim=0,
                )
                point_alignment_losses.append(
                    1.0 - (projected_points * teacher).sum(dim=-1).mean()
                )
                point_embeddings.append(
                    F.normalize(projected_points.mean(dim=0), dim=0)
                )
                teacher_embeddings.append(teacher)

        if not point_embeddings:
            return pcd_features.F.sum() * 0.0
        predicted = torch.stack(point_embeddings)
        teachers = torch.stack(teacher_embeddings)
        cosine_loss = torch.stack(point_alignment_losses).mean()
        if predicted.shape[0] <= 1:
            return cosine_loss

        temperature = float(
            self.config.loss.get("clip_distillation_temperature", 0.07)
        )
        logits = predicted @ teachers.T / max(temperature, 1e-6)
        targets = torch.arange(logits.shape[0], device=logits.device)
        contrastive_loss = 0.5 * (
            F.cross_entropy(logits, targets)
            + F.cross_entropy(logits.T, targets)
        )
        contrastive_weight = float(
            self.config.loss.get("clip_contrastive_weight", 0.25)
        )
        return cosine_loss + contrastive_weight * contrastive_loss

    def text_alignment_loss(self, pcd_features, labels, obj2label):
        if self.config.loss.get("text_alignment_coef", 0.0) <= 0:
            return None

        feature_splits = pcd_features.decomposed_features if self.interactive4d.is_cuda_available else [pcd_features.F]
        object_features = []
        target_indices = []
        class_to_index = {}
        class_texts = []

        for sample_idx, sample_features in enumerate(feature_splits):
            sample_labels = labels[sample_idx].to(sample_features.device)
            if sample_labels.shape[0] != sample_features.shape[0]:
                valid_len = min(sample_labels.shape[0], sample_features.shape[0])
                sample_labels = sample_labels[:valid_len]
                sample_features = sample_features[:valid_len]

            sample_obj2label = obj2label[sample_idx] if obj2label is not None else None
            for obj_id_tensor in torch.unique(sample_labels):
                obj_id = int(obj_id_tensor.item())
                if obj_id == 0:
                    continue
                obj_mask = sample_labels == obj_id
                if obj_mask.sum() == 0:
                    continue

                class_name = self.get_interaction_class_name(sample_obj2label, str(obj_id))
                class_prompt = self.get_text_prompt(class_name)
                if class_prompt not in class_to_index:
                    class_to_index[class_prompt] = len(class_texts)
                    class_texts.append(class_prompt)

                object_features.append(sample_features[obj_mask].mean(dim=0))
                target_indices.append(class_to_index[class_prompt])

        if len(object_features) == 0 or len(class_texts) <= 1:
            return pcd_features.F.sum() * 0.0

        object_features = F.normalize(torch.stack(object_features, dim=0), dim=-1)
        text_features = self.interactive4d.encode_texts(class_texts, device=object_features.device, normalize=True)
        temperature = float(self.config.loss.get("text_alignment_temperature", 0.07))
        logits = object_features @ text_features.T / max(temperature, 1e-6)
        targets = torch.as_tensor(target_indices, dtype=torch.long, device=object_features.device)
        return F.cross_entropy(logits, targets)

    def get_text_prompt(self, class_name):
        templates = self.config.get("text_encoder", {}).get("prompt_templates", ["{class_name}"])
        template = random.choice(list(templates)) if templates else "{class_name}"
        return template.format(class_name=class_name)

    def build_interactions(self, batch_indicators, raw_coords, labels, click_idx, click_time_idx, obj2label=None):
        if not self.config.get("interactions", {}).get("enabled", True):
            return None

        modes = self.config.get("interactions", {}).get("modes", ["click", "line", "box", "text"])
        modes = set(modes)
        max_box_points = self.config.get("interactions", {}).get("max_box_points", 256)
        batch_size = int(batch_indicators.max().item()) + 1
        interactions = []

        for sample_idx in range(batch_size):
            sample_mask = batch_indicators == sample_idx
            sample_raw_coords = raw_coords[sample_mask]
            sample_labels = labels[sample_idx]
            sample_obj2label = obj2label[sample_idx] if obj2label is not None else None
            sample_modes = modes
            if (
                self.training
                and self.config.interactions.get("mode_sampling") == "balanced_single_or_unified"
                and random.random() >= float(self.config.interactions.get("unified_probability", 0.25))
            ):
                sample_modes = {random.choice(sorted(modes))}
            interactions.append(
                self.build_sample_interactions(
                    sample_raw_coords=sample_raw_coords,
                    sample_labels=sample_labels,
                    sample_click_idx=click_idx[sample_idx],
                    sample_click_time_idx=click_time_idx[sample_idx],
                    sample_obj2label=sample_obj2label,
                    modes=sample_modes,
                    max_box_points=max_box_points,
                )
            )

        return interactions

    def build_sample_interactions(
        self,
        sample_raw_coords,
        sample_labels,
        sample_click_idx,
        sample_click_time_idx,
        sample_obj2label,
        modes,
        max_box_points,
    ):
        sample_interactions = {}
        for obj_id, click_ids in sample_click_idx.items():
            tokens = []
            click_times = sample_click_time_idx.get(obj_id, [])
            object_modes = set(modes)
            mode_dropout = float(self.config.get("interactions", {}).get("mode_dropout", 0.0))
            if self.training and mode_dropout > 0 and obj_id != "0":
                object_modes = {mode for mode in object_modes if random.random() >= mode_dropout}
                if not object_modes:
                    object_modes = {random.choice(sorted(modes))}

            if "click" in object_modes:
                for click_offset, click_id in enumerate(click_ids):
                    token_time = click_times[click_offset] if click_offset < len(click_times) else click_offset
                    tokens.append({"type": "click", "indices": [int(click_id)], "time": int(token_time)})

            if obj_id != "0" and "line" in object_modes and len(click_ids) >= 1:
                obj_indices = torch.nonzero(sample_labels == int(obj_id), as_tuple=False).flatten()
                for click_offset, click_id in enumerate(click_ids):
                    line_start = int(click_ids[click_offset - 1]) if click_offset > 0 else int(click_id)
                    line_end = int(click_id)
                    if click_offset == 0 and obj_indices.numel() > 1:
                        distances = torch.linalg.vector_norm(
                            sample_raw_coords[obj_indices] - sample_raw_coords[line_start], dim=1
                        )
                        line_end = int(obj_indices[distances.argmax()].item())
                    token_time = click_times[click_offset] if click_offset < len(click_times) else click_offset
                    tokens.append(
                        {
                            "type": "line",
                            "indices": [line_start, line_end],
                            "time": int(token_time),
                        }
                    )

            if obj_id != "0" and "box" in object_modes and len(click_ids) > 0:
                obj_mask = sample_labels == int(obj_id)
                obj_indices = torch.nonzero(obj_mask, as_tuple=False).flatten()
                if obj_indices.numel() > 0:
                    obj_coords = sample_raw_coords[obj_indices]
                    for click_offset, click_id in enumerate(click_ids):
                        prompt_obj_coords = obj_coords
                        if click_offset > 0 and obj_indices.numel() > 2:
                            distances = torch.linalg.vector_norm(
                                obj_coords - sample_raw_coords[int(click_id)], dim=1
                            )
                            local_count = min(
                                obj_indices.numel(),
                                max(2, int(math.ceil(0.2 * obj_indices.numel()))),
                            )
                            nearest = torch.topk(distances, k=local_count, largest=False).indices
                            prompt_obj_coords = obj_coords[nearest]

                        box_min = prompt_obj_coords.min(dim=0)[0]
                        box_max = prompt_obj_coords.max(dim=0)[0]
                        box_indices = torch.nonzero(
                            ((sample_raw_coords >= box_min) & (sample_raw_coords <= box_max)).all(dim=1),
                            as_tuple=False,
                        ).flatten()
                        if box_indices.numel() > max_box_points:
                            selected = torch.linspace(
                                0,
                                box_indices.numel() - 1,
                                steps=max_box_points,
                                device=box_indices.device,
                            ).long()
                            box_indices = box_indices[selected]
                        extent = box_max - box_min
                        anchor = (box_min + box_max) / 2
                        token_time = click_times[click_offset] if click_offset < len(click_times) else click_offset
                        tokens.append(
                            {
                                "type": "box",
                                "indices": [int(i) for i in box_indices.detach().cpu().tolist()],
                                "seed_index": int(click_id),
                                "anchor": [float(v) for v in anchor.detach().cpu().tolist()],
                                "extent": [float(v) for v in extent.detach().cpu().tolist()],
                                "time": int(token_time),
                            }
                        )

            if obj_id != "0" and "text" in object_modes and len(click_ids) > 0:
                class_name = self.get_interaction_class_name(sample_obj2label, obj_id)
                for click_offset, click_id in enumerate(click_ids):
                    anchor = sample_raw_coords[int(click_id)]
                    token_time = click_times[click_offset] if click_offset < len(click_times) else click_offset
                    tokens.append(
                        {
                            "type": "text",
                            "indices": [],
                            "anchor": [float(v) for v in anchor.detach().cpu().tolist()],
                            "extent": [0.0, 0.0, 0.0],
                            "text": class_name,
                            "text_hash": self.stable_text_hash(class_name),
                            "time": int(token_time),
                        }
                    )

            sample_interactions[obj_id] = tokens

        return sample_interactions

    def get_interaction_class_name(self, sample_obj2label, obj_id):
        if self.training and self.config.general.get("supervision", "supervised") in {"growsp_pseudo", "geometry_pseudo"}:
            return "object"
        if sample_obj2label is None or obj_id not in sample_obj2label:
            return "object"

        semantic_label = sample_obj2label[obj_id]
        if self.dataset_type == "semantickitti":
            semantic_label = semantic_label & 0xFFFF
        elif "nuScenes" in self.dataset_type or self.dataset_type == "kitti360":
            semantic_label = semantic_label // 1000

        return self.label_mapping.get(semantic_label, "object")

    @staticmethod
    def stable_text_hash(text):
        return int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)

    def verify_labels_post_quantization(
        self, labels, click_idx, obj2label, batch_size, labels_full=None
    ):
        """Drop quantization-lost objects and consistently compact every object-ID view."""

        for i in range(int(batch_size)):
            retained_ids = {
                int(label) for label in labels[i].unique()
            }
            old_click_idx = click_idx[i]
            old_obj2label = obj2label[i]
            retained_keys = [
                key
                for key in sorted(old_click_idx, key=int)
                if key == "0" or int(key) in retained_ids
            ]
            mapping = {
                key: new_id for new_id, key in enumerate(retained_keys)
            }

            click_idx[i] = {
                str(mapping[key]): old_click_idx[key] for key in retained_keys
            }
            obj2label[i] = {
                str(mapping[key]): old_obj2label[key]
                for key in retained_keys
                if key != "0" and key in old_obj2label
            }

            quantized_source = labels[i].clone()
            labels[i].zero_()
            for old_id, new_id in mapping.items():
                labels[i][quantized_source == int(old_id)] = new_id

            if labels_full is not None:
                full_source = labels_full[i].clone()
                labels_full[i].zero_()
                for old_id, new_id in mapping.items():
                    labels_full[i][full_source == int(old_id)] = new_id

        return click_idx, obj2label, labels, labels_full


class CustomAdamW(AdamW):
    # A wrapper class to ensure that the state steps are on the CPU (used for multi-GPU resume training)
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                # Ensure state steps are on the CPU
                if "step" in state and state["step"].is_cuda:
                    state["step"] = state["step"].cpu()
        super().step(closure)
