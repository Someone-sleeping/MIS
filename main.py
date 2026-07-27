import logging
import os
import argparse
from datetime import datetime

import torch
from dotenv import load_dotenv
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.loggers import CSVLogger, WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.strategies import DDPStrategy

from trainer.trainer import ObjectSegmentation
from utils.utils import flatten_dict
from models.metrics.utils import MemoryUsageLogger


def configure_environment(cfg: DictConfig):
    """
    Configure the runtime environment and initialize seed for reproducibility.
    """
    load_dotenv(".env")
    seed_everything(cfg.general.seed)
    cfg.general.gpus = torch.cuda.device_count()
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"Number of GPUs: {cfg.general.gpus}")


def setup_loggers(cfg: DictConfig):
    """
    Configure loggers based on the experiment mode.
    """
    loggers = []
    cfg.logging.save_dir = os.path.join("saved", cfg.general.experiment_name)

    os.makedirs(cfg.logging.save_dir, exist_ok=True)
    if cfg.logging.get("use_wandb", True):
        loggers.append(
            WandbLogger(
                project=cfg.logging.project_name,
                name=cfg.general.experiment_name,
                save_dir=cfg.logging.save_dir,
                id=cfg.general.experiment_name,
                entity=cfg.logging.entity,
            )
        )
    loggers.append(CSVLogger(save_dir=cfg.logging.save_dir, name="csv"))
    hyperparameters = flatten_dict(OmegaConf.to_container(cfg, resolve=True))
    for logger in loggers:
        logger.log_hyperparams(hyperparameters)

    return loggers


def get_parameters(cfg: DictConfig):
    """
    Parse and prepare model parameters, loggers, and configurations.
    """
    cfg.trainer.detect_anomaly = False
    if cfg.general.debug:
        os.environ["WANDB_MODE"] = "dryrun"
        os.environ["TORCH_DISTRIBUTED_DEBUG"] = "DETAIL"
        os.environ["TORCH_CPP_LOG_LEVEL"] = "INFO"
        os.environ["GLOO_LOG_LEVEL"] = "DEBUG"
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"

        cfg.data.dataloader.voxel_size = 0.1
        cfg.trainer.num_sanity_val_steps = 0
        cfg.trainer.num_devices = 1
        cfg.trainer.num_nodes = 1
        cfg.trainer.detect_anomaly = True
        cfg.trainer.log_every_n_steps = 1
        cfg.trainer.max_epochs = 1
        cfg.trainer.check_val_every_n_epoch = 1
        cfg.trainer.limit_train_batches = 1
        cfg.trainer.limit_val_batches = 1
        cfg.data.dataloader.num_workers = 0
        if cfg.general.dataset == "s3dis":
            cfg.data.datasets.s3dis_max_points_per_room = min(cfg.data.datasets.s3dis_max_points_per_room, 20000)
        cfg.logging.use_wandb = False

        os.environ.update({"WANDB_MODE": "dryrun", "TORCH_DISTRIBUTED_DEBUG": "DETAIL", "TORCH_CPP_LOG_LEVEL": "INFO", "GLOO_LOG_LEVEL": "DEBUG", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})

    logger = logging.getLogger(__name__)
    configure_environment(cfg)
    loggers = setup_loggers(cfg)
    model = ObjectSegmentation(cfg)
    logger.info(flatten_dict(OmegaConf.to_container(cfg, resolve=True)))
    return cfg, model, loggers


def configure_callbacks(cfg: DictConfig):
    """
    Set up training callbacks for model checkpointing, learning rate monitoring, etc.
    """
    return [
        ModelCheckpoint(
            verbose=True,
            save_top_k=cfg.trainer.get("checkpoint_save_top_k", -1),
            save_last=True,
            dirpath=cfg.logging.save_dir,
            every_n_epochs=cfg.trainer.get("checkpoint_every_n_epochs", 1),
            filename="{epoch:02d}",
            save_on_train_epoch_end=True,
        ),
        LearningRateMonitor(),
        MemoryUsageLogger(),
    ]


def train(cfg: DictConfig):
    """
    Train the model based on the provided configuration.
    """
    cfg, model, loggers = get_parameters(cfg)
    callbacks = configure_callbacks(cfg)
    if cfg.trainer.num_devices * cfg.trainer.num_nodes > 1:
        strategy = DDPStrategy(
            find_unused_parameters=bool(cfg.trainer.get("find_unused_parameters", False))
        )
    else:
        strategy = "auto"
    runner = Trainer(
        callbacks=callbacks,
        logger=loggers,
        default_root_dir=cfg.logging.save_dir,
        devices=cfg.trainer.num_devices,
        num_nodes=cfg.trainer.num_nodes,
        accelerator=cfg.trainer.accelerator,
        max_epochs=cfg.trainer.max_epochs,
        check_val_every_n_epoch=cfg.trainer.check_val_every_n_epoch,
        log_every_n_steps=cfg.trainer.log_every_n_steps,
        limit_train_batches=cfg.trainer.limit_train_batches,
        limit_val_batches=cfg.trainer.limit_val_batches,
        detect_anomaly=cfg.trainer.detect_anomaly,
        num_sanity_val_steps=cfg.trainer.num_sanity_val_steps,
        strategy=strategy,
        precision=cfg.trainer.get("precision", 32),
    )
    runner.fit(model, ckpt_path=cfg.general.ckpt_path)


def validate(cfg: DictConfig):
    """
    Validate the model using the validation dataset.
    """
    cfg, model, loggers = get_parameters(cfg)
    if cfg.trainer.num_devices * cfg.trainer.num_nodes > 1:
        strategy = DDPStrategy(
            find_unused_parameters=bool(cfg.trainer.get("find_unused_parameters", False))
        )
    else:
        strategy = "auto"
    runner = Trainer(
        logger=loggers,
        default_root_dir=cfg.logging.save_dir,
        devices=cfg.trainer.num_devices,
        num_nodes=cfg.trainer.num_nodes,
        accelerator="gpu",
        check_val_every_n_epoch=cfg.trainer.check_val_every_n_epoch,
        limit_val_batches=cfg.trainer.limit_val_batches,
        strategy=strategy,
        precision=cfg.trainer.get("precision", 32),
    )
    runner.validate(model, ckpt_path=cfg.general.ckpt_path)


def main():
    """
    Entry point for the script. Load the configuration and determine the mode of operation.
    """

    # Parse command-line arguments for overrides
    parser = argparse.ArgumentParser(description="Override config parameters.")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional experiment YAML merged on top of conf/config.yaml",
    )
    parser.add_argument(
        "--set",
        dest="dotlist_overrides",
        action="append",
        default=[],
        help="OmegaConf dotlist override (repeatable), e.g. --set trainer.max_epochs=5",
    )
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    parser.add_argument("--validate", action="store_true", help="Run Evaluation mode")
    parser.add_argument("--voxel_size", type=float, help="Specify the voxel size")
    parser.add_argument("--num_sweeps", type=int, help="Specify the number of sweeps")
    parser.add_argument("--ckpt_path", type=str, help="Resume full Lightning training state from a checkpoint")
    parser.add_argument("--init_from_ckpt", type=str, help="Initialize model weights from a checkpoint without resuming optimizer state")
    parser.add_argument(
        "--supervision",
        type=str,
        choices=["supervised", "growsp_pseudo", "geometry_pseudo"],
        help="Training supervision source",
    )
    parser.add_argument("--growsp_backbone_ckpt", type=str, help="Optionally initialize matching backbone weights from a GrowSP model checkpoint")
    parser.add_argument("--growsp_pseudo_label_dir", type=str, help="Directory containing GrowSP pseudo label .npy files")
    parser.add_argument("--growsp_data_dir", type=str, help="Directory containing GrowSP prepared S3DIS .ply files")
    args = parser.parse_args()

    # Load configuration
    base_cfg = OmegaConf.load(os.path.join("conf", "config.yaml"))
    if args.config is not None:
        base_cfg = OmegaConf.merge(base_cfg, OmegaConf.load(args.config))
    if args.validate:
        base_cfg.general.mode = "validate"
    mode = base_cfg.general.mode
    mode_cfg = base_cfg.modes.get(mode, {})
    cfg = OmegaConf.merge(base_cfg, mode_cfg)
    if args.dotlist_overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.dotlist_overrides))
    shared_run_name = os.environ.get("INTER4D_RUN_NAME")
    if shared_run_name:
        cfg.general.experiment_name = shared_run_name
    else:
        cfg.general.experiment_name = cfg.general.experiment_name.replace("now", datetime.now().strftime("%Y-%m-%d_%H%M%S"))
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))

    if args.debug:
        cfg.general.debug = True
    if args.voxel_size is not None:
        cfg.data.dataloader.voxel_size = args.voxel_size
        print(f"Voxel size changed to {cfg.data.dataloader.voxel_size}")
    if args.num_sweeps is not None:
        cfg.data.datasets.sweep = args.num_sweeps
        print(f"Number of sweeps changed to {cfg.data.datasets.sweep}")
    if args.init_from_ckpt is not None:
        cfg.general.init_from_ckpt = args.init_from_ckpt
        print(f"Initializing weights from {cfg.general.init_from_ckpt}")
    if args.ckpt_path is not None:
        cfg.general.ckpt_path = args.ckpt_path
        cfg.general.init_from_ckpt = None
        print(f"Resuming training from {cfg.general.ckpt_path}")
    if args.supervision is not None:
        cfg.general.supervision = args.supervision
        print(f"Training supervision changed to {cfg.general.supervision}")
    if args.growsp_backbone_ckpt is not None:
        cfg.model.growsp_backbone_ckpt = args.growsp_backbone_ckpt
        print(f"GrowSP backbone initialization checkpoint: {cfg.model.growsp_backbone_ckpt}")
    if args.growsp_pseudo_label_dir is not None:
        cfg.data.datasets.growsp_pseudo_label_dir = args.growsp_pseudo_label_dir
        print(f"GrowSP pseudo label directory: {cfg.data.datasets.growsp_pseudo_label_dir}")
    if args.growsp_data_dir is not None:
        cfg.data.datasets.growsp_data_dir = args.growsp_data_dir
        print(f"GrowSP data directory: {cfg.data.datasets.growsp_data_dir}")

    # Execute based on mode
    if mode == "train":
        train(cfg)
    elif mode == "validate":
        validate(cfg)
    else:
        raise ValueError(f"Unknown mode: {mode}")


if __name__ == "__main__":
    main()
