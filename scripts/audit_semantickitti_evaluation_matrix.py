#!/usr/bin/env python3
import json
from pathlib import Path

from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[1]
VARIANT_CONFIGS = {
    "supervised": "semantickitti_supervised_multi.yaml",
    "unsupervised": "semantickitti_unsupervised_multi.yaml",
    "unsupervised-clip-v3": "semantickitti_unsupervised_clip_multi.yaml",
}
MODES = ("click", "line", "box", "text", "unified")
UNIFIED_MODES = ["click", "line", "box", "text"]


def resolved_evaluation_config(variant, mode):
    base = OmegaConf.load(ROOT / "conf" / "config.yaml")
    experiment = OmegaConf.load(
        ROOT / "conf" / "experiments" / VARIANT_CONFIGS[variant]
    )
    base = OmegaConf.merge(base, experiment)
    base.general.mode = "validate"
    config = OmegaConf.merge(base, base.modes.validate)
    interaction_modes = UNIFIED_MODES if mode == "unified" else [mode]
    return OmegaConf.merge(
        config,
        OmegaConf.create(
            {
                "general": {
                    "experiment_name": f"now-SemanticKITTI-{variant}-{mode}-eval"
                },
                "interactions": {
                    "modes": interaction_modes,
                    "mode_dropout": 0.0,
                },
                "trainer": {"num_devices": 1},
                "data": {
                    "datasets": {"validation_frame_stride": 1},
                    "dataloader": {"voxel_size": 0.1},
                },
                "evaluation": {"parallel_prompt_rounds": True},
            }
        ),
    )


def audit_config(variant, mode, config):
    expected_modes = UNIFIED_MODES if mode == "unified" else [mode]
    expected = {
        "general.mode": "validate",
        "general.dataset": "semantickitti",
        "general.max_num_clicks": 10,
        "trainer.limit_val_batches": None,
        "trainer.num_devices": 1,
        "data.datasets.sweep": 1,
        "data.datasets.validation_frame_stride": 1,
        "data.dataloader.test_batch_size": 1,
        "data.dataloader.voxel_size": 0.1,
        "interactions.enabled": True,
        "interactions.modes": expected_modes,
        "interactions.mode_dropout": 0.0,
        "evaluation.parallel_prompt_rounds": True,
        "evaluation.remap_full_labels_after_quantization": True,
    }
    actual = {
        key: OmegaConf.select(config, key)
        for key in expected
    }
    mismatches = {
        key: {"expected": expected[key], "actual": actual[key]}
        for key in expected
        if actual[key] != expected[key]
    }
    if mismatches:
        raise RuntimeError(f"Evaluation matrix mismatch for {variant}/{mode}: {mismatches}")
    return {
        "variant": variant,
        "mode": mode,
        "interaction_modes": list(config.interactions.modes),
        "validation_frame_stride": int(config.data.datasets.validation_frame_stride),
        "max_prompt_rounds": int(config.general.max_num_clicks),
        "limit_val_batches": config.trainer.limit_val_batches,
        "parallel_prompt_rounds": bool(config.evaluation.parallel_prompt_rounds),
        "remap_full_labels_after_quantization": bool(
            config.evaluation.remap_full_labels_after_quantization
        ),
    }


def main():
    matrix = []
    for variant in VARIANT_CONFIGS:
        for mode in MODES:
            matrix.append(audit_config(variant, mode, resolved_evaluation_config(variant, mode)))
    print(json.dumps({"status": "passed", "experiments": matrix}, indent=2))


if __name__ == "__main__":
    main()
