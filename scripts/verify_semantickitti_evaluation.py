#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from collect_semantickitti_results import SAVED, collect_variant, latest_directory


MODES = ("click", "line", "box", "text", "unified")
TRAINED_VARIANTS = ("supervised", "unsupervised")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant",
        required=True,
        choices=TRAINED_VARIANTS + ("official-common", "official-serial"),
    )
    parser.add_argument("--mode", default="click", choices=MODES)
    parser.add_argument("--checkpoint")
    args = parser.parse_args()

    if args.variant.startswith("official-"):
        if args.mode != "click":
            raise ValueError("Official baseline verification supports click mode only.")
        if args.checkpoint:
            raise ValueError("Official baseline verification does not accept --checkpoint.")
        serial = args.variant == "official-serial"
        experiment_dir = SAVED / (
            "SemanticKITTI-official-baseline-serial-full-run"
            if serial
            else "SemanticKITTI-official-baseline-full-run"
        )
        result = collect_variant(
            args.variant,
            experiment_dir,
            parallel_prompt_rounds=not serial,
            expected_modes=("click",),
        )
    else:
        if not args.checkpoint:
            raise ValueError(f"{args.variant} verification requires --checkpoint.")
        checkpoint = Path(args.checkpoint)
        if not checkpoint.is_absolute():
            checkpoint = ROOT / checkpoint
        experiment_dir = latest_directory(
            f"*-SemanticKITTI-{args.variant}-{args.mode}-eval"
        )
        expected_modes = MODES[:-1] if args.mode == "unified" else (args.mode,)
        result = collect_variant(
            f"{args.variant}-{args.mode}",
            experiment_dir,
            checkpoint=checkpoint,
            expected_modes=expected_modes,
            interactions_enabled=True,
            expected_supervision=(
                "supervised" if args.variant == "supervised" else "geometry_pseudo"
            ),
        )

    print(
        json.dumps(
            {
                "status": "passed",
                "variant": result["variant"],
                "experiment_dir": result["experiment_dir"],
                "metrics_csv": result["metrics_csv"],
                "processed_validation_frames": result["validation_coverage"][
                    "processed_frames"
                ],
                "iou_rounds": sorted(int(index) for index in result["iou"]),
                "noc_thresholds": sorted(int(threshold) for threshold in result["noc"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
