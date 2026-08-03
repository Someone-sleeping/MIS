#!/usr/bin/env python3
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trainer.trainer import ObjectSegmentation


def main():
    model = SimpleNamespace(
        config={"interactions": {"mode_dropout": 0.0}},
        training=False,
        get_interaction_class_name=lambda *_: "car",
        stable_text_hash=ObjectSegmentation.stable_text_hash,
    )
    coordinates = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [2.0, 2.0, 2.0],
            [0.1, 0.1, 0.1],
            [1.9, 1.9, 1.9],
            [1.0, 1.0, 1.0],
            [3.0, 3.0, 3.0],
        ]
    )
    labels = torch.tensor([1, 1, 1, 1, 0, 0])
    tokens = ObjectSegmentation.build_sample_interactions(
        model,
        sample_raw_coords=coordinates,
        sample_labels=labels,
        sample_click_idx={"1": [0, 1]},
        sample_click_time_idx={"1": [0, 1]},
        sample_obj2label=None,
        modes={"click", "line", "box", "text"},
        max_box_points=64,
    )["1"]
    by_mode = {
        mode: [token for token in tokens if token["type"] == mode]
        for mode in ("click", "line", "box", "text")
    }

    counts = {mode: len(mode_tokens) for mode, mode_tokens in by_mode.items()}
    if counts != {"click": 2, "line": 2, "box": 2, "text": 2}:
        raise RuntimeError(f"Interaction tokens do not accumulate per round: {counts}")
    if by_mode["line"][0]["indices"][0] == by_mode["line"][0]["indices"][1]:
        raise RuntimeError("The initial line interaction collapsed to a click.")
    if 4 not in by_mode["box"][0]["indices"] or 5 in by_mode["box"][0]["indices"]:
        raise RuntimeError("The initial box does not pool exactly the scene points inside its volume.")
    if 4 in by_mode["box"][1]["indices"]:
        raise RuntimeError("The local correction box retained an unrelated clutter point.")
    if [token["seed_index"] for token in by_mode["box"]] != [0, 1]:
        raise RuntimeError("Box interactions lost their user-selected seed points.")
    if [token["anchor"] for token in by_mode["text"]] != [[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]]:
        raise RuntimeError("Text interactions are not grounded at their corresponding prompt locations.")
    if any(token["text"] != "car" for token in by_mode["text"]):
        raise RuntimeError("Text interactions lost the class phrase.")

    full_round_clicks = [0, 1] * 5
    full_round_tokens = ObjectSegmentation.build_sample_interactions(
        model,
        sample_raw_coords=coordinates,
        sample_labels=labels,
        sample_click_idx={"1": full_round_clicks},
        sample_click_time_idx={"1": list(range(10))},
        sample_obj2label=None,
        modes={"click", "line", "box", "text"},
        max_box_points=64,
    )["1"]
    full_round_counts = {
        mode: sum(token["type"] == mode for token in full_round_tokens)
        for mode in ("click", "line", "box", "text")
    }
    expected_full_round_counts = {mode: 10 for mode in full_round_counts}
    if full_round_counts != expected_full_round_counts:
        raise RuntimeError(
            f"Ten-round unified interaction history is incomplete: {full_round_counts}"
        )
    for mode in full_round_counts:
        mode_times = [
            token["time"] for token in full_round_tokens if token["type"] == mode
        ]
        if mode_times != list(range(10)):
            raise RuntimeError(f"Ten-round {mode} token times are invalid: {mode_times}")

    unsupervised_model = SimpleNamespace(
        config=SimpleNamespace(general={"supervision": "geometry_pseudo"}),
        training=True,
        dataset_type="semantickitti",
        label_mapping={1: "car"},
    )
    unsupervised_text = ObjectSegmentation.get_interaction_class_name(
        unsupervised_model,
        {"1": 1},
        "1",
    )
    if unsupervised_text != "object":
        raise RuntimeError(
            f"Unsupervised text interaction exposed a semantic class: {unsupervised_text}"
        )

    print(
        json.dumps(
            {
                "status": "passed",
                "rounds": 2,
                "tokens_per_mode": counts,
                "full_evaluation_rounds": 10,
                "full_evaluation_tokens_per_mode": full_round_counts,
                "full_evaluation_unified_tokens_per_object": len(full_round_tokens),
                "initial_box_indices": by_mode["box"][0]["indices"],
                "correction_box_indices": by_mode["box"][1]["indices"],
                "unsupervised_text": unsupervised_text,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
