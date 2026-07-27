#!/usr/bin/env python3
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.text_encoder import TextEncoder


def main():
    model_path = ROOT / "pretrained" / "hf" / "openai_clip-vit-base-patch32-text"
    required_files = (
        "config.json",
        "merges.txt",
        "pytorch_model.bin",
        "tokenizer.json",
        "vocab.json",
    )
    missing_files = [name for name in required_files if not (model_path / name).is_file()]
    if missing_files:
        raise RuntimeError(f"Local CLIP text model is incomplete: {missing_files}")

    torch.manual_seed(42)
    encoder = TextEncoder(
        output_dim=128,
        backend="hf_clip",
        model_name_or_path=str(model_path),
        freeze=True,
    )
    encoder.eval()

    phrases = [
        "car",
        "person",
        "road",
        "building",
        "object",
        "optimize the car segmentation",
        "\u4f18\u5316\u6c7d\u8f66\u7c7b\u522b\u5206\u5272",
    ]
    tokenized = encoder.tokenizer(phrases, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        pooled = encoder.text_model(**tokenized).pooler_output
        first = encoder.normalized(phrases)
        second = encoder.normalized(phrases)

    if first.shape != (len(phrases), 128):
        raise RuntimeError(f"Unexpected projected text shape: {tuple(first.shape)}")
    if not torch.isfinite(pooled).all() or not torch.isfinite(first).all():
        raise RuntimeError("CLIP text encoding produced non-finite values.")
    if not torch.allclose(first, second, atol=0.0, rtol=0.0):
        raise RuntimeError("Frozen CLIP text encoding is not deterministic in evaluation mode.")

    pooled_normalized = F.normalize(pooled, dim=-1)
    cosine = pooled_normalized @ pooled_normalized.T
    off_diagonal = cosine[~torch.eye(len(phrases), dtype=torch.bool)]
    max_off_diagonal = float(off_diagonal.max().item())
    min_pair_distance = float(torch.pdist(pooled_normalized).min().item())
    if min_pair_distance <= 1e-5:
        raise RuntimeError("Distinct text prompts collapsed to the same CLIP feature.")

    text_parameters = list(encoder.text_model.parameters())
    projection_parameters = list(encoder.proj.parameters())
    frozen_text_parameters = sum(parameter.numel() for parameter in text_parameters if not parameter.requires_grad)
    trainable_text_parameters = sum(parameter.numel() for parameter in text_parameters if parameter.requires_grad)
    trainable_projection_parameters = sum(
        parameter.numel() for parameter in projection_parameters if parameter.requires_grad
    )
    if trainable_text_parameters != 0:
        raise RuntimeError("The pretrained CLIP text tower is not fully frozen.")
    if trainable_projection_parameters == 0:
        raise RuntimeError("The task-specific text projection is unexpectedly frozen.")
    if encoder.text_model.training:
        raise RuntimeError("The frozen CLIP text tower did not remain in evaluation mode.")

    chinese_token_count = int(tokenized["attention_mask"][-1].sum().item())
    if chinese_token_count <= 2:
        raise RuntimeError("The Chinese instruction did not produce content tokens.")

    print(
        json.dumps(
            {
                "status": "passed",
                "backend": encoder.backend,
                "model_path": str(model_path),
                "phrases": phrases,
                "projected_shape": list(first.shape),
                "clip_hidden_size": int(pooled.shape[-1]),
                "all_finite": True,
                "deterministic": True,
                "minimum_pair_distance": min_pair_distance,
                "maximum_off_diagonal_cosine": max_off_diagonal,
                "chinese_instruction_token_count": chinese_token_count,
                "frozen_text_tower_parameters": frozen_text_parameters,
                "trainable_text_tower_parameters": trainable_text_parameters,
                "trainable_projection_parameters": trainable_projection_parameters,
                "scope": "pipeline integrity only; semantic quality is measured by evaluation",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
