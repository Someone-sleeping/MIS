import hashlib
from typing import Iterable, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class HashNGramTextEncoder(nn.Module):
    """A trainable CLIP-style text tower that does not require external packages.

    It hashes UTF-8 character n-grams into an embedding table, pools them, and
    projects to the model hidden dimension. The interface intentionally mirrors a
    CLIP text encoder so a pretrained backend can be swapped in later.
    """

    def __init__(
        self,
        output_dim: int,
        vocab_size: int = 8192,
        embedding_dim: int = 256,
        min_n: int = 1,
        max_n: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.output_dim = output_dim
        self.vocab_size = vocab_size
        self.min_n = min_n
        self.max_n = max_n
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.proj = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim),
        )

    def _hash(self, text: str) -> int:
        return int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16) % self.vocab_size

    def _token_ids(self, text: str) -> List[int]:
        text = (text or "object").strip().lower()
        chars = list(text)
        ids = [self._hash("<bos>"), self._hash("<eos>")]
        if len(chars) == 0:
            return ids + [self._hash("object")]
        for n in range(self.min_n, self.max_n + 1):
            if len(chars) < n:
                continue
            for start in range(0, len(chars) - n + 1):
                ids.append(self._hash("".join(chars[start : start + n])))
        return ids

    def forward(self, texts: Iterable[str], device: Optional[torch.device] = None) -> torch.Tensor:
        text_list = list(texts)
        if len(text_list) == 0:
            raise ValueError("HashNGramTextEncoder received an empty text list.")
        device = device or self.embedding.weight.device
        pooled = []
        for text in text_list:
            token_ids = torch.as_tensor(self._token_ids(text), dtype=torch.long, device=device)
            pooled.append(self.embedding(token_ids).mean(dim=0))
        return self.proj(torch.stack(pooled, dim=0))


class TextEncoder(nn.Module):
    """Text encoder wrapper.

    backend="hash_ngram" is self-contained and trainable.
    backend="hf_clip" uses a local HuggingFace CLIP text model when transformers
    is installed and text_encoder.model_name_or_path is provided.
    """

    def __init__(
        self,
        output_dim: int,
        backend: str = "hash_ngram",
        model_name_or_path: Optional[str] = None,
        freeze: bool = True,
        vocab_size: int = 8192,
        embedding_dim: int = 256,
        aligned_projection_path: Optional[str] = None,
    ):
        super().__init__()
        self.backend = backend
        self.output_dim = output_dim
        self.freeze = freeze
        self._frozen_feature_cache = {}
        self.register_buffer("clip_projection", None)

        if backend == "hf_clip":
            try:
                from transformers import CLIPTextModel, CLIPTokenizerFast
            except ImportError as exc:
                raise ImportError("backend='hf_clip' requires transformers to be installed.") from exc
            if not model_name_or_path:
                raise ValueError("backend='hf_clip' requires model_name_or_path.")
            self.tokenizer = CLIPTokenizerFast.from_pretrained(model_name_or_path)
            self.text_model = CLIPTextModel.from_pretrained(model_name_or_path)
            if freeze:
                for param in self.text_model.parameters():
                    param.requires_grad = False
            clip_dim = self.text_model.config.hidden_size
            self.proj = nn.Linear(clip_dim, output_dim)
            if aligned_projection_path:
                projection = torch.load(
                    aligned_projection_path,
                    map_location="cpu",
                )
                if isinstance(projection, dict):
                    projection = projection.get("weight", projection)
                if not torch.is_tensor(projection) or projection.ndim != 2:
                    raise ValueError(
                        "CLIP aligned projection must be a rank-2 weight tensor."
                    )
                self.clip_projection = projection.float()
        elif backend == "hash_ngram":
            self.text_model = HashNGramTextEncoder(
                output_dim=output_dim,
                vocab_size=vocab_size,
                embedding_dim=embedding_dim,
            )
        else:
            raise ValueError(f"Unknown text encoder backend: {backend}")

    def train(self, mode: bool = True):
        super().train(mode)
        if self.backend == "hf_clip" and self.freeze:
            self.text_model.eval()
        return self

    @property
    def has_aligned_clip_space(self):
        return self.backend == "hf_clip" and self.clip_projection is not None

    def _pooled_clip_features(self, texts, device):
        text_list = list(texts)
        if self.freeze:
            missing = list(
                dict.fromkeys(
                    text
                    for text in text_list
                    if text not in self._frozen_feature_cache
                )
            )
            if missing:
                encoded = self.tokenizer(
                    missing,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                )
                encoded = {key: value.to(device) for key, value in encoded.items()}
                with torch.no_grad():
                    pooled_missing = self.text_model(**encoded).pooler_output
                for text, feature in zip(missing, pooled_missing):
                    self._frozen_feature_cache[text] = feature.detach()
            return torch.stack(
                [self._frozen_feature_cache[text].to(device) for text in text_list]
            )
        encoded = self.tokenizer(
            text_list,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        return self.text_model(**encoded).pooler_output

    def clip_features(self, texts, device=None):
        if not self.has_aligned_clip_space:
            raise RuntimeError("Official CLIP text projection is not configured.")
        device = device or next(self.parameters()).device
        pooled = self._pooled_clip_features(texts, device)
        return F.linear(pooled, self.clip_projection)

    def forward(self, texts: Iterable[str], device: Optional[torch.device] = None) -> torch.Tensor:
        if self.backend == "hf_clip":
            device = device or next(self.parameters()).device
            if self.has_aligned_clip_space:
                pooled = self.clip_features(texts, device)
            else:
                pooled = self._pooled_clip_features(texts, device)
            return self.proj(pooled)
        return self.text_model(texts, device=device)

    def normalized(self, texts: Iterable[str], device: Optional[torch.device] = None) -> torch.Tensor:
        return F.normalize(self.forward(texts, device=device), dim=-1)

    def normalized_clip(self, texts, device=None):
        return F.normalize(self.clip_features(texts, device=device), dim=-1)
