"""Embedding model used by the round-trip filter, dedup and hard negative mining."""
import numpy as np


class Encoder:
    """Wraps a sentence-transformers model; returns L2-normalized vectors (dot = cosine)."""

    def __init__(self, cfg: dict, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(cfg["model"], device=device)
        # e5 models were trained with these prefixes and work worse without them.
        self.query_prefix = cfg.get("query_prefix", "")
        self.passage_prefix = cfg.get("passage_prefix", "")
        self.batch_size = cfg.get("batch_size", 32)

    def _encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 500,
        )

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode([self.query_prefix + t for t in texts])

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode([self.passage_prefix + t for t in texts])
