"""Embedding service for vector search.

Supports Ollama, sentence-transformers, and stub mode.
"""

from __future__ import annotations

import hashlib
import math
import struct
from typing import List, Optional

import httpx


def serialize_f32(vector: List[float]) -> bytes:
    """Pack a float32 vector into bytes for sqlite-vec storage."""
    return struct.pack(f"{len(vector)}f", *vector)


def deserialize_f32(data: bytes, dim: int) -> List[float]:
    """Unpack bytes back to float32 list."""
    return list(struct.unpack(f"{dim}f", data))


class EmbeddingService:
    """Pluggable embedding service for vector search.

    Providers:
    - ollama: Uses Ollama API (nomic-embed-text recommended)
    - sentence-transformers: Uses sentence-transformers library locally
    - stub: Deterministic pseudo-embeddings for testing
    """

    def __init__(
        self,
        provider: str = "stub",
        model: str = "",
        dimensions: int = 768,
        base_url: str = "",
    ):
        self.provider = provider.lower()
        self.model = model or "nomic-embed-text"
        self.dimensions = dimensions
        self.base_url = base_url or "http://localhost:11434"
        self._st_model = None  # lazy-loaded sentence-transformers model

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed_text(self, text: str) -> List[float]:
        """Generate embedding for a single text string."""
        if self.provider == "stub":
            return self._stub_embed(text)
        elif self.provider == "ollama":
            return self._ollama_embed(text)
        elif self.provider == "sentence-transformers":
            return self._st_embed(text)
        else:
            raise ValueError(f"Unknown embedding provider: {self.provider}")

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts."""
        if self.provider == "ollama":
            return self._ollama_embed_batch(texts)
        return [self.embed_text(t) for t in texts]

    # ------------------------------------------------------------------
    # Stub provider
    # ------------------------------------------------------------------

    def _stub_embed(self, text: str) -> List[float]:
        """Deterministic pseudo-embedding for testing. Hash-based, normalized."""
        h = hashlib.sha256(text.encode("utf-8")).digest()
        vec: List[float] = []
        for i in range(self.dimensions):
            byte_idx = (i * 4) % len(h)
            chunk = h[byte_idx : byte_idx + 4].ljust(4, b"\x00")
            val = struct.unpack("f", chunk)[0]
            vec.append(val)
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    # ------------------------------------------------------------------
    # Ollama provider
    # ------------------------------------------------------------------

    def _ollama_embed(self, text: str) -> List[float]:
        """Get embedding from Ollama API."""
        resp = httpx.post(
            f"{self.base_url}/api/embed",
            json={"model": self.model, "input": text},
            timeout=30.0,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["embeddings"][0]

    def _ollama_embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Get batch embeddings from Ollama API."""
        resp = httpx.post(
            f"{self.base_url}/api/embed",
            json={"model": self.model, "input": texts},
            timeout=60.0,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["embeddings"]

    # ------------------------------------------------------------------
    # sentence-transformers provider
    # ------------------------------------------------------------------

    def _st_embed(self, text: str) -> List[float]:
        """Get embedding from sentence-transformers (lazy load)."""
        if self._st_model is None:
            from sentence_transformers import SentenceTransformer

            self._st_model = SentenceTransformer(self.model)
        embedding = self._st_model.encode(text, normalize_embeddings=True)
        return embedding.tolist()
