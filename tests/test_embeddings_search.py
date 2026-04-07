"""Tests for embedding service, vector search, and hybrid search."""

import math
import struct
from datetime import datetime

import pytest

from zettelkasten_assistant.models.note import Note
from zettelkasten_assistant.services.embeddings import EmbeddingService, serialize_f32, deserialize_f32
from zettelkasten_assistant.services.search import HybridSearchService
from zettelkasten_assistant.services.llm import LLMClient
from zettelkasten_assistant.storage.database import ZKDB
from zettelkasten_assistant.storage.repository import NoteRepository


# ---- EmbeddingService tests ----

class TestEmbeddingService:
    def test_stub_embed_dimensions(self):
        svc = EmbeddingService(provider="stub", dimensions=128)
        vec = svc.embed_text("hello world")
        assert len(vec) == 128

    def test_stub_embed_normalized(self):
        svc = EmbeddingService(provider="stub", dimensions=64)
        vec = svc.embed_text("test text")
        norm = math.sqrt(sum(v * v for v in vec))
        assert abs(norm - 1.0) < 1e-5

    def test_stub_embed_deterministic(self):
        svc = EmbeddingService(provider="stub", dimensions=32)
        v1 = svc.embed_text("same input")
        v2 = svc.embed_text("same input")
        assert v1 == v2

    def test_stub_embed_different_inputs(self):
        svc = EmbeddingService(provider="stub", dimensions=32)
        v1 = svc.embed_text("input one")
        v2 = svc.embed_text("input two")
        assert v1 != v2

    def test_embed_batch(self):
        svc = EmbeddingService(provider="stub", dimensions=16)
        vecs = svc.embed_batch(["hello", "world", "test"])
        assert len(vecs) == 3
        assert all(len(v) == 16 for v in vecs)

    def test_unknown_provider_raises(self):
        svc = EmbeddingService(provider="nonexistent")
        with pytest.raises(ValueError, match="Unknown embedding provider"):
            svc.embed_text("test")


# ---- Serialization tests ----

class TestSerialization:
    def test_serialize_deserialize_roundtrip(self):
        original = [0.1, 0.2, 0.3, 0.4, 0.5]
        data = serialize_f32(original)
        assert isinstance(data, bytes)
        recovered = deserialize_f32(data, len(original))
        assert len(recovered) == len(original)
        for a, b in zip(original, recovered):
            assert abs(a - b) < 1e-6


# ---- ZKDB vector operations tests ----

class TestZKDBVector:
    def test_vec_enabled_property(self, temp_env):
        db = ZKDB(temp_env["db"] / "zk.db")
        # sqlite-vec likely not installed in test env, should be False or True
        assert isinstance(db.vec_enabled, bool)

    def test_upsert_embedding_graceful_without_vec(self, temp_env):
        """upsert_embedding should not crash even without sqlite-vec."""
        db = ZKDB(temp_env["db"] / "zk.db")
        note = Note(id="v1", title="Test", body="body", summary="sum",
                    tags=[], created_at=datetime.utcnow(), updated_at=datetime.utcnow())
        db.upsert_note(note)
        # Should not raise even if sqlite-vec is not available
        db.upsert_embedding("v1", [0.1] * 768)

    def test_delete_embedding_graceful_without_vec(self, temp_env):
        """delete_embedding should not crash even without sqlite-vec."""
        db = ZKDB(temp_env["db"] / "zk.db")
        note = Note(id="v2", title="Test", body="body", summary="sum",
                    tags=[], created_at=datetime.utcnow(), updated_at=datetime.utcnow())
        db.upsert_note(note)
        db.delete_embedding("v2")

    def test_vector_search_returns_empty_without_vec(self, temp_env):
        db = ZKDB(temp_env["db"] / "zk.db")
        results = db.vector_search([0.1] * 768, top_k=5)
        assert results == []

    def test_hybrid_search_falls_back_to_fts(self, temp_env):
        """When sqlite-vec not available, hybrid_search should fall back to FTS."""
        db = ZKDB(temp_env["db"] / "zk.db")
        note = Note(id="h1", title="Machine Learning", body="Neural networks and deep learning",
                    summary="ML overview", tags=["ai"],
                    created_at=datetime.utcnow(), updated_at=datetime.utcnow())
        db.upsert_note(note)
        if not db.vec_enabled:
            results = db.hybrid_search("neural networks", [0.1] * 768)
            assert len(results) > 0
            assert results[0]["id"] == "h1"


# ---- HybridSearchService tests ----

class TestHybridSearchService:
    def _setup(self, temp_env):
        repo = NoteRepository(temp_env["notes"])
        db = ZKDB(temp_env["db"] / "zk.db")
        emb = EmbeddingService(provider="stub", dimensions=768)
        llm = LLMClient(provider="stub")
        svc = HybridSearchService(db=db, embeddings=emb, llm=llm)
        return repo, db, svc

    def test_fts_search_mode(self, temp_env):
        repo, db, svc = self._setup(temp_env)
        note = Note(id="s1", title="Python Programming", body="Variables and functions",
                    summary="Python basics", tags=["code"],
                    created_at=datetime.utcnow(), updated_at=datetime.utcnow())
        db.upsert_note(note)
        results = svc.search("Python", mode="fts")
        assert len(results) > 0
        assert results[0]["source"] == "fts"

    def test_vector_search_mode(self, temp_env):
        repo, db, svc = self._setup(temp_env)
        note = Note(id="s2", title="JavaScript Basics", body="Async await promises",
                    summary="JS overview", tags=["code"],
                    created_at=datetime.utcnow(), updated_at=datetime.utcnow())
        db.upsert_note(note)
        # In stub mode with no sqlite-vec, vector search returns empty
        results = svc.search("JavaScript", mode="vector")
        if not db.vec_enabled:
            assert results == []

    def test_invalid_mode_raises(self, temp_env):
        repo, db, svc = self._setup(temp_env)
        with pytest.raises(ValueError, match="Unknown search mode"):
            svc.search("test", mode="invalid")

    def test_get_context(self, temp_env):
        repo, db, svc = self._setup(temp_env)
        results = [
            {"id": "1", "title": "Test Note", "summary": "A summary", "score": 0.95, "source": "hybrid"}
        ]
        context = svc.get_context("test query", results, max_notes=3)
        assert "Test Note" in context
        assert "test query" in context
        assert "A summary" in context

    def test_get_context_empty_results(self, temp_env):
        repo, db, svc = self._setup(temp_env)
        context = svc.get_context("query", [], max_notes=3)
        assert context == ""
