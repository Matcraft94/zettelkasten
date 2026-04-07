"""Tests for medium-priority features: communities, HyDE, CRAG, RAPTOR."""

from datetime import datetime
import pytest

from zettelkasten_assistant.models.note import Note
from zettelkasten_assistant.services.communities import CommunityService
from zettelkasten_assistant.services.query_transform import QueryTransformService
from zettelkasten_assistant.services.crag import CRAGService
from zettelkasten_assistant.services.raptor import RAPTORService
from zettelkasten_assistant.services.embeddings import EmbeddingService
from zettelkasten_assistant.services.search import HybridSearchService
from zettelkasten_assistant.services.llm import LLMClient
from zettelkasten_assistant.storage.database import ZKDB
from zettelkasten_assistant.storage.repository import NoteRepository


def _make_note(note_id, title, body, tags=None):
    return Note(
        id=note_id, title=title, body=body, summary=body[:60],
        tags=tags or [], links=[],
        created_at=datetime.utcnow(), updated_at=datetime.utcnow()
    )


def _setup_linked_notes(db):
    """Create a small graph of linked notes for testing."""
    notes = [
        _make_note("n1", "Quantum Entanglement", "Spooky action at a distance in quantum physics"),
        _make_note("n2", "Wave Function Collapse", "Measurement causes superposition to collapse"),
        _make_note("n3", "Schrödinger Equation", "Describes quantum state evolution over time"),
        _make_note("n4", "General Relativity", "Gravity as curvature of spacetime"),
        _make_note("n5", "Special Relativity", "Speed of light is constant in all frames"),
        _make_note("n6", "Cooking Pasta", "Boil water add salt and pasta for 10 minutes"),
    ]
    for n in notes:
        db.upsert_note(n)
    # Create links: quantum cluster
    db.conn.execute("INSERT INTO link(source_id,target_id,type,inverse_type) VALUES('n1','n2','related','related')")
    db.conn.execute("INSERT INTO link(source_id,target_id,type,inverse_type) VALUES('n2','n3','related','related')")
    db.conn.execute("INSERT INTO link(source_id,target_id,type,inverse_type) VALUES('n1','n3','supports','is_supported_by')")
    # relativity cluster
    db.conn.execute("INSERT INTO link(source_id,target_id,type,inverse_type) VALUES('n4','n5','related','related')")
    db.conn.commit()
    return notes


# ---- CommunityService tests ----

class TestCommunityService:
    def test_detect_communities_returns_list(self, temp_env):
        db = ZKDB(temp_env["db"] / "zk.db")
        _setup_linked_notes(db)
        svc = CommunityService(db=db)
        communities = svc.detect_communities(min_size=2)
        assert isinstance(communities, list)
        # Should have at least 2 communities (quantum + relativity)
        assert len(communities) >= 2

    def test_community_has_required_fields(self, temp_env):
        db = ZKDB(temp_env["db"] / "zk.db")
        _setup_linked_notes(db)
        svc = CommunityService(db=db)
        communities = svc.detect_communities(min_size=2)
        for c in communities:
            assert "id" in c
            assert "label" in c
            assert "notes" in c
            assert "size" in c
            assert c["size"] >= 2

    def test_empty_db_returns_no_communities(self, temp_env):
        db = ZKDB(temp_env["db"] / "zk.db")
        svc = CommunityService(db=db)
        communities = svc.detect_communities()
        assert communities == []

    def test_get_note_community(self, temp_env):
        db = ZKDB(temp_env["db"] / "zk.db")
        _setup_linked_notes(db)
        svc = CommunityService(db=db)
        result = svc.get_note_community("n1")
        assert result is not None
        assert "n1" in result["notes"]

    def test_get_community_summary(self, temp_env):
        db = ZKDB(temp_env["db"] / "zk.db")
        _setup_linked_notes(db)
        svc = CommunityService(db=db)
        communities = svc.detect_communities(min_size=2)
        summary = svc.get_community_summary(communities[0]["id"])
        assert "notes_info" in summary
        assert "internal_links" in summary
        assert "cohesion" in summary


# ---- QueryTransformService tests ----

class TestQueryTransformService:
    def test_hyde_returns_structure(self):
        llm = LLMClient(provider="stub")
        emb = EmbeddingService(provider="stub", dimensions=32)
        svc = QueryTransformService(llm=llm, embeddings=emb)
        result = svc.hyde_transform("what is quantum entanglement?")
        assert "query" in result
        assert "hypothetical_docs" in result
        assert "embedding" in result
        assert len(result["embedding"]) == 32

    def test_step_back_returns_string(self):
        llm = LLMClient(provider="stub")
        svc = QueryTransformService(llm=llm)
        result = svc.step_back_transform("how does photosynthesis work?")
        assert isinstance(result, str)
        # In stub mode, returns original query
        assert result == "how does photosynthesis work?"

    def test_decompose_returns_list(self):
        llm = LLMClient(provider="stub")
        svc = QueryTransformService(llm=llm)
        result = svc.decompose_query("complex query about physics")
        assert isinstance(result, list)
        assert len(result) >= 1

    def test_hyde_without_llm(self):
        emb = EmbeddingService(provider="stub", dimensions=16)
        svc = QueryTransformService(llm=None, embeddings=emb)
        result = svc.hyde_transform("test query")
        assert len(result["embedding"]) == 16
        assert result["hypothetical_docs"] == []


# ---- CRAGService tests ----

class TestCRAGService:
    def _setup(self, temp_env):
        db = ZKDB(temp_env["db"] / "zk.db")
        emb = EmbeddingService(provider="stub", dimensions=32)
        llm = LLMClient(provider="stub")
        search_svc = HybridSearchService(db=db, embeddings=emb, llm=llm)
        crag_svc = CRAGService(llm=llm, search_svc=search_svc)
        return db, crag_svc

    def test_corrective_search_returns_structure(self, temp_env):
        db, svc = self._setup(temp_env)
        note = _make_note("c1", "Test Note", "Some content about testing")
        db.upsert_note(note)
        result = svc.search_with_correction("test", top_k=5)
        assert "results" in result
        assert "attempts" in result
        assert "corrected" in result
        assert "grades" in result

    def test_corrective_search_no_results(self, temp_env):
        db, svc = self._setup(temp_env)
        result = svc.search_with_correction("nonexistent topic xyz")
        assert result["results"] == []

    def test_stub_mode_marks_all_relevant(self, temp_env):
        db, svc = self._setup(temp_env)
        note = _make_note("c2", "Python", "Programming language for data science")
        db.upsert_note(note)
        result = svc.search_with_correction("python", top_k=5, mode="fts")
        # In stub mode, all results are graded as relevant
        for grade in result["grades"]:
            assert grade["relevant"] is True


# ---- RAPTORService tests ----

class TestRAPTORService:
    def test_build_tree_returns_structure(self, temp_env):
        db = ZKDB(temp_env["db"] / "zk.db")
        _setup_linked_notes(db)
        llm = LLMClient(provider="stub")
        comm_svc = CommunityService(db=db)
        raptor = RAPTORService(db=db, llm=llm, communities=comm_svc)
        tree = raptor.build_tree(max_levels=2)
        assert "levels" in tree
        assert "total_summaries" in tree
        assert len(tree["levels"]) >= 1
        # Level 0 should have note summaries
        assert tree["levels"][0]["level"] == 0

    def test_build_tree_empty_db(self, temp_env):
        db = ZKDB(temp_env["db"] / "zk.db")
        llm = LLMClient(provider="stub")
        raptor = RAPTORService(db=db, llm=llm, communities=CommunityService(db=db))
        tree = raptor.build_tree()
        assert tree["total_summaries"] == 0

    def test_get_relevant_summaries(self, temp_env):
        db = ZKDB(temp_env["db"] / "zk.db")
        _setup_linked_notes(db)
        llm = LLMClient(provider="stub")
        raptor = RAPTORService(db=db, llm=llm, communities=CommunityService(db=db))
        results = raptor.get_relevant_summaries("quantum physics")
        assert isinstance(results, list)

    def test_build_tree_without_communities(self, temp_env):
        db = ZKDB(temp_env["db"] / "zk.db")
        raptor = RAPTORService(db=db, llm=None, communities=None)
        tree = raptor.build_tree()
        assert tree == {"levels": [], "total_summaries": 0}
