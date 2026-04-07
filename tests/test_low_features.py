"""Tests for low-priority features: AdaptiveRAG, GraphRAG, AgenticRAG."""

from datetime import datetime

from zettelkasten_assistant.models.note import Note
from zettelkasten_assistant.services.adaptive import AdaptiveRAGService
from zettelkasten_assistant.services.agentic_rag import AgenticRAGService
from zettelkasten_assistant.services.communities import CommunityService
from zettelkasten_assistant.services.crag import CRAGService
from zettelkasten_assistant.services.embeddings import EmbeddingService
from zettelkasten_assistant.services.graph_rag import GraphRAGService
from zettelkasten_assistant.services.llm import LLMClient
from zettelkasten_assistant.services.query_transform import QueryTransformService
from zettelkasten_assistant.services.search import HybridSearchService
from zettelkasten_assistant.storage.database import ZKDB
from zettelkasten_assistant.storage.repository import NoteRepository


def _make_note(note_id, title, body, tags=None, links=None):
    return Note(
        id=note_id, title=title, body=body, summary=body[:60],
        tags=tags or [], links=links or [],
        created_at=datetime.utcnow(), updated_at=datetime.utcnow(),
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
    # quantum cluster
    db.conn.execute(
        "INSERT INTO link(source_id,target_id,type,inverse_type) VALUES('n1','n2','related','related')"
    )
    db.conn.execute(
        "INSERT INTO link(source_id,target_id,type,inverse_type) VALUES('n2','n3','related','related')"
    )
    db.conn.execute(
        "INSERT INTO link(source_id,target_id,type,inverse_type) VALUES('n1','n3','supports','is_supported_by')"
    )
    # relativity cluster
    db.conn.execute(
        "INSERT INTO link(source_id,target_id,type,inverse_type) VALUES('n4','n5','related','related')"
    )
    db.conn.commit()
    return notes


# ============================================================
# AdaptiveRAGService tests
# ============================================================

class TestAdaptiveRAGComplexity:
    """Verify complexity classification heuristics in stub mode."""

    def _svc(self):
        return AdaptiveRAGService(llm=LLMClient(provider="stub"))

    def test_short_factual_is_simple(self):
        svc = self._svc()
        assert svc._classify_complexity("what is entropy") == "simple"

    def test_medium_length_is_medium(self):
        svc = self._svc()
        # 8 words, no complex markers
        assert svc._classify_complexity(
            "how does wave function collapse relate to measurement"
        ) == "medium"

    def test_long_query_is_complex(self):
        svc = self._svc()
        query = " ".join(["word"] * 16)  # 16 words > 15 threshold
        assert svc._classify_complexity(query) == "complex"

    def test_multiple_questions_is_complex(self):
        svc = self._svc()
        assert svc._classify_complexity(
            "what is entanglement? how does it work?"
        ) == "complex"

    def test_complex_markers_trigger_complex(self):
        svc = self._svc()
        assert svc._classify_complexity("compare quantum and classical mechanics") == "complex"
        assert svc._classify_complexity("analyze the double slit experiment results") == "complex"
        assert svc._classify_complexity("explain how photosynthesis converts light to energy") == "complex"

    def test_stub_uses_heuristics_not_llm(self):
        svc = self._svc()
        # Even though LLM is set, stub provider skips LLM classification
        complexity = svc._classify_complexity("what is entropy")
        assert complexity == "simple"

    def test_classify_returns_valid_level(self):
        svc = self._svc()
        for query in [
            "entropy",
            "how does quantum tunneling work in semiconductors",
            "compare and evaluate the pros and cons of string theory vs loop quantum gravity for quantum gravity",
        ]:
            assert svc._classify_complexity(query) in ("simple", "medium", "complex")


class TestAdaptiveRAGRouting:
    """Verify that search routes to the correct strategy."""

    def _setup(self, temp_env):
        db = ZKDB(temp_env["db"] / "zk.db")
        emb = EmbeddingService(provider="stub", dimensions=32)
        llm = LLMClient(provider="stub")
        search_svc = HybridSearchService(db=db, embeddings=emb, llm=llm)
        qt = QueryTransformService(llm=llm, embeddings=emb)
        crag = CRAGService(llm=llm, search_svc=search_svc)
        svc = AdaptiveRAGService(llm=llm, search_svc=search_svc,
                                 query_transform=qt, crag=crag)
        return db, svc

    def test_simple_query_routes_to_direct_fts(self, temp_env):
        db, svc = self._setup(temp_env)
        db.upsert_note(_make_note("a1", "Entropy", "Measure of disorder"))
        result = svc.search("entropy", top_k=5)
        assert result["complexity"] == "simple"
        assert result["strategy"] == "direct_fts"

    def test_medium_query_routes_to_hybrid_with_hyde(self, temp_env):
        db, svc = self._setup(temp_env)
        db.upsert_note(_make_note("a2", "Quantum Mechanics", "Physics of small things"))
        # 7 words, no complex markers => medium
        result = svc.search("how does quantum mechanics explain particle behavior", top_k=5)
        assert result["complexity"] == "medium"
        assert result["strategy"] == "hybrid_with_hyde"

    def test_complex_query_routes_to_decompose_crag(self, temp_env):
        db, svc = self._setup(temp_env)
        db.upsert_note(_make_note("a3", "Physics", "The study of matter and energy"))
        result = svc.search(
            "compare and evaluate the differences between general relativity and quantum mechanics",
            top_k=5,
        )
        assert result["complexity"] == "complex"
        assert result["strategy"] == "decompose_crag"

    def test_search_return_shape(self, temp_env):
        db, svc = self._setup(temp_env)
        result = svc.search("test query", top_k=5)
        assert "results" in result
        assert "complexity" in result
        assert "strategy" in result
        assert "metadata" in result
        assert result["metadata"]["query"] == "test query"
        assert result["metadata"]["top_k"] == 5

    def test_strategy_name_mapping(self):
        assert AdaptiveRAGService._strategy_name("simple") == "direct_fts"
        assert AdaptiveRAGService._strategy_name("medium") == "hybrid_with_hyde"
        assert AdaptiveRAGService._strategy_name("complex") == "decompose_crag"
        assert AdaptiveRAGService._strategy_name("unknown") == "unknown"

    def test_no_deps_returns_empty_results(self):
        svc = AdaptiveRAGService(llm=None, search_svc=None,
                                 query_transform=None, crag=None)
        result = svc.search("anything", top_k=5)
        assert result["results"] == []
        assert result["complexity"] in ("simple", "medium", "complex")


# ============================================================
# GraphRAGService tests
# ============================================================

class TestGraphRAGLocalSearch:
    """Verify GraphRAG local_search returns nearby notes via traversal."""

    def _setup(self, temp_env):
        db = ZKDB(temp_env["db"] / "zk.db")
        _setup_linked_notes(db)
        llm = LLMClient(provider="stub")
        emb = EmbeddingService(provider="stub", dimensions=32)
        search_svc = HybridSearchService(db=db, embeddings=emb, llm=llm)
        svc = GraphRAGService(db=db, llm=llm, search_svc=search_svc)
        return db, svc

    def test_local_search_returns_nearby_notes(self, temp_env):
        db, svc = self._setup(temp_env)
        result = svc.local_search("quantum entanglement", max_hops=2, max_notes=10)
        assert len(result["traversed_notes"]) >= 1
        # Should find at least the seed and its direct neighbors
        ids = {n["id"] for n in result["traversed_notes"]}
        assert "n1" in ids  # seed note

    def test_local_search_returns_seed_notes(self, temp_env):
        db, svc = self._setup(temp_env)
        result = svc.local_search("quantum")
        assert len(result["seed_notes"]) >= 1

    def test_local_search_includes_graph_stats(self, temp_env):
        db, svc = self._setup(temp_env)
        result = svc.local_search("quantum", max_hops=2)
        stats = result["graph_stats"]
        assert stats["nodes"] > 0
        assert stats["edges"] > 0
        assert stats["hops_used"] >= 1

    def test_local_search_bfs_hops(self, temp_env):
        db, svc = self._setup(temp_env)
        result = svc.local_search("quantum", max_hops=2, max_notes=15)
        ids = {n["id"] for n in result["traversed_notes"]}
        # n1 -> n2, n3 (hop 1); n2 -> n3 (hop 2, already visited)
        assert "n1" in ids
        assert "n2" in ids
        assert "n3" in ids

    def test_local_search_no_seeds(self, temp_env):
        db = ZKDB(temp_env["db"] / "zk.db")
        svc = GraphRAGService(db=db)
        result = svc.local_search("nonexistent topic xyz", max_hops=2)
        assert result["traversed_notes"] == []
        assert result["seed_notes"] == []
        assert result["graph_stats"]["nodes"] == 0

    def test_local_search_respects_max_notes(self, temp_env):
        db, svc = self._setup(temp_env)
        result = svc.local_search("quantum", max_hops=2, max_notes=2)
        assert len(result["traversed_notes"]) <= 2


class TestGraphRAGFTSFallback:
    """Verify GraphRAG falls back to FTS when no communities are available."""

    def test_global_search_without_communities_returns_empty(self, temp_env):
        db = ZKDB(temp_env["db"] / "zk.db")
        svc = GraphRAGService(db=db, communities=None)
        result = svc.global_search("quantum physics")
        assert result["communities"] == []
        assert result["context"] == ""

    def test_find_seeds_falls_back_to_db_search(self, temp_env):
        db = ZKDB(temp_env["db"] / "zk.db")
        _setup_linked_notes(db)
        # No search_svc provided => uses db.search directly
        svc = GraphRAGService(db=db, search_svc=None)
        seeds = svc._find_seeds("quantum", max_seeds=3)
        assert len(seeds) >= 1
        assert all("id" in s and "title" in s for s in seeds)

    def test_global_search_with_communities(self, temp_env):
        db = ZKDB(temp_env["db"] / "zk.db")
        _setup_linked_notes(db)
        comm_svc = CommunityService(db=db)
        svc = GraphRAGService(db=db, communities=comm_svc)
        result = svc.global_search("quantum")
        assert isinstance(result["communities"], list)
        assert isinstance(result["context"], str)


# ============================================================
# AgenticRAGService tests
# ============================================================

class TestAgenticRAGStubMode:
    """Verify AgenticRAG returns results in stub mode without real LLM calls."""

    def _setup(self, temp_env):
        db = ZKDB(temp_env["db"] / "zk.db")
        _setup_linked_notes(db)
        llm = LLMClient(provider="stub")
        emb = EmbeddingService(provider="stub", dimensions=32)
        search_svc = HybridSearchService(db=db, embeddings=emb, llm=llm)
        qt = QueryTransformService(llm=llm, embeddings=emb)
        crag = CRAGService(llm=llm, search_svc=search_svc)
        graph_rag = GraphRAGService(db=db, llm=llm, search_svc=search_svc)
        svc = AgenticRAGService(
            llm=llm, search_svc=search_svc,
            query_transform=qt, crag=crag, graph_rag=graph_rag,
        )
        return db, svc

    def test_returns_results_in_stub_mode(self, temp_env):
        db, svc = self._setup(temp_env)
        result = svc.search("quantum", max_iterations=3, top_k=10)
        assert "results" in result
        assert isinstance(result["results"], list)

    def test_returns_required_fields(self, temp_env):
        db, svc = self._setup(temp_env)
        result = svc.search("quantum")
        assert "results" in result
        assert "context" in result
        assert "iterations" in result
        assert "strategies_used" in result
        assert "sufficient" in result

    def test_iterations_is_positive(self, temp_env):
        db, svc = self._setup(temp_env)
        result = svc.search("quantum", max_iterations=3)
        assert result["iterations"] >= 1

    def test_strategy_progression(self, temp_env):
        db, svc = self._setup(temp_env)
        result = svc.search("quantum", max_iterations=3, top_k=1)
        strategies = result["strategies_used"]
        assert strategies[0] == "hybrid"
        if len(strategies) > 1:
            assert strategies[1] == "corrective"
        if len(strategies) > 2:
            assert strategies[2] == "graph"

    def test_no_deps_returns_empty(self):
        svc = AgenticRAGService(
            llm=None, search_svc=None,
            query_transform=None, crag=None, graph_rag=None,
        )
        result = svc.search("anything", max_iterations=3)
        assert result["results"] == []
        assert result["iterations"] >= 1


class TestAgenticRAGDeduplication:
    """Verify AgenticRAG deduplicates results across iterations."""

    def _make_result(self, note_id, title, score):
        return {"id": note_id, "title": title, "score": score, "source": "test"}

    def test_dedup_keeps_best_score(self):
        svc = AgenticRAGService(
            llm=None, search_svc=None,
            query_transform=None, crag=None, graph_rag=None,
        )
        # Simulate the merge loop from the search method
        all_results = {}
        batch1 = [
            self._make_result("n1", "Note A", 0.8),
            self._make_result("n2", "Note B", 0.5),
        ]
        batch2 = [
            self._make_result("n1", "Note A", 0.9),  # duplicate with higher score
            self._make_result("n3", "Note C", 0.7),
        ]
        for batch in (batch1, batch2):
            for r in batch:
                nid = r.get("id")
                if nid not in all_results or r.get("score", 0) > all_results[nid].get("score", 0):
                    all_results[nid] = r

        assert len(all_results) == 3
        assert all_results["n1"]["score"] == 0.9  # kept the higher score
        assert all_results["n2"]["score"] == 0.5
        assert all_results["n3"]["score"] == 0.7

    def test_dedup_across_strategies(self, temp_env):
        """Full integration: search returns unique notes even across multiple iterations."""
        db = ZKDB(temp_env["db"] / "zk.db")
        _setup_linked_notes(db)
        llm = LLMClient(provider="stub")
        emb = EmbeddingService(provider="stub", dimensions=32)
        search_svc = HybridSearchService(db=db, embeddings=emb, llm=llm)
        crag = CRAGService(llm=llm, search_svc=search_svc)
        graph_rag = GraphRAGService(db=db, llm=llm, search_svc=search_svc)
        svc = AgenticRAGService(
            llm=llm, search_svc=search_svc,
            query_transform=None, crag=crag, graph_rag=graph_rag,
        )
        result = svc.search("quantum", max_iterations=3, top_k=10)
        ids = [r["id"] for r in result["results"]]
        assert len(ids) == len(set(ids)), f"Duplicates found: {ids}"

    def test_sufficiency_with_five_results(self):
        svc = AgenticRAGService(llm=None, search_svc=None)
        results = [{"id": str(i), "title": f"Note {i}", "score": 0.5} for i in range(5)]
        assert svc._evaluate_sufficiency("test query", results) is True

    def test_sufficiency_with_three_results(self):
        svc = AgenticRAGService(llm=LLMClient(provider="stub"), search_svc=None)
        results = [{"id": str(i), "title": f"Note {i}", "score": 0.5} for i in range(3)]
        # 3 results, stub mode => heuristic returns True (len >= 3)
        assert svc._evaluate_sufficiency("test query", results) is True

    def test_sufficiency_with_fewer_than_three(self):
        svc = AgenticRAGService(llm=LLMClient(provider="stub"), search_svc=None)
        results = [{"id": "1", "title": "Note 1", "score": 0.5}]
        assert svc._evaluate_sufficiency("test query", results) is False
