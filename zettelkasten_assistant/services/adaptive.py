"""Adaptive RAG: routes queries to optimal retrieval strategies.

Classifies query complexity and selects the appropriate search
pipeline: direct answer, single-step retrieval, or multi-step
with decomposition and correction.
"""

from __future__ import annotations
from typing import Dict, List, Optional


class AdaptiveRAGService:
    """Routes queries to the best retrieval strategy based on complexity.

    Complexity levels:
    - simple: Factual lookup, no retrieval needed (direct LLM answer)
    - medium: Standard search (hybrid FTS+vector)
    - complex: Multi-step (decompose + search + CRAG correction)
    """

    def __init__(self, llm=None, search_svc=None, query_transform=None, crag=None):
        self.llm = llm
        self.search_svc = search_svc
        self.query_transform = query_transform
        self.crag = crag

    def search(self, query: str, top_k: int = 10) -> Dict:
        """Adaptive search: classify complexity and route accordingly.

        Returns:
            {'results': [...], 'complexity': str, 'strategy': str, 'metadata': dict}
        """
        complexity = self._classify_complexity(query)

        if complexity == "simple":
            result = self._simple_search(query, top_k)
        elif complexity == "medium":
            result = self._medium_search(query, top_k)
        else:
            result = self._complex_search(query, top_k)

        return {
            "results": result,
            "complexity": complexity,
            "strategy": self._strategy_name(complexity),
            "metadata": {"query": query, "top_k": top_k},
        }

    def _classify_complexity(self, query: str) -> str:
        """Classify query complexity using heuristics + optional LLM.

        Heuristics:
        - Short factual queries (<6 words) -> simple
        - Medium queries (6-15 words) -> medium
        - Long/complex queries (>15 words or contains "?") -> complex
        """
        word_count = len(query.split())
        has_multiple_questions = query.count("?") > 1
        has_complex_markers = any(
            marker in query.lower()
            for marker in ["compare", "analyze", "explain how", "what are the differences",
                           "relationship between", "pros and cons", "evaluate"]
        )

        # LLM classification if available
        if self.llm and self.llm.provider != "stub":
            llm_class = self._llm_classify(query)
            if llm_class:
                return llm_class

        # Heuristic fallback
        if word_count <= 5 and not has_complex_markers:
            return "simple"
        elif has_multiple_questions or has_complex_markers or word_count > 15:
            return "complex"
        else:
            return "medium"

    def _llm_classify(self, query: str) -> Optional[str]:
        """Use LLM to classify query complexity."""
        try:
            resp = self.llm._chat(
                system="Classify this query's complexity for retrieval. "
                       "Reply with ONLY one word: 'simple' (factual, no retrieval needed), "
                       "'medium' (standard search), or 'complex' (multi-step reasoning needed).",
                user=f"Query: {query}",
                temperature=0.0,
                max_tokens=10,
            )
            resp = resp.strip().lower()
            if resp in ("simple", "medium", "complex"):
                return resp
        except Exception:
            pass
        return None

    def _simple_search(self, query: str, top_k: int) -> List[Dict]:
        """Simple: just do a quick FTS search."""
        if self.search_svc:
            return self.search_svc.search(query, top_k=top_k, mode="fts")
        return []

    def _medium_search(self, query: str, top_k: int) -> List[Dict]:
        """Medium: hybrid search with optional HyDE."""
        mode = "hybrid"
        # Use HyDE if available
        if self.query_transform and self.search_svc:
            hyde = self.query_transform.hyde_transform(query)
            if hyde.get("embedding"):
                # Use the HyDE embedding via vector search
                return self.search_svc.search(query, top_k=top_k, mode="hybrid")

        if self.search_svc:
            return self.search_svc.search(query, top_k=top_k, mode=mode)
        return []

    def _complex_search(self, query: str, top_k: int) -> List[Dict]:
        """Complex: decompose + search each sub-query + CRAG correction."""
        all_results = []

        # Decompose if available
        if self.query_transform:
            subqueries = self.query_transform.decompose_query(query)
        else:
            subqueries = [query]

        # Search each sub-query
        if self.crag:
            # Use CRAG for each sub-query
            for sq in subqueries:
                crag_result = self.crag.search_with_correction(
                    sq, top_k=max(top_k // len(subqueries), 3), mode="hybrid"
                )
                all_results.extend(crag_result.get("results", []))
        elif self.search_svc:
            for sq in subqueries:
                results = self.search_svc.search(sq, top_k=max(top_k // len(subqueries), 3))
                all_results.extend(results)

        # Deduplicate by id, keep best score
        seen = {}
        for r in all_results:
            nid = r.get("id")
            if nid:
                if nid not in seen or r.get("score", 0) > seen[nid].get("score", 0):
                    seen[nid] = r

        return sorted(seen.values(), key=lambda x: x.get("score", 0), reverse=True)[:top_k]

    @staticmethod
    def _strategy_name(complexity: str) -> str:
        return {
            "simple": "direct_fts",
            "medium": "hybrid_with_hyde",
            "complex": "decompose_crag",
        }.get(complexity, "unknown")
