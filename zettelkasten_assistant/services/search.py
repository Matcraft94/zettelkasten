"""Hybrid search service combining FTS5, vector search, and LLM re-ranking."""

from __future__ import annotations
from typing import List, Dict, Optional


class HybridSearchService:
    """Orchestrates hybrid search: query expansion → retrieve → re-rank → context.

    Modes:
    - 'fts': Plain FTS5 keyword search (existing behavior)
    - 'vector': Pure vector/semantic search
    - 'hybrid': FTS5 + vector with RRF fusion (default)
    """

    def __init__(self, db, embeddings, llm=None):
        """
        Args:
            db: ZKDB instance (has .search, .vector_search, .hybrid_search, .vec_enabled)
            embeddings: EmbeddingService instance (has .embed_text, .embed_batch)
            llm: LLMClient instance (optional, for query expansion and re-ranking)
        """
        self.db = db
        self.embeddings = embeddings
        self.llm = llm

    def search(self, query: str, top_k: int = 10, mode: str = "hybrid",
               expand_query: bool = True, rerank: bool = True,
               alpha: float = 0.5) -> List[Dict]:
        """Main search entry point.

        Args:
            query: User's search query
            top_k: Number of results to return
            mode: 'fts', 'vector', or 'hybrid'
            expand_query: Whether to expand query using LLM multi-query
            rerank: Whether to re-rank results with LLM
            alpha: Weight for vector results in hybrid mode (0.5 = balanced)

        Returns:
            List of dicts with: id, title, summary, score, source, snippet
        """
        if mode == "fts":
            return self._fts_search(query, top_k)
        elif mode == "vector":
            return self._vector_search(query, top_k)
        elif mode == "hybrid":
            if not self.db.vec_enabled:
                return self._fts_search(query, top_k)
            return self._hybrid_search(query, top_k, expand_query, rerank, alpha)
        else:
            raise ValueError(f"Unknown search mode: {mode}")

    def _fts_search(self, query: str, top_k: int) -> List[Dict]:
        """Plain FTS5 search (existing behavior)."""
        results = self.db.search(query)
        return [{"id": r["id"], "title": r["title"], "summary": "", "score": 0.0,
                 "source": "fts", "snippet": r.get("snippet", "")} for r in results[:top_k]]

    def _vector_search(self, query: str, top_k: int) -> List[Dict]:
        """Pure vector/semantic search."""
        query_vector = self.embeddings.embed_text(query)
        results = self.db.vector_search(query_vector, top_k)
        return [{"id": r["id"], "title": r["title"], "summary": r.get("summary", ""),
                 "score": r.get("distance", 0.0), "source": "vector", "snippet": ""}
                for r in results]

    def _hybrid_search(self, query: str, top_k: int, expand_query: bool,
                       rerank: bool, alpha: float) -> List[Dict]:
        """Hybrid search: expand → retrieve (RRF) → re-rank."""
        # Step 1: Query expansion
        queries = [query]
        if expand_query and self.llm and self.llm.provider != "stub":
            expanded = self._expand_query(query)
            queries.extend(expanded)

        # Step 2: Retrieve from all queries
        query_vector = self.embeddings.embed_text(query)
        all_results = {}

        for q in queries:
            try:
                results = self.db.hybrid_search(q, query_vector, top_k=top_k * 2, alpha=alpha)
                for r in results:
                    nid = r["id"]
                    if nid in all_results:
                        # Take best score across queries
                        all_results[nid]["score"] = max(all_results[nid]["score"], r["score"])
                    else:
                        all_results[nid] = r
            except Exception:
                # If a specific query fails (e.g., FTS5 syntax), skip it
                continue

        results = sorted(all_results.values(), key=lambda x: x.get("score", 0), reverse=True)[:top_k * 2]

        # Step 3: LLM re-ranking
        if rerank and self.llm and self.llm.provider != "stub" and results:
            results = self._rerank(query, results, top_k)

        return results[:top_k]

    def _expand_query(self, query: str, n_variants: int = 2) -> List[str]:
        """Generate query reformulations using LLM for multi-query retrieval."""
        try:
            resp = self.llm._chat(
                system=f"Generate {n_variants} alternative search queries for finding relevant documents. "
                       "Each query should use different vocabulary but seek the same information. "
                       "Return ONLY the queries, one per line, no numbering or explanation.",
                user=f"Original query: {query}",
                temperature=0.7,
                max_tokens=150,
            )
            variants = [line.strip() for line in resp.split("\n") if line.strip()]
            return variants[:n_variants]
        except Exception:
            return []

    def _rerank(self, query: str, results: List[Dict], top_k: int) -> List[Dict]:
        """Re-rank search results by relevance using LLM."""
        if not results:
            return results

        # Build compact representation for LLM
        candidates = []
        for i, r in enumerate(results[:20]):  # cap at 20 for token efficiency
            candidates.append(f"[{i}] {r['title']} | {(r.get('summary') or '')[:100]}")

        candidates_text = "\n".join(candidates)

        try:
            resp = self.llm._chat(
                system="You are a search relevance judge. Given a query and candidate results, "
                       "rank them by relevance. Return ONLY comma-separated indices of the most "
                       "relevant results in order, most relevant first. No explanation.",
                user=f"Query: {query}\n\nCandidates:\n{candidates_text}",
                temperature=0.1,
                max_tokens=200,
            )
            # Parse ranked indices
            indices = []
            for token in resp.split(","):
                token = token.strip()
                try:
                    idx = int(token)
                    if 0 <= idx < len(results):
                        indices.append(idx)
                except ValueError:
                    continue

            # Reorder results
            reranked = [results[i] for i in indices]
            # Add any remaining results not in LLM ranking
            seen = set(indices)
            for i, r in enumerate(results):
                if i not in seen:
                    reranked.append(r)
            return reranked
        except Exception:
            return results

    def get_context(self, query: str, results: List[Dict], max_notes: int = 5) -> str:
        """Build enriched context string from search results for LLM injection.

        Returns formatted text with top search results suitable for prepending
        to an LLM prompt as retrieved context.
        """
        if not results:
            return ""
        lines = [f"Query: {query}", "", "Retrieved relevant notes:", ""]
        for i, r in enumerate(results[:max_notes]):
            lines.append(f"## [{i+1}] {r['title']}")
            if r.get("summary"):
                lines.append(f"Summary: {r['summary']}")
            lines.append(f"ID: {r['id']}")
            lines.append(f"Relevance: {r.get('source', 'unknown')} (score: {r.get('score', 0):.4f})")
            lines.append("")
        return "\n".join(lines)
