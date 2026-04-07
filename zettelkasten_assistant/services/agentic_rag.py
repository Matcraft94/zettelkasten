"""Agentic RAG: autonomous iterative retrieval agent.

An agent that plans, retrieves, evaluates, and iterates until
it has sufficient information to answer a query. Uses the
existing search, query transform, CRAG, and graph services.
"""

from __future__ import annotations
from typing import Dict, List, Optional


class AgenticRAGService:
    """Autonomous retrieval agent that iterates until satisfied.

    Loop:
    1. Plan: decide what to search for
    2. Retrieve: use appropriate search strategy
    3. Evaluate: check if results are sufficient
    4. If not: reformulate and repeat
    5. Synthesize: build final context
    """

    def __init__(self, llm=None, search_svc=None, query_transform=None,
                 crag=None, graph_rag=None):
        self.llm = llm
        self.search_svc = search_svc
        self.query_transform = query_transform
        self.crag = crag
        self.graph_rag = graph_rag

    def search(self, query: str, max_iterations: int = 3,
               top_k: int = 10) -> Dict:
        """Execute agentic retrieval loop.

        Args:
            query: User's question
            max_iterations: Maximum plan-retrieve-evaluate cycles
            top_k: Target number of results

        Returns:
            {'results': [...], 'context': str, 'iterations': int,
             'strategies_used': [...], 'sufficient': bool}
        """
        all_results = {}
        strategies_used = []
        current_query = query
        sufficient = False

        for iteration in range(max_iterations):
            # Plan: decide strategy
            strategy = self._plan_strategy(current_query, iteration)
            strategies_used.append(strategy)

            # Retrieve based on strategy
            new_results = self._execute_strategy(strategy, current_query, top_k)

            # Merge results (dedup, keep best score)
            for r in new_results:
                nid = r.get("id")
                if nid:
                    if nid not in all_results or r.get("score", 0) > all_results[nid].get("score", 0):
                        all_results[nid] = r

            # Evaluate sufficiency
            sufficient = self._evaluate_sufficiency(
                query, list(all_results.values())
            )

            if sufficient or len(all_results) >= top_k:
                break

            # Reformulate for next iteration
            next_query = self._reformulate(query, list(all_results.values()), iteration)
            if next_query:
                current_query = next_query
            else:
                break

        # Build final context
        final = sorted(all_results.values(), key=lambda x: x.get("score", 0), reverse=True)[:top_k]
        context = ""
        if self.search_svc:
            context = self.search_svc.get_context(query, final)

        return {
            "results": final,
            "context": context,
            "iterations": iteration + 1,
            "strategies_used": strategies_used,
            "sufficient": sufficient,
        }

    def _plan_strategy(self, query: str, iteration: int) -> str:
        """Decide which retrieval strategy to use.

        Strategy progression:
        - iteration 0: hybrid search
        - iteration 1: CRAG corrective search
        - iteration 2: graph traversal (broader context)
        """
        strategies = ["hybrid", "corrective", "graph"]
        if iteration < len(strategies):
            return strategies[iteration]
        return "hybrid"

    def _execute_strategy(self, strategy: str, query: str,
                          top_k: int) -> List[Dict]:
        """Execute a specific retrieval strategy."""
        if strategy == "hybrid" and self.search_svc:
            # Try HyDE first
            if self.query_transform:
                self.query_transform.hyde_transform(query)
            return self.search_svc.search(query, top_k=top_k, mode="hybrid")

        elif strategy == "corrective" and self.crag:
            result = self.crag.search_with_correction(query, top_k=top_k, mode="hybrid")
            return result.get("results", [])

        elif strategy == "graph" and self.graph_rag:
            result = self.graph_rag.local_search(query, max_hops=2, max_notes=top_k)
            # Convert graph results to search result format
            return [{"id": n["id"], "title": n["title"],
                     "summary": n.get("summary", ""),
                     "score": 0.5, "source": "graph"}
                    for n in result.get("traversed_notes", [])]

        # Fallback: basic search
        if self.search_svc:
            return self.search_svc.search(query, top_k=top_k, mode="fts")
        return []

    def _evaluate_sufficiency(self, query: str, results: List[Dict]) -> bool:
        """Evaluate if current results are sufficient to answer the query.

        Heuristic: sufficient if we have >= 3 results with non-trivial content.
        LLM can override with nuanced judgment.
        """
        if len(results) >= 5:
            return True

        if self.llm and self.llm.provider != "stub" and results:
            try:
                titles = [r.get("title", "untitled") for r in results[:5]]
                resp = self.llm._chat(
                    system="Given a query and found documents, judge if the documents "
                           "are sufficient to answer the query. Reply ONLY 'yes' or 'no'.",
                    user=f"Query: {query}\nFound documents: {', '.join(titles)}",
                    temperature=0.0,
                    max_tokens=5,
                )
                return resp.strip().lower() == "yes"
            except Exception:
                pass

        return len(results) >= 3

    def _reformulate(self, original_query: str, results: List[Dict],
                     iteration: int) -> Optional[str]:
        """Reformulate query for next iteration based on what's missing."""
        if self.query_transform:
            if iteration == 0:
                return self.query_transform.step_back_transform(original_query)
            else:
                subqueries = self.query_transform.decompose_query(original_query, n_subqueries=1)
                return subqueries[0] if subqueries else None
        return None
