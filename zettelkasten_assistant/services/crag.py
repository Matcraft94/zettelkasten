"""CRAG (Corrective Retrieval Augmented Generation) feedback loop.

Evaluates retrieval quality and triggers corrective actions when
results are insufficient: query reformulation, web-style fallback,
or multi-strategy retrieval.
"""

from __future__ import annotations
from typing import List, Dict, Optional


class CRAGService:
    """Evaluates and corrects retrieval quality.

    Flow:
    1. Grade retrieved documents for relevance to the query
    2. If relevant → pass through
    3. If not relevant → reformulate query and re-retrieve
    4. Repeat up to max_attempts times
    """

    def __init__(self, llm=None, search_svc=None):
        """
        Args:
            llm: LLMClient instance for grading and reformulation
            search_svc: HybridSearchService for re-retrieval
        """
        self.llm = llm
        self.search_svc = search_svc

    def search_with_correction(self, query: str, top_k: int = 10,
                               mode: str = "hybrid",
                               max_attempts: int = 2,
                               relevance_threshold: float = 0.5,
                               alpha: float = 0.5) -> Dict:
        """Search with automatic correction for poor retrieval.

        Args:
            query: User's search query
            top_k: Number of results desired
            mode: Search mode ('fts', 'vector', 'hybrid')
            max_attempts: Maximum retrieval attempts before giving up
            relevance_threshold: Minimum fraction of results that must be relevant
            alpha: Weight for vector results in hybrid mode

        Returns:
            {'results': [...], 'attempts': int, 'corrected': bool, 'grades': [...]}
        """
        all_results = []
        all_grades = []
        corrected = False
        current_query = query

        for attempt in range(max_attempts):
            # Retrieve
            results = self.search_svc.search(
                current_query, top_k=top_k, mode=mode, alpha=alpha
            )
            if not results:
                break

            # Grade relevance
            grades = self._grade_documents(current_query, results)
            all_grades.extend(grades)

            # Filter to relevant results
            relevant = [r for r, g in zip(results, grades) if g.get("relevant", True)]
            all_results.extend(relevant)

            # Check if we have enough relevant results
            relevance_rate = len(relevant) / max(len(results), 1)
            if relevance_rate >= relevance_threshold:
                break

            # Correct: reformulate query
            corrected = True
            current_query = self._reformulate_query(query, results, grades)
            if not current_query:
                break

        # Deduplicate by note id
        seen = set()
        unique = []
        for r in all_results:
            if r.get("id") not in seen:
                seen.add(r["id"])
                unique.append(r)

        return {
            "results": unique[:top_k],
            "attempts": attempt + 1 if results else 0,
            "corrected": corrected,
            "grades": all_grades,
        }

    def _grade_documents(self, query: str, results: List[Dict]) -> List[Dict]:
        """Grade each result for relevance to the query using LLM.

        Returns list of {'relevant': bool, 'reason': str} for each result.
        """
        if not self.llm or self.llm.provider == "stub":
            # Stub: assume all are relevant
            return [{"relevant": True, "reason": "stub: no grading"}] * len(results)

        if not results:
            return []

        # Batch grade for efficiency
        candidates = []
        for i, r in enumerate(results[:15]):
            title = r.get("title", "")
            summary = (r.get("summary") or "")[:120]
            candidates.append(f"[{i}] {title}: {summary}")

        candidates_text = "\n".join(candidates)

        try:
            resp = self.llm._chat(
                system="You are a retrieval quality evaluator. For each candidate, "
                       "judge if it is relevant to the query. Output ONLY a comma-separated "
                       "list of 'Y' (relevant) or 'N' (not relevant), one per candidate. "
                       "Example: Y,Y,N,Y,N",
                user=f"Query: {query}\n\nCandidates:\n{candidates_text}",
                temperature=0.1,
                max_tokens=100,
            )
            # Parse Y/N responses
            tokens = [t.strip().upper() for t in resp.split(",")]
            grades = []
            for i, r in enumerate(results):
                if i < len(tokens):
                    relevant = tokens[i] == "Y"
                    grades.append({"relevant": relevant, "reason": "llm graded"})
                else:
                    grades.append({"relevant": True, "reason": "ungraded"})
            return grades
        except Exception:
            return [{"relevant": True, "reason": "grading failed"}] * len(results)

    def _reformulate_query(self, original_query: str, results: List[Dict],
                           grades: List[Dict]) -> Optional[str]:
        """Generate a reformulated query when retrieval was poor.

        Analyzes what went wrong and generates an improved query.
        """
        if not self.llm or self.llm.provider == "stub":
            return None

        # Describe the failed results to help LLM reformulate
        failed = []
        for r, g in zip(results[:5], grades[:5]):
            if not g.get("relevant", True):
                failed.append(f"- {r.get('title', 'untitled')}")

        failed_text = "\n".join(failed) if failed else "No clearly irrelevant results"

        try:
            reformulated = self.llm._chat(
                system="You are a search query optimizer. The original query returned "
                       "mostly irrelevant results. Generate a better query using different "
                       "vocabulary, synonyms, or a broader/narrower scope. "
                       "Return ONLY the new query, nothing else.",
                user=f"Original query: {original_query}\n\n"
                     f"Irrelevant results found:\n{failed_text}",
                temperature=0.5,
                max_tokens=100,
            )
            return reformulated.strip() if reformulated.strip() else None
        except Exception:
            return None
