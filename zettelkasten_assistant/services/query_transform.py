"""Query transformation techniques for improved retrieval.

Implements HyDE (Hypothetical Document Embeddings) and other query
transformation strategies to bridge the vocabulary gap between
user queries and document content.
"""

from __future__ import annotations
from typing import List, Dict, Optional


class QueryTransformService:
    """Transforms queries to improve retrieval quality.

    Strategies:
    - HyDE: Generate a hypothetical answer document, embed it for search
    - Step-back: Abstract the query to a broader concept
    - Decompose: Split complex queries into sub-queries
    """

    def __init__(self, llm=None, embeddings=None):
        """
        Args:
            llm: LLMClient instance for generating transformations
            embeddings: EmbeddingService instance for HyDE embedding
        """
        self.llm = llm
        self.embeddings = embeddings

    def hyde_transform(self, query: str, n_documents: int = 1) -> Dict:
        """Generate hypothetical document(s) for the query.

        Instead of embedding the query directly, generate a hypothetical
        answer document and embed that. This bridges the vocabulary gap
        between short queries and longer documents.

        Args:
            query: User's search query
            n_documents: Number of hypothetical documents to generate

        Returns:
            {'query': str, 'hypothetical_docs': [str], 'embedding': list[float]}
        """
        docs = []
        for _ in range(n_documents):
            doc = self._generate_hypothetical_doc(query)
            if doc:
                docs.append(doc)

        # Embed the concatenated hypothetical docs (or original query as fallback)
        text_to_embed = "\n".join(docs) if docs else query
        embedding = []
        if self.embeddings:
            embedding = self.embeddings.embed_text(text_to_embed)

        return {
            "query": query,
            "hypothetical_docs": docs,
            "embedding": embedding,
        }

    def step_back_transform(self, query: str) -> str:
        """Generate a broader, more abstract version of the query.

        Useful for retrieving background knowledge when the specific
        query is too narrow.

        Returns:
            The step-back (broader) version of the query, or original if LLM unavailable.
        """
        if not self.llm or self.llm.provider == "stub":
            return query
        try:
            broader = self.llm._chat(
                system="You are a query reformulation expert. Given a specific question, "
                       "generate a broader, more abstract version that would retrieve "
                       "useful background knowledge. Return ONLY the reformulated query.",
                user=f"Original query: {query}",
                temperature=0.3,
                max_tokens=100,
            )
            return broader.strip() if broader.strip() else query
        except Exception:
            return query

    def decompose_query(self, query: str, n_subqueries: int = 3) -> List[str]:
        """Decompose a complex query into simpler sub-queries.

        Returns:
            List of sub-query strings.
        """
        if not self.llm or self.llm.provider == "stub":
            return [query]
        try:
            resp = self.llm._chat(
                system=f"Break down this complex query into {n_subqueries} simpler, "
                       "specific sub-questions. Return ONLY the sub-questions, one per line.",
                user=f"Query: {query}",
                temperature=0.3,
                max_tokens=150,
            )
            subqueries = [line.strip() for line in resp.split("\n") if line.strip()]
            return subqueries[:n_subqueries] if subqueries else [query]
        except Exception:
            return [query]

    def _generate_hypothetical_doc(self, query: str) -> str:
        """Generate a hypothetical answer document for the query using LLM."""
        if not self.llm or self.llm.provider == "stub":
            return ""
        try:
            doc = self.llm._chat(
                system="You are a knowledgeable assistant. Write a concise, informative "
                       "paragraph that could be an ideal answer to the given question. "
                       "Write as if this is an excerpt from a real document.",
                user=f"Question: {query}",
                temperature=0.5,
                max_tokens=200,
            )
            return doc.strip()
        except Exception:
            return ""
