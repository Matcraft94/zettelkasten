"""Graph-RAG local search over the Zettelkasten note graph.

Traverses the typed link structure starting from seed notes
relevant to a query, collecting neighboring context to build
a rich, graph-aware response.
"""

from __future__ import annotations
from typing import List, Dict, Optional


class GraphRAGService:
    """Graph-based retrieval using the existing note link structure.

    Two modes:
    - local: Start from seed notes, traverse neighbors (BFS)
    - global: Use community summaries for broad questions
    """

    def __init__(self, db, llm=None, search_svc=None, communities=None):
        """
        Args:
            db: ZKDB instance
            llm: LLMClient for generating graph-aware responses
            search_svc: HybridSearchService for finding seed notes
            communities: CommunityService for global search mode
        """
        self.db = db
        self.llm = llm
        self.search_svc = search_svc
        self.communities = communities

    def search(self, query: str, max_hops: int = 3, max_notes: int = 5) -> Dict:
        """Alias for local_search, used by the API endpoint."""
        return self.local_search(query, max_hops=max_hops, max_notes=max_notes)

    def local_search(self, query: str, max_hops: int = 2,
                     max_seeds: int = 3, max_notes: int = 15) -> Dict:
        """Local graph search: seed -> traverse -> assemble context.

        Args:
            query: User's question
            max_hops: Max BFS depth from seed notes
            max_seeds: Max starting notes from initial search
            max_notes: Total notes to include in context

        Returns:
            {'seed_notes': [...], 'traversed_notes': [...], 'context': str,
             'graph_stats': {'nodes': int, 'edges': int, 'hops_used': int}}
        """
        # Step 1: Find seed notes via FTS
        seeds = self._find_seeds(query, max_seeds)
        if not seeds:
            return {"seed_notes": [], "traversed_notes": [], "context": "",
                    "graph_stats": {"nodes": 0, "edges": 0, "hops_used": 0}}

        # Step 2: BFS traversal from seeds
        visited = set(s["id"] for s in seeds)
        frontier = list(visited)
        all_edges: list[tuple[str, str, str]] = []
        hops_used = 0

        for hop in range(max_hops):
            if len(visited) >= max_notes:
                break
            next_frontier = []
            for note_id in frontier:
                neighbors = self._get_neighbors(note_id)
                for nb in neighbors:
                    all_edges.append((note_id, nb["id"], nb["link_type"]))
                    if nb["id"] not in visited and len(visited) < max_notes:
                        visited.add(nb["id"])
                        next_frontier.append(nb["id"])
            frontier = next_frontier
            if frontier:
                hops_used = hop + 1
            else:
                break

        # Step 3: Collect note details
        all_notes = self._fetch_notes(list(visited))

        # Step 4: Build context
        context = self._build_context(query, seeds, all_notes, all_edges)

        return {
            "seed_notes": seeds,
            "traversed_notes": all_notes,
            "context": context,
            "graph_stats": {
                "nodes": len(visited),
                "edges": len(all_edges),
                "hops_used": hops_used,
            },
        }

    def global_search(self, query: str, max_communities: int = 3) -> Dict:
        """Global search using community summaries for broad questions.

        Returns:
            {'communities': [...], 'context': str}
        """
        if not self.communities:
            return {"communities": [], "context": ""}

        all_communities = self.communities.detect_communities(min_size=2)

        # Rank communities by relevance to query
        import re
        query_terms = set(w.lower() for w in re.findall(r"[A-Za-z]{3,}", query))
        scored: list[tuple[int, Dict]] = []
        for comm in all_communities:
            comm_text = " ".join(comm.get("titles", []))
            comm_terms = set(w.lower() for w in re.findall(r"[A-Za-z]{3,}", comm_text))
            overlap = len(query_terms & comm_terms)
            if overlap > 0:
                scored.append((overlap, comm))
        scored.sort(key=lambda x: x[0], reverse=True)

        selected = [c for _, c in scored[:max_communities]]

        # Build context from community summaries
        context_parts = []
        for comm in selected:
            summary = self.communities.get_community_summary(comm["id"])
            if summary:
                lines = [f"## {comm['label']} ({comm['size']} notes)"]
                for ni in summary.get("notes_info", []):
                    lines.append(f"- **{ni['title']}**: {ni.get('summary', '')}")
                context_parts.append("\n".join(lines))

        context = "\n\n".join(context_parts)
        return {"communities": selected, "context": context}

    def _find_seeds(self, query: str, max_seeds: int) -> List[Dict]:
        """Find seed notes using FTS search."""
        if self.search_svc:
            results = self.search_svc.search(query, top_k=max_seeds, mode="fts")
            return [{"id": r["id"], "title": r["title"]} for r in results]
        # Fallback: direct FTS
        fts_results = self.db.search(query)
        return [{"id": r["id"], "title": r["title"]} for r in fts_results[:max_seeds]]

    def _get_neighbors(self, note_id: str) -> List[Dict]:
        """Get all linked neighbors of a note (both directions)."""
        rows = self.db.conn.execute("""
            SELECT target_id as id, type as link_type FROM link WHERE source_id=?
            UNION ALL
            SELECT source_id as id, inverse_type as link_type FROM link WHERE target_id=?
        """, (note_id, note_id)).fetchall()
        return [dict(r) for r in rows]

    def _fetch_notes(self, note_ids: List[str]) -> List[Dict]:
        """Fetch note details for a list of IDs."""
        if not note_ids:
            return []
        placeholders = ",".join("?" * len(note_ids))
        rows = self.db.conn.execute(
            f"SELECT id, title, body, summary FROM zettel WHERE id IN ({placeholders})",
            note_ids
        ).fetchall()
        return [dict(r) for r in rows]

    def _build_context(self, query: str, seeds: List[Dict],
                       notes: List[Dict], edges: List[tuple]) -> str:
        """Build a formatted context string from graph traversal results."""
        lines = [f"Query: {query}", ""]

        # Build adjacency info
        note_map = {n["id"]: n for n in notes}
        adjacency: Dict[str, list[tuple[str, str]]] = {}
        for src, tgt, ltype in edges:
            adjacency.setdefault(src, []).append((tgt, ltype))

        # Format seed notes with their connections
        lines.append("## Seed Notes")
        for s in seeds:
            n = note_map.get(s["id"])
            if n:
                lines.append(f"- **{n['title']}** (ID: {n['id']})")
                if n.get("summary"):
                    lines.append(f"  Summary: {n['summary']}")
                neighbors = adjacency.get(n["id"], [])
                if neighbors:
                    for nid, ltype in neighbors[:5]:
                        nb = note_map.get(nid)
                        if nb:
                            lines.append(f"  -> [{ltype}] {nb['title']}")

        # Format additional traversed notes
        seed_ids = set(s["id"] for s in seeds)
        additional = [n for n in notes if n["id"] not in seed_ids]
        if additional:
            lines.append("")
            lines.append("## Connected Notes")
            for n in additional:
                lines.append(f"- **{n['title']}** (ID: {n['id']})")
                if n.get("summary"):
                    lines.append(f"  {n['summary'][:120]}")

        return "\n".join(lines)
