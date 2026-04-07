"""RAPTOR-like hierarchical summaries for the Zettelkasten.

Builds a tree of summaries at different abstraction levels:
- Level 0: Individual notes (existing summaries)
- Level 1: Cluster summaries (one per community)
- Level 2+: Higher-level summaries (merge cluster summaries)
"""

from __future__ import annotations
from typing import List, Dict, Optional


class RAPTORService:
    """Builds hierarchical summaries from note clusters.

    Uses the community detection results to group notes, then
    generates multi-level summaries that capture knowledge at
    different granularities.
    """

    def __init__(self, db, llm=None, communities=None):
        """
        Args:
            db: ZKDB instance
            llm: LLMClient instance for generating summaries
            communities: CommunityService instance for cluster detection
        """
        self.db = db
        self.llm = llm
        self.communities = communities

    def build_tree(self, max_levels: int = 3, notes_per_summary: int = 10) -> Dict:
        """Build the complete hierarchical summary tree.

        Args:
            max_levels: Maximum depth of the summary tree
            notes_per_summary: Max notes to include in a single summary

        Returns:
            {'levels': [{level, summaries: [...]}], 'total_summaries': int}
        """
        if not self.communities:
            return {"levels": [], "total_summaries": 0}

        levels = []

        # Level 0: Individual note summaries (existing)
        note_summaries = self._collect_note_summaries()
        levels.append({
            "level": 0,
            "description": "Individual notes",
            "summaries": note_summaries,
        })

        # Level 1+: Community-level summaries
        current_texts = [s["summary"] for s in note_summaries if s.get("summary")]
        current_level = 1

        while current_level <= max_levels and len(current_texts) > 1:
            if current_level == 1:
                # Level 1: Summarize by detected communities
                level_summaries = self._summarize_communities()
            else:
                # Higher levels: Merge previous level summaries
                level_summaries = self._merge_summaries(
                    current_texts, current_level, notes_per_summary
                )

            if not level_summaries:
                break

            levels.append({
                "level": current_level,
                "description": f"{'Community' if current_level == 1 else 'Merged'} summaries",
                "summaries": level_summaries,
            })
            current_texts = [s["summary"] for s in level_summaries]
            current_level += 1

        total = sum(len(l["summaries"]) for l in levels)
        return {"levels": levels, "total_summaries": total}

    def get_relevant_summaries(self, query: str, top_k: int = 5) -> List[Dict]:
        """Get summaries at different levels relevant to a query.

        Searches across all levels of the tree for summaries that
        match the query terms.
        """
        import re
        query_terms = set(w.lower() for w in re.findall(r"[A-Za-z]{3,}", query))

        tree = self.build_tree(max_levels=2)
        results = []

        for level_data in tree["levels"]:
            for summary in level_data["summaries"]:
                text = f"{summary.get('title', '')} {summary.get('summary', '')}"
                terms = set(w.lower() for w in re.findall(r"[A-Za-z]{3,}", text))
                overlap = len(query_terms & terms)
                if overlap > 0:
                    results.append({
                        **summary,
                        "level": level_data["level"],
                        "relevance": overlap,
                    })

        results.sort(key=lambda x: x["relevance"], reverse=True)
        return results[:top_k]

    def _collect_note_summaries(self) -> List[Dict]:
        """Collect existing summaries from all notes."""
        rows = self.db.conn.execute(
            "SELECT id, title, summary FROM zettel WHERE summary IS NOT NULL AND summary != ''"
        ).fetchall()
        return [{"id": r["id"], "title": r["title"], "summary": r["summary"]}
                for r in rows]

    def _summarize_communities(self) -> List[Dict]:
        """Generate one summary per detected community."""
        communities = self.communities.detect_communities(min_size=2)
        results = []

        for comm in communities:
            # Collect note bodies for this community
            texts = []
            for nid in comm["notes"]:
                row = self.db.conn.execute(
                    "SELECT title, body FROM zettel WHERE id=?", (nid,)
                ).fetchone()
                if row:
                    texts.append(f"### {row['title']}\n{row['body']}")

            if not texts:
                continue

            combined = "\n\n".join(texts[:10])  # Limit content

            # Generate summary
            summary = self._generate_summary(combined, comm["label"])
            results.append({
                "id": f"community_{comm['id']}",
                "title": comm["label"],
                "summary": summary,
                "source_notes": comm["notes"][:10],
                "community_id": comm["id"],
            })

        return results

    def _merge_summaries(self, texts: List[str], level: int,
                         batch_size: int) -> List[Dict]:
        """Merge summaries from previous level into higher-level summaries."""
        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            combined = "\n\n".join(f"- {t}" for t in batch)
            summary = self._generate_summary(combined, f"Level {level} cluster")
            results.append({
                "id": f"raptor_l{level}_{i // batch_size}",
                "title": f"Level {level} Summary {(i // batch_size) + 1}",
                "summary": summary,
                "merged_count": len(batch),
            })
        return results

    def _generate_summary(self, text: str, topic: str = "") -> str:
        """Generate a summary for a text block."""
        if not self.llm or self.llm.provider == "stub":
            # Stub: return first 200 chars
            return text[:200].strip() + ("..." if len(text) > 200 else "")

        try:
            return self.llm.generate_summary(text, max_length=500)
        except Exception:
            return text[:200].strip() + ("..." if len(text) > 200 else "")
