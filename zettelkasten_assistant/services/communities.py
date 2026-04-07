"""Community detection over the Zettelkasten note graph.

Uses graph-based algorithms to discover topic clusters from the
typed link structure between notes.
"""

from __future__ import annotations
from typing import List, Dict, Optional
from collections import defaultdict


class CommunityService:
    """Detects communities/clusters of related notes using graph algorithms.

    Uses the existing link structure (link table) to build a graph and
    applies community detection (Louvain or greedy modularity).
    """

    def __init__(self, db):
        """
        Args:
            db: ZKDB instance with .conn sqlite3 connection
        """
        self.db = db

    def detect_communities(self, algorithm: str = "louvain",
                           min_size: int = 2) -> List[Dict]:
        """Detect communities in the note graph.

        Args:
            algorithm: 'louvain' (preferred) or 'greedy' (fallback)
            min_size: Minimum community size to include in results

        Returns:
            List of dicts: [{'id': int, 'label': str, 'notes': [...], 'size': int}]
        """
        import networkx as nx

        G = self._build_graph()
        if G.number_of_nodes() == 0:
            return []

        # Detect communities
        if algorithm == "louvain":
            try:
                from community import community_louvain
                partition = community_louvain.best_partition(G)
            except ImportError:
                # Fallback to networkx greedy if python-louvain not installed
                partition = self._greedy_partition(G)
        else:
            partition = self._greedy_partition(G)

        # Group nodes by community
        communities = defaultdict(list)
        for node, comm_id in partition.items():
            communities[comm_id].append(node)

        # Build results
        results = []
        for comm_id, note_ids in communities.items():
            if len(note_ids) < min_size:
                continue
            # Generate label from note titles
            titles = []
            for nid in note_ids:
                row = self.db.conn.execute(
                    "SELECT title FROM zettel WHERE id=?", (nid,)
                ).fetchone()
                if row:
                    titles.append(row["title"])
            label = self._generate_label(titles)
            results.append({
                "id": comm_id,
                "label": label,
                "notes": note_ids,
                "titles": titles,
                "size": len(note_ids),
            })

        return sorted(results, key=lambda x: x["size"], reverse=True)

    def get_note_community(self, note_id: str) -> Optional[Dict]:
        """Find which community a note belongs to."""
        communities = self.detect_communities()
        for comm in communities:
            if note_id in comm["notes"]:
                return comm
        return None

    def get_community_summary(self, community_id: int) -> Dict:
        """Get detailed info about a community: notes, connections, themes."""
        communities = self.detect_communities()
        target = None
        for c in communities:
            if c["id"] == community_id:
                target = c
                break
        if not target:
            return {}

        # Get summaries of all notes in community
        notes_info = []
        for nid in target["notes"]:
            row = self.db.conn.execute(
                "SELECT id, title, summary FROM zettel WHERE id=?", (nid,)
            ).fetchone()
            if row:
                notes_info.append(dict(row))

        # Count internal vs external links
        internal = 0
        external = 0
        note_set = set(target["notes"])
        for nid in target["notes"]:
            rows = self.db.conn.execute(
                "SELECT target_id FROM link WHERE source_id=?", (nid,)
            ).fetchall()
            for r in rows:
                if r["target_id"] in note_set:
                    internal += 1
                else:
                    external += 1

        return {
            **target,
            "notes_info": notes_info,
            "internal_links": internal,
            "external_links": external,
            "cohesion": internal / max(internal + external, 1),
        }

    def _build_graph(self):
        """Build a NetworkX graph from the link table."""
        import networkx as nx
        G = nx.Graph()
        rows = self.db.conn.execute(
            "SELECT source_id, target_id FROM link"
        ).fetchall()
        for r in rows:
            G.add_edge(r["source_id"], r["target_id"])
        return G

    def _greedy_partition(self, G) -> dict:
        """Fallback community detection using greedy modularity."""
        import networkx as nx
        communities = nx.community.greedy_modularity_communities(G)
        partition = {}
        for i, comm in enumerate(communities):
            for node in comm:
                partition[node] = i
        # Isolated nodes get their own community
        for node in G.nodes():
            if node not in partition:
                partition[node] = len(communities) + list(G.nodes()).index(node)
        return partition

    @staticmethod
    def _generate_label(titles: List[str], max_words: int = 5) -> str:
        """Generate a community label from member note titles."""
        from collections import Counter
        import re
        words = []
        for title in titles:
            words.extend(w.lower() for w in re.findall(r"[A-Za-z]{3,}", title))
        if not words:
            return "Unnamed Community"
        # Most common meaningful words
        stop = {"the", "and", "for", "are", "but", "not", "you", "all", "can",
                "was", "what", "how", "why", "this", "that", "with", "from"}
        filtered = [w for w in words if w not in stop]
        if not filtered:
            filtered = words
        common = [w for w, _ in Counter(filtered).most_common(max_words)]
        return " / ".join(common[:3]).title()
