"""Link discovery agent — finds connections between new notes and existing knowledge."""

import json
from typing import List, Dict, Optional
from ....models.note import Note
from ....storage.repository import NoteRepository
from ....services.llm import LLMClient
from ....services.metadata import naive_link_candidates
from ..extractors.base import ExtractedKnowledge


class LinkDiscoveryAgent:
    """Discovers links between newly ingested notes and existing Zettelkasten notes.

    Three modes:
    - suggest: Returns ranked suggestions for user review (default)
    - auto_link: Auto-creates links above confidence threshold
    - full_auto: Auto-creates all discovered links with LLM-typed categories
    """

    def __init__(self, repo: NoteRepository, llm: LLMClient):
        self.repo = repo
        self.llm = llm

    def discover(
        self,
        new_notes: List[Note],
        new_note_ids: List[str],
        link_mode: str = "suggest",
        confidence_threshold: float = 0.6,
        max_suggestions_per_note: int = 5,
    ) -> List[Dict]:
        """Discover links between new notes and existing notes.

        Args:
            new_notes: The newly created notes.
            new_note_ids: IDs of the new notes.
            link_mode: suggest | auto_link | full_auto
            confidence_threshold: Min confidence for auto_link mode (0.0-1.0).
            max_suggestions_per_note: Max suggestions per new note.

        Returns:
            List of link suggestions with {from, to, type, confidence, reason, applied}
        """
        existing_notes = self.repo.list_all()
        existing_ids = {n.id for n in existing_notes} - set(new_note_ids)
        existing_pool = [n for n in existing_notes if n.id in existing_ids]

        if not existing_pool:
            return []

        suggestions: List[Dict] = []

        for note in new_notes:
            if not note.title.strip():
                continue

            # Strategy 1: Keyword overlap via naive_link_candidates
            keyword_matches = naive_link_candidates(
                note.title + " " + note.summary,
                [n for n in existing_pool],
                limit=max_suggestions_per_note,
            )

            for candidate in keyword_matches:
                link_type = self._suggest_link_type(note, candidate)
                confidence = 0.7  # keyword overlap is moderate confidence
                suggestions.append({
                    "from": note.id,
                    "to": candidate.id,
                    "type": link_type,
                    "confidence": confidence,
                    "reason": "keyword_overlap",
                    "applied": False,
                })

            # Strategy 2: LLM-based discovery (if not stub)
            if self.llm.provider != "stub" and len(suggestions) < len(new_notes) * max_suggestions_per_note:
                llm_suggestions = self._llm_discover(note, existing_pool[:20])
                suggestions.extend(llm_suggestions)

        # Deduplicate
        seen = set()
        unique = []
        for s in suggestions:
            key = (s["from"], s["to"])
            if key not in seen:
                seen.add(key)
                unique.append(s)
        suggestions = unique

        # Apply based on mode
        if link_mode == "full_auto":
            for s in suggestions:
                s["applied"] = True
        elif link_mode == "auto_link":
            for s in suggestions:
                if s["confidence"] >= confidence_threshold:
                    s["applied"] = True

        return suggestions[:len(new_notes) * max_suggestions_per_note]

    def _suggest_link_type(self, source: Note, target: Note) -> str:
        """Suggest a typed link based on content analysis."""
        source_tags = set(t.lower() for t in source.tags)
        target_tags = set(t.lower() for t in target.tags)
        overlap = source_tags & target_tags

        if overlap:
            return "related"

        # Check if source seems to extend target
        if any(w in source.title.lower().split() for w in target.title.lower().split() if len(w) > 4):
            return "extends"

        return "related"

    def _llm_discover(self, note: Note, candidates: List[Note]) -> List[Dict]:
        """Use LLM to discover links between a note and candidate notes."""
        if self.llm.provider == "stub":
            return []

        candidate_list = "\n".join(
            f"- ID: {c.id}, Title: {c.title}, Tags: {', '.join(c.tags)}"
            for c in candidates[:10]
        )

        try:
            result = self.llm._chat(
                system="You are a Zettelkasten librarian. Suggest typed links. Always respond with valid JSON.",
                user=(
                    f"Given this note:\nTitle: {note.title}\nSummary: {note.summary}\nTags: {', '.join(note.tags)}\n\n"
                    f"And these candidate notes:\n{candidate_list}\n\n"
                    f"Suggest links as JSON array: [{{to_id, type, reason}}]\n"
                    f"Valid types: extends, refines, supports, contradicts, is_example_of, "
                    f"is_analogous_to, asks_question, related"
                ),
                temperature=0.2,
                max_tokens=300,
            )

            cleaned = result.strip()
            if cleaned.startswith("```"):
                first_nl = cleaned.index("\n") if "\n" in cleaned else len(cleaned)
                cleaned = cleaned[first_nl + 1:]
                if cleaned.endswith("```"):
                    cleaned = cleaned[:-3].strip()

            items = json.loads(cleaned)
            if isinstance(items, dict):
                items = [items]

            return [
                {
                    "from": note.id,
                    "to": item.get("to_id", ""),
                    "type": item.get("type", "related"),
                    "confidence": 0.8,
                    "reason": "llm_suggestion",
                    "applied": False,
                }
                for item in items
                if item.get("to_id")
            ]

        except Exception as e:
            print(f"[LINK-DISCOVERY] LLM error: {e}")
            return []
