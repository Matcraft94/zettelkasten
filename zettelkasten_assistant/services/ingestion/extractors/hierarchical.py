import json
from typing import List
from .base import BaseExtractor, ExtractedKnowledge
from ..parsers.base import ParsedDocument


class HierarchicalExtractor(BaseExtractor):
    """Summary note + detail notes, mirroring the RAPTOR pattern."""

    @property
    def name(self) -> str:
        return "hierarchical"

    def extract(self, parsed_doc: ParsedDocument, language: str = "auto") -> List[ExtractedKnowledge]:
        lang_instr = self._language_instruction(language)
        results: List[ExtractedKnowledge] = []

        # Pass 1: Extract section-level details
        if parsed_doc.sections:
            sections = [(s.heading, s.text) for s in parsed_doc.sections if s.text.strip()]
        else:
            # Chunk into sections
            paragraphs = [p.strip() for p in parsed_doc.text.split("\n\n") if p.strip()]
            chunk_size = max(1, len(paragraphs) // 5)
            sections = []
            for i in range(0, len(paragraphs), chunk_size):
                chunk = paragraphs[i:i + chunk_size]
                heading = f"Section {i // chunk_size + 1}"
                sections.append((heading, "\n\n".join(chunk)))

        section_summaries: List[str] = []

        for i, (heading, text) in enumerate(sections):
            prompt_user = (
                f"Analyze this section and extract its key content.\n"
                f"Section: {heading}\n\n"
                f"Output valid JSON: title, summary, body, tags\n\n"
                f"{lang_instr}\n\n"
                f"Text:\n{text[:3000]}"
            )

            data = self._call_llm(prompt_user)
            parsed = self._parse_json(data)
            section_summaries.append(parsed.get("summary", ""))

            results.append(ExtractedKnowledge(
                title=parsed.get("title", heading),
                body=parsed.get("body", text),
                summary=parsed.get("summary", ""),
                tags=parsed.get("tags", []),
                chunk_index=i + 1,
                section_heading=heading,
            ))

        # Pass 2: Create top-level summary from section summaries
        combined = "\n\n".join(
            f"- {s}" for s in section_summaries if s
        )
        summary_prompt = (
            f"Create a high-level overview note summarizing this document.\n"
            f"The document has {len(sections)} sections with these summaries:\n\n"
            f"{combined[:3000]}\n\n"
            f"Output valid JSON: title, summary, body, tags\n"
            f"The body should be a structured overview (2-5 paragraphs).\n\n"
            f"{lang_instr}"
        )

        summary_data = self._call_llm(summary_prompt)
        summary_parsed = self._parse_json(summary_data)

        # Prepend summary note (index 0)
        summary_note = ExtractedKnowledge(
            title=summary_parsed.get("title", "Document Overview"),
            body=summary_parsed.get("body", combined),
            summary=summary_parsed.get("summary", ""),
            tags=summary_parsed.get("tags", []),
            chunk_index=0,
        )

        # Add contains_part relations from summary to all detail notes
        for i in range(len(results)):
            summary_note.relations.append({"to_index": i + 1, "type": "contains_part"})
            results[i].relations.append({"to_index": 0, "type": "is_part_of"})
            results[i].section_heading = sections[i][0] if i < len(sections) else ""

        # Set total counts
        total = len(results) + 1
        summary_note.total_chunks = total
        for ek in results:
            ek.total_chunks = total

        return [summary_note] + results

    def _call_llm(self, user_prompt: str) -> str:
        if self.llm.provider == "stub":
            return json.dumps({
                "title": "Document Overview",
                "summary": "A comprehensive overview of the document.",
                "body": "This document covers several key topics.",
                "tags": ["overview"],
            })
        return self.llm._chat(
            system="You are an expert document analyst. Always respond with valid JSON.",
            user=user_prompt,
            temperature=0.3,
            max_tokens=600,
        )

    @staticmethod
    def _parse_json(text: str) -> dict:
        try:
            cleaned = text.strip()
            if cleaned.startswith("```"):
                first_nl = cleaned.index("\n") if "\n" in cleaned else len(cleaned)
                cleaned = cleaned[first_nl + 1:]
                if cleaned.endswith("```"):
                    cleaned = cleaned[:-3].strip()
            return json.loads(cleaned)
        except (json.JSONDecodeError, ValueError):
            return {"title": "Section", "body": text, "summary": text[:280], "tags": []}
