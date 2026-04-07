import json
from typing import List
from .base import BaseExtractor, ExtractedKnowledge
from ..parsers.base import ParsedDocument


class AtomicExtractor(BaseExtractor):
    """True Zettelkasten: one discrete concept per note."""

    @property
    def name(self) -> str:
        return "atomic"

    def extract(self, parsed_doc: ParsedDocument, language: str = "auto") -> List[ExtractedKnowledge]:
        lang_instr = self._language_instruction(language)

        # If the document has sections, process each; otherwise chunk by paragraphs
        if parsed_doc.sections:
            chunks = [(s.heading, s.text) for s in parsed_doc.sections if s.text.strip()]
        else:
            chunks = self._paragraph_chunks(parsed_doc.text)

        all_knowledge: List[ExtractedKnowledge] = []
        chunk_idx = 0

        for heading, text in chunks:
            if not text.strip():
                continue

            prompt_user = (
                f"Extract individual concepts from this text as separate knowledge units.\n\n"
                f"Output a JSON array where each element has: title, body, summary, tags\n"
                f"- title: a concise atomic concept title\n"
                f"- body: a self-contained explanation (1-3 paragraphs, markdown)\n"
                f"- summary: one sentence summary (max 280 chars)\n"
                f"- tags: 2-4 relevant tags\n\n"
                f"Rules:\n"
                f"- Each unit should express ONE idea only\n"
                f"- Units should be self-contained and understandable independently\n"
                f"- Extract 1-5 concepts depending on content density\n\n"
                f"{lang_instr}\n\n"
                f"Source text ({heading}):\n{text[:3000]}"
            )

            result = self._call_llm(prompt_user)
            items = self._parse_json_list(result)

            for item in items:
                chunk_idx += 1
                all_knowledge.append(ExtractedKnowledge(
                    title=item.get("title", f"Concept from {heading}"),
                    body=item.get("body", text[:500]),
                    summary=item.get("summary", ""),
                    tags=item.get("tags", []),
                    chunk_index=chunk_idx,
                    section_heading=heading,
                ))

        # Set total_chunks and add intra-doc relations
        total = len(all_knowledge)
        for i, ek in enumerate(all_knowledge):
            ek.total_chunks = total
            if i > 0:
                ek.relations.append({"to_index": 0, "type": "is_part_of"})

        return all_knowledge

    @staticmethod
    def _paragraph_chunks(text: str, max_chars: int = 2000) -> List[tuple]:
        """Split text into paragraph-level chunks."""
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        chunks = []
        current = []
        current_len = 0

        for para in paragraphs:
            if current_len + len(para) > max_chars and current:
                heading = " ".join(" ".join(current).split()[:6]) + "..."
                chunks.append((heading, "\n\n".join(current)))
                current = []
                current_len = 0
            current.append(para)
            current_len += len(para)

        if current:
            heading = " ".join(" ".join(current).split()[:6]) + "..."
            chunks.append((heading, "\n\n".join(current)))

        return chunks

    def _call_llm(self, user_prompt: str) -> str:
        if self.llm.provider == "stub":
            return json.dumps([{
                "title": "Key Concept",
                "body": "This concept describes an important idea from the source material.",
                "summary": "An important concept from the document.",
                "tags": ["concept"],
            }])
        return self.llm._chat(
            system="You are an expert Zettelkasten librarian. Extract atomic concepts. Always respond with valid JSON.",
            user=user_prompt,
            temperature=0.3,
            max_tokens=800,
        )

    @staticmethod
    def _parse_json_list(text: str) -> list:
        try:
            cleaned = text.strip()
            if cleaned.startswith("```"):
                first_nl = cleaned.index("\n") if "\n" in cleaned else len(cleaned)
                cleaned = cleaned[first_nl + 1:]
                if cleaned.endswith("```"):
                    cleaned = cleaned[:-3].strip()
            result = json.loads(cleaned)
            if isinstance(result, dict):
                return [result]
            return result if isinstance(result, list) else []
        except (json.JSONDecodeError, ValueError):
            return [{"title": "Concept", "body": text, "summary": text[:280], "tags": []}]
