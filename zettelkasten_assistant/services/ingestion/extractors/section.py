import json
from typing import List
from .base import BaseExtractor, ExtractedKnowledge
from ..parsers.base import ParsedDocument


class SectionExtractor(BaseExtractor):
    """One note per document section/heading."""

    @property
    def name(self) -> str:
        return "section"

    def extract(self, parsed_doc: ParsedDocument, language: str = "auto") -> List[ExtractedKnowledge]:
        if not parsed_doc.sections:
            # Fall back to summary if no sections detected
            from .summary import SummaryExtractor
            return SummaryExtractor(self.llm).extract(parsed_doc, language)

        lang_instr = self._language_instruction(language)
        results: List[ExtractedKnowledge] = []

        for i, section in enumerate(parsed_doc.sections):
            if not section.text.strip():
                continue

            chunk_text = section.text[:3000]
            prompt_user = (
                f"Analyze this section from a larger document.\n"
                f"Section heading: {section.heading}\n\n"
                f"Output valid JSON with keys: title, summary, body, tags\n"
                f"- title: improve the section heading if needed\n"
                f"- summary: 1-2 sentence section summary (max 280 chars)\n"
                f"- body: the key content of this section, cleaned and formatted in markdown\n"
                f"- tags: 2-5 relevant tags\n\n"
                f"{lang_instr}\n\n"
                f"Section text:\n{chunk_text}"
            )

            data = self._call_llm(prompt_user)
            parsed = self._parse_json(data)

            results.append(ExtractedKnowledge(
                title=parsed.get("title", section.heading),
                body=parsed.get("body", section.text),
                summary=parsed.get("summary", ""),
                tags=parsed.get("tags", []),
                chunk_index=i + 1,
                section_heading=section.heading,
                page_numbers=[section.page_number] if section.page_number else [],
            ))

        # Add inter-section relations
        total = len(results)
        for i, ek in enumerate(results):
            if i > 0:
                ek.relations.append({"to_index": i - 1, "type": "is_part_of"})

        return results

    def _call_llm(self, user_prompt: str) -> str:
        if self.llm.provider == "stub":
            return json.dumps({
                "title": "Section",
                "summary": "Auto-generated section summary.",
                "body": "Section content from the document.",
                "tags": ["section"],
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
