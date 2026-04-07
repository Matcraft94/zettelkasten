import json
from typing import List
from .base import BaseExtractor, ExtractedKnowledge
from ..parsers.base import ParsedDocument


class SummaryExtractor(BaseExtractor):
    """Single summary note for the entire document."""

    @property
    def name(self) -> str:
        return "summary"

    def extract(self, parsed_doc: ParsedDocument, language: str = "auto") -> List[ExtractedKnowledge]:
        lang_instr = self._language_instruction(language)
        text = parsed_doc.text[:4000]  # Cap for LLM context

        prompt_user = (
            f"Analyze the following document and produce a structured summary.\n\n"
            f"Output valid JSON with keys: title, summary, body, tags\n"
            f"- title: a concise descriptive title\n"
            f"- summary: a 1-2 sentence overview (max 280 chars)\n"
            f"- body: a detailed summary in markdown (3-10 paragraphs)\n"
            f"- tags: a list of 3-8 relevant tags\n\n"
            f"{lang_instr}\n\n"
            f"Document:\n{text}"
        )

        result = self._call_llm(prompt_user)
        data = self._parse_json(result)

        return [ExtractedKnowledge(
            title=data.get("title", "Untitled Document"),
            body=data.get("body", text[:500]),
            summary=data.get("summary", ""),
            tags=data.get("tags", []),
            chunk_index=1,
            total_chunks=1,
        )]

    def _call_llm(self, user_prompt: str) -> str:
        if self.llm.provider == "stub":
            return json.dumps({
                "title": "Document Summary",
                "summary": "Auto-generated summary of uploaded document.",
                "body": "This document contains information about various topics discussed in the source material.",
                "tags": ["document", "summary"],
            })
        return self.llm._chat(
            system="You are an expert document analyst. Always respond with valid JSON.",
            user=user_prompt,
            temperature=0.3,
            max_tokens=800,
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
            return {"title": "Untitled", "body": text, "summary": text[:280], "tags": []}
