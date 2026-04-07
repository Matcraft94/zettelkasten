import json
from typing import List
from .base import BaseExtractor, ExtractedKnowledge
from ..parsers.base import ParsedDocument


class QAExtractor(BaseExtractor):
    """Extract question-answer pairs as linked notes."""

    @property
    def name(self) -> str:
        return "qa"

    def extract(self, parsed_doc: ParsedDocument, language: str = "auto") -> List[ExtractedKnowledge]:
        lang_instr = self._language_instruction(language)

        # Build chunks from sections or paragraphs
        if parsed_doc.sections:
            chunks = [(s.heading, s.text) for s in parsed_doc.sections if s.text.strip()]
        else:
            paragraphs = [p.strip() for p in parsed_doc.text.split("\n\n") if p.strip()]
            chunks = [("Section", t) for t in paragraphs if len(t) > 50]

        results: List[ExtractedKnowledge] = []
        chunk_idx = 0

        for heading, text in chunks:
            if not text.strip():
                continue

            prompt_user = (
                f"Generate question-answer pairs from this text.\n\n"
                f"Output a JSON array where each element has: question, answer, tags\n"
                f"- question: a clear, specific question\n"
                f"- answer: a thorough answer (1-3 paragraphs, markdown)\n"
                f"- tags: 2-4 relevant tags\n\n"
                f"Rules:\n"
                f"- Generate 1-3 Q&A pairs depending on content density\n"
                f"- Questions should test understanding, not just recall\n"
                f"- Answers should be self-contained\n\n"
                f"{lang_instr}\n\n"
                f"Source text ({heading}):\n{text[:3000]}"
            )

            result = self._call_llm(prompt_user)
            items = self._parse_json_list(result)

            for item in items:
                chunk_idx += 1
                question = item.get("question", f"What is discussed in {heading}?")
                answer = item.get("answer", text[:500])
                tags = item.get("tags", [])

                # Question note
                q_idx = len(results)
                results.append(ExtractedKnowledge(
                    title=question,
                    body=f"# Question\n\n{question}\n\n# Source\n\n{text[:200]}...",
                    summary=question,
                    tags=tags,
                    chunk_index=chunk_idx,
                    section_heading=heading,
                    relations=[{"to_index": q_idx + 1, "type": "asks_question"}],
                ))

                # Answer note
                chunk_idx += 1
                results.append(ExtractedKnowledge(
                    title=f"Answer: {question[:60]}{'...' if len(question) > 60 else ''}",
                    body=answer,
                    summary=answer[:280],
                    tags=tags,
                    chunk_index=chunk_idx,
                    section_heading=heading,
                    relations=[{"to_index": q_idx, "type": "answers_question"}],
                ))

        # Set total counts
        total = len(results)
        for ek in results:
            ek.total_chunks = total

        return results

    def _call_llm(self, user_prompt: str) -> str:
        if self.llm.provider == "stub":
            return json.dumps([{
                "question": "What is the main topic of this text?",
                "answer": "The text discusses key concepts related to the document's subject matter.",
                "tags": ["qa"],
            }])
        return self.llm._chat(
            system="You are an expert educator. Generate insightful Q&A pairs. Always respond with valid JSON.",
            user=user_prompt,
            temperature=0.4,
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
            return [{"question": "What is this about?", "answer": text, "tags": []}]
