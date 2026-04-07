from dataclasses import dataclass, field
from typing import List, Dict, Optional
from abc import ABC, abstractmethod

from ..parsers.base import ParsedDocument


@dataclass
class ExtractedKnowledge:
    """A unit of knowledge extracted from a document, ready to become a note."""
    title: str
    body: str
    summary: str = ""
    tags: List[str] = field(default_factory=list)
    chunk_index: int = 0
    total_chunks: int = 0
    section_heading: str = ""
    page_numbers: List[int] = field(default_factory=list)
    relations: List[Dict] = field(default_factory=list)  # {to_index: int, type: str}


class BaseExtractor(ABC):
    """Abstract base class for extraction strategies."""

    def __init__(self, llm):
        self.llm = llm

    @abstractmethod
    def extract(self, parsed_doc: ParsedDocument, language: str = "auto") -> List[ExtractedKnowledge]:
        """Extract knowledge units from a parsed document."""
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Strategy name (atomic, section, summary, hierarchical, qa)."""
        ...

    def _language_instruction(self, language: str) -> str:
        """Return a language instruction fragment for LLM prompts."""
        if language == "es":
            return "Responde en español."
        elif language == "en":
            return "Respond in English."
        return "Detect the language of the source text and respond in the same language."
