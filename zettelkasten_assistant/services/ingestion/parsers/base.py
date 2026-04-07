from dataclasses import dataclass, field
from typing import List, Dict, Optional
from pathlib import Path
from abc import ABC, abstractmethod


@dataclass
class DocumentSection:
    """A section within a parsed document."""
    heading: str
    text: str
    level: int = 1  # heading level: H1=1, H2=2, etc.
    page_number: Optional[int] = None


@dataclass
class ParsedDocument:
    """Result of parsing a document into structured text."""
    text: str  # full raw text
    sections: List[DocumentSection]
    page_count: int = 0
    metadata: Dict = field(default_factory=dict)


class BaseParser(ABC):
    """Abstract base class for document format parsers."""

    @abstractmethod
    def parse(self, file_path: Path) -> ParsedDocument:
        """Parse a document file into a ParsedDocument."""
        ...

    @property
    @abstractmethod
    def supported_mime_types(self) -> List[str]:
        """Return list of MIME types this parser handles."""
        ...
