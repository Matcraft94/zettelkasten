from pathlib import Path
from typing import List
from .base import BaseParser, ParsedDocument, DocumentSection


class TxtParser(BaseParser):
    """Plain text parser — splits on double newlines (paragraphs)."""

    @property
    def supported_mime_types(self) -> List[str]:
        return ["text/plain"]

    def parse(self, file_path: Path) -> ParsedDocument:
        text = file_path.read_text(encoding="utf-8", errors="replace")
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

        sections = []
        for i, para in enumerate(paragraphs):
            # Use first 60 chars as heading
            heading = para[:60].split("\n")[0]
            if len(para) > 60:
                heading += "..."
            sections.append(DocumentSection(
                heading=heading or f"Paragraph {i + 1}",
                text=para,
                level=1,
            ))

        return ParsedDocument(
            text=text,
            sections=sections,
            metadata={"format": "txt", "paragraphs": len(paragraphs)},
        )
