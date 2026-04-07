import re
from pathlib import Path
from typing import List
from .base import BaseParser, ParsedDocument, DocumentSection


class MdParser(BaseParser):
    """Markdown parser — splits on ATX headings (# ## ###)."""

    @property
    def supported_mime_types(self) -> List[str]:
        return ["text/markdown", "text/x-markdown"]

    def parse(self, file_path: Path) -> ParsedDocument:
        text = file_path.read_text(encoding="utf-8", errors="replace")

        # Strip YAML frontmatter if present
        stripped = re.sub(r'^---\s*\n.*?\n---\s*\n', '', text, count=1, flags=re.DOTALL)

        sections = self._split_by_headings(stripped)

        # If no headings found, treat the whole document as one section
        if not sections:
            sections = [DocumentSection(
                heading=file_path.stem,
                text=stripped.strip(),
                level=1,
            )]

        return ParsedDocument(
            text=stripped.strip(),
            sections=sections,
            metadata={"format": "markdown"},
        )

    @staticmethod
    def _split_by_headings(text: str) -> List[DocumentSection]:
        """Split markdown text by ATX headings."""
        lines = text.split("\n")
        sections: List[DocumentSection] = []
        current_heading = ""
        current_level = 1
        current_lines: List[str] = []

        for line in lines:
            heading_match = re.match(r'^(#{1,6})\s+(.+)$', line)
            if heading_match:
                # Save previous section
                if current_lines or current_heading:
                    body = "\n".join(current_lines).strip()
                    if body or current_heading:
                        sections.append(DocumentSection(
                            heading=current_heading,
                            text=body,
                            level=current_level,
                        ))
                current_level = len(heading_match.group(1))
                current_heading = heading_match.group(2).strip()
                current_lines = []
            else:
                current_lines.append(line)

        # Last section
        body = "\n".join(current_lines).strip()
        if body or current_heading:
            sections.append(DocumentSection(
                heading=current_heading,
                text=body,
                level=current_level,
            ))

        return sections
