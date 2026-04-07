from pathlib import Path
from typing import List
from .base import BaseParser, ParsedDocument, DocumentSection


class DocxParser(BaseParser):
    """DOCX parser using python-docx — extracts paragraphs with heading styles."""

    @property
    def supported_mime_types(self) -> List[str]:
        return [
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ]

    def parse(self, file_path: Path) -> ParsedDocument:
        try:
            from docx import Document
        except ImportError:
            raise ImportError(
                "python-docx is required for DOCX parsing. "
                "Install with: pip install python-docx"
            )

        doc = Document(str(file_path))

        sections: List[DocumentSection] = []
        all_text_parts: List[str] = []
        current_heading = ""
        current_level = 1
        current_lines: List[str] = []

        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                continue

            all_text_parts.append(text)

            # Check if this is a heading
            style_name = para.style.name if para.style else ""
            heading_level = self._get_heading_level(style_name)

            if heading_level:
                # Save previous section
                if current_lines:
                    body = "\n\n".join(current_lines).strip()
                    if body:
                        sections.append(DocumentSection(
                            heading=current_heading,
                            text=body,
                            level=current_level,
                        ))
                current_heading = text
                current_level = heading_level
                current_lines = []
            else:
                current_lines.append(text)

        # Last section
        if current_lines:
            body = "\n\n".join(current_lines).strip()
            if body:
                sections.append(DocumentSection(
                    heading=current_heading,
                    text=body,
                    level=current_level,
                ))

        # If no sections detected (no headings), treat as single section
        if not sections and all_text_parts:
            sections = [DocumentSection(
                heading=file_path.stem,
                text="\n\n".join(all_text_parts),
                level=1,
            )]

        return ParsedDocument(
            text="\n\n".join(all_text_parts),
            sections=sections,
            metadata={"format": "docx", "paragraphs": len(all_text_parts)},
        )

    @staticmethod
    def _get_heading_level(style_name: str) -> int | None:
        """Extract heading level from a Word style name."""
        if not style_name:
            return None
        style = style_name.lower()
        if style.startswith("heading"):
            try:
                return int(style.replace("heading", "").strip())
            except ValueError:
                return 1
        if style in ("title",):
            return 1
        return None
