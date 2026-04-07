from pathlib import Path
from typing import List, Optional
from .base import BaseParser, ParsedDocument, DocumentSection


class PdfParser(BaseParser):
    """PDF parser using PyMuPDF (fitz) — extracts text with page structure."""

    @property
    def supported_mime_types(self) -> List[str]:
        return ["application/pdf"]

    def parse(self, file_path: Path) -> ParsedDocument:
        try:
            import fitz  # pymupdf
        except ImportError:
            raise ImportError(
                "PyMuPDF is required for PDF parsing. "
                "Install with: pip install pymupdf"
            )

        doc = fitz.open(str(file_path))
        all_text_parts: List[str] = []
        sections: List[DocumentSection] = []

        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text")
            if not text.strip():
                continue

            all_text_parts.append(text)

            # Try to detect headings within the page
            page_sections = self._split_page_sections(text, page_num + 1)
            if page_sections:
                sections.extend(page_sections)
            else:
                # Treat entire page as one section
                heading = f"Page {page_num + 1}"
                sections.append(DocumentSection(
                    heading=heading,
                    text=text.strip(),
                    level=1,
                    page_number=page_num + 1,
                ))

        doc.close()
        full_text = "\n\n".join(all_text_parts)

        return ParsedDocument(
            text=full_text,
            sections=sections,
            page_count=len(doc) if hasattr(doc, '__len__') else 0,
            metadata={"format": "pdf"},
        )

    @staticmethod
    def _split_page_sections(text: str, page_number: int) -> List[DocumentSection]:
        """Attempt to detect section boundaries within a page's text.

        Looks for lines that appear to be headings: short lines, possibly
        ALL CAPS or ending without punctuation, that are followed by longer text.
        """
        lines = text.split("\n")
        sections: List[DocumentSection] = []
        current_heading = ""
        current_lines: List[str] = []

        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue

            is_heading = (
                len(stripped) < 80
                and not stripped[-1] in ".!?;:"
                and (stripped.isupper() or stripped.istitle())
            )

            if is_heading and current_lines:
                body = "\n".join(current_lines).strip()
                if body:
                    sections.append(DocumentSection(
                        heading=current_heading,
                        text=body,
                        level=2,
                        page_number=page_number,
                    ))
                current_heading = stripped
                current_lines = []
            elif is_heading and not current_lines:
                current_heading = stripped
            else:
                current_lines.append(line)

        if current_lines:
            body = "\n".join(current_lines).strip()
            if body:
                sections.append(DocumentSection(
                    heading=current_heading or f"Page {page_number}",
                    text=body,
                    level=2,
                    page_number=page_number,
                ))

        return sections
