"""Parser registry — returns the correct parser for a given MIME type."""

from pathlib import Path
from typing import Optional

from .base import BaseParser, ParsedDocument, DocumentSection
from .txt_parser import TxtParser
from .md_parser import MdParser
from .csv_parser import CsvParser

# Lazy imports for optional dependencies
_PARSERS: Optional[list] = None


def _get_parsers() -> list:
    global _PARSERS
    if _PARSERS is not None:
        return _PARSERS

    _PARSERS = [
        TxtParser(),
        MdParser(),
        CsvParser(),
    ]

    # Optional parsers (require extra dependencies)
    try:
        from .pdf_parser import PdfParser
        _PARSERS.append(PdfParser())
    except ImportError:
        pass

    try:
        from .docx_parser import DocxParser
        _PARSERS.append(DocxParser())
    except ImportError:
        pass

    try:
        from .xlsx_parser import XlsxParser
        _PARSERS.append(XlsxParser())
    except ImportError:
        pass

    return _PARSERS


def get_parser(mime_type: str) -> Optional[BaseParser]:
    """Return the appropriate parser for a MIME type, or None."""
    for parser in _get_parsers():
        if mime_type in parser.supported_mime_types:
            return parser
    return None


def parse_file(file_path: Path, mime_type: str = "") -> Optional[ParsedDocument]:
    """Parse a file using the appropriate parser based on MIME type."""
    if not mime_type:
        mime_type = _guess_mime(file_path)

    parser = get_parser(mime_type)
    if parser is None:
        return None
    return parser.parse(file_path)


# MIME type guessing by extension
_MIME_MAP = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".txt": "text/plain",
    ".csv": "text/csv",
}


def _guess_mime(file_path: Path) -> str:
    return _MIME_MAP.get(file_path.suffix.lower(), "text/plain")
