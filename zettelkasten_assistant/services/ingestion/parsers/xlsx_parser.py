from pathlib import Path
from typing import List
from .base import BaseParser, ParsedDocument, DocumentSection


class XlsxParser(BaseParser):
    """XLSX parser using openpyxl — treats each sheet as a section."""

    @property
    def supported_mime_types(self) -> List[str]:
        return [
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ]

    def parse(self, file_path: Path) -> ParsedDocument:
        try:
            from openpyxl import load_workbook
        except ImportError:
            raise ImportError(
                "openpyxl is required for XLSX parsing. "
                "Install with: pip install openpyxl"
            )

        wb = load_workbook(str(file_path), read_only=True, data_only=True)
        sections: List[DocumentSection] = []
        all_text_parts: List[str] = []

        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = list(ws.iter_rows(values_only=True))

            if not rows:
                continue

            # First row as headers
            headers = [str(c) if c is not None else "" for c in rows[0]]
            data_rows = rows[1:]

            # Format as markdown table
            table_lines = [" | ".join(headers), " | ".join(["---"] * len(headers))]
            for row in data_rows:
                cells = [str(c) if c is not None else "" for c in row]
                table_lines.append(" | ".join(cells))

            body = "\n".join(table_lines)
            all_text_parts.append(f"## {sheet_name}\n{body}")

            sections.append(DocumentSection(
                heading=sheet_name,
                text=body,
                level=1,
            ))

        wb.close()

        return ParsedDocument(
            text="\n\n".join(all_text_parts),
            sections=sections,
            metadata={"format": "xlsx", "sheets": len(sections)},
        )
