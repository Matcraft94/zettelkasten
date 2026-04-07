import csv
import io
from pathlib import Path
from typing import List
from .base import BaseParser, ParsedDocument, DocumentSection


class CsvParser(BaseParser):
    """CSV parser — treats each row (or groups of rows) as a section."""

    @property
    def supported_mime_types(self) -> List[str]:
        return ["text/csv"]

    def parse(self, file_path: Path) -> ParsedDocument:
        text = file_path.read_text(encoding="utf-8", errors="replace")
        reader = csv.reader(io.StringIO(text))
        rows = list(reader)

        if not rows:
            return ParsedDocument(text="", sections=[], metadata={"format": "csv"})

        headers = rows[0]
        sections = []

        # First section: column headers as overview
        sections.append(DocumentSection(
            heading="Column Overview",
            text=" | ".join(headers),
            level=1,
        ))

        # Group data rows into chunks of 20
        chunk_size = 20
        data_rows = rows[1:]
        for i in range(0, len(data_rows), chunk_size):
            chunk = data_rows[i:i + chunk_size]
            # Format as markdown table
            table_lines = [" | ".join(headers), " | ".join(["---"] * len(headers))]
            for row in chunk:
                table_lines.append(" | ".join(row))
            sections.append(DocumentSection(
                heading=f"Rows {i + 1}–{i + len(chunk)}",
                text="\n".join(table_lines),
                level=2,
            ))

        return ParsedDocument(
            text=text,
            sections=sections,
            metadata={"format": "csv", "rows": len(data_rows), "columns": len(headers)},
        )
