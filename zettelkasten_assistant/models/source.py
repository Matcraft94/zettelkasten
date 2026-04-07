from dataclasses import dataclass, field
from typing import List, Dict, Optional


@dataclass
class SourceMetadata:
    """Tracks the provenance of a note created from an uploaded document."""
    type: str  # pdf | docx | xlsx | md | txt | csv
    filename: str
    path: str = ""
    file_hash: str = ""
    file_size: int = 0
    upload_date: str = ""
    extraction_method: str = ""  # atomic | section | summary | hierarchical | qa
    extraction_date: str = ""
    chunk_index: int = 0
    total_chunks: int = 0
    page_numbers: List[int] = field(default_factory=list)
    section_heading: str = ""
    language: str = ""  # es | en | auto

    def to_dict(self) -> Dict:
        d = {
            "type": self.type,
            "filename": self.filename,
        }
        if self.path:
            d["path"] = self.path
        if self.file_hash:
            d["file_hash"] = self.file_hash
        if self.file_size:
            d["file_size"] = self.file_size
        if self.upload_date:
            d["upload_date"] = self.upload_date
        if self.extraction_method:
            d["extraction_method"] = self.extraction_method
        if self.extraction_date:
            d["extraction_date"] = self.extraction_date
        if self.chunk_index:
            d["chunk_index"] = self.chunk_index
        if self.total_chunks:
            d["total_chunks"] = self.total_chunks
        if self.page_numbers:
            d["page_numbers"] = self.page_numbers
        if self.section_heading:
            d["section_heading"] = self.section_heading
        if self.language:
            d["language"] = self.language
        return d

    @staticmethod
    def from_dict(d: Optional[Dict]) -> Optional["SourceMetadata"]:
        if d is None:
            return None
        return SourceMetadata(
            type=d.get("type", ""),
            filename=d.get("filename", ""),
            path=d.get("path", ""),
            file_hash=d.get("file_hash", ""),
            file_size=d.get("file_size", 0),
            upload_date=d.get("upload_date", ""),
            extraction_method=d.get("extraction_method", ""),
            extraction_date=d.get("extraction_date", ""),
            chunk_index=d.get("chunk_index", 0),
            total_chunks=d.get("total_chunks", 0),
            page_numbers=d.get("page_numbers", []),
            section_heading=d.get("section_heading", ""),
            language=d.get("language", ""),
        )
