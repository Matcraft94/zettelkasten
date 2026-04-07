"""Ingestion pipeline orchestrator."""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional

from ...models.note import Note
from ...models.source import SourceMetadata
from ...storage.repository import NoteRepository
from ...storage.database import ZKDB
from ...storage.uploads import UploadStorage
from ...services.llm import LLMClient
from .parsers import get_parser, parse_file
from .extractors import get_extractor
from .extractors.base import ExtractedKnowledge


@dataclass
class IngestionResult:
    """Result of a document ingestion."""
    document_id: str
    status: str  # completed | failed
    note_ids: List[str] = field(default_factory=list)
    link_suggestions: List[Dict] = field(default_factory=list)
    error_message: str = ""
    notes_created: int = 0


class IngestionPipeline:
    """Orchestrates the full document ingestion pipeline."""

    def __init__(self, repo: NoteRepository, db: ZKDB, llm: LLMClient,
                 upload_storage: UploadStorage):
        self.repo = repo
        self.db = db
        self.llm = llm
        self.upload_storage = upload_storage

    def process(
        self,
        doc_id: str,
        strategy: str = "summary",
        language: str = "auto",
        link_mode: str = "suggest",
        options: Optional[Dict] = None,
    ) -> IngestionResult:
        """Process an uploaded document into Zettelkasten notes.

        Args:
            doc_id: Document ID from the upload step.
            strategy: Extraction strategy (summary, section, atomic, hierarchical, qa).
            language: Language for generated notes (es, en, auto).
            link_mode: Link discovery mode (suggest, auto_link, full_auto).
            options: Additional options (max_chunks, etc.).

        Returns:
            IngestionResult with created note IDs and link suggestions.
        """
        opts = options or {}
        max_chunks = opts.get("max_chunks", 50)

        try:
            self.db.update_source_status(doc_id, "processing")

            # Step 1: Load uploaded file + metadata
            file_path = self.upload_storage.get_upload_path(doc_id)
            if file_path is None:
                raise ValueError(f"Upload not found for document {doc_id}")

            meta = self.upload_storage.get_metadata(doc_id) or {}
            mime_type = meta.get("mime_type", "")

            # Step 2: Parse document
            parsed_doc = parse_file(file_path, mime_type)
            if parsed_doc is None:
                raise ValueError(f"No parser available for {mime_type}")

            # Step 3: Extract knowledge
            extractor = get_extractor(strategy, self.llm)
            if extractor is None:
                raise ValueError(f"Unknown strategy: {strategy}")

            extracted = extractor.extract(parsed_doc, language)

            # Limit chunks
            if len(extracted) > max_chunks:
                extracted = extracted[:max_chunks]

            # Step 4: Create Note objects
            notes = self._create_notes(
                extracted, doc_id, meta, strategy, language,
            )

            # Step 5: Save notes
            note_ids = []
            for note in notes:
                self.repo.save(note)
                self.db.upsert_note(note)
                note_ids.append(note.id)

            # Step 6: Generate embeddings (best-effort)
            try:
                from ...services.embeddings import EmbeddingService
                emb_svc = EmbeddingService()
                texts = [n.title + " " + (n.summary or n.body[:200]) for n in notes]
                vectors = emb_svc.embed_batch(texts)
                for i, nid in enumerate(note_ids):
                    if i < len(vectors):
                        self.db.upsert_embedding(nid, vectors[i])
            except Exception as e:
                print(f"[INGEST] Embedding generation skipped: {e}")

            # Step 7: Link discovery
            link_suggestions = self._discover_links(
                notes, note_ids, link_mode,
            )

            # Update source document status
            self.db.update_source_status(
                doc_id, "completed", strategy, len(note_ids),
            )

            return IngestionResult(
                document_id=doc_id,
                status="completed",
                note_ids=note_ids,
                link_suggestions=link_suggestions,
                notes_created=len(note_ids),
            )

        except Exception as e:
            self.db.update_source_status(
                doc_id, "failed", error_message=str(e),
            )
            return IngestionResult(
                document_id=doc_id,
                status="failed",
                error_message=str(e),
            )

    def _create_notes(
        self,
        items: List[ExtractedKnowledge],
        doc_id: str,
        meta: dict,
        strategy: str,
        language: str,
    ) -> List[Note]:
        """Convert extracted knowledge into Note objects."""
        now = datetime.utcnow()
        base_id = now.strftime("%Y%m%dT%H%M%S")
        filename = meta.get("filename", "")
        file_hash = meta.get("file_hash", "")
        file_size = meta.get("file_size", 0)
        upload_date = meta.get("upload_date", "")
        total = len(items)

        notes: List[Note] = []
        id_map: Dict[int, str] = {}

        # First pass: create notes and build ID map
        for item in items:
            note_id = f"{base_id}_{item.chunk_index:03d}"
            id_map[item.chunk_index] = note_id

            source = SourceMetadata(
                type=Path(filename).suffix.lower().lstrip("."),
                filename=filename,
                file_hash=file_hash,
                file_size=file_size,
                upload_date=upload_date,
                extraction_method=strategy,
                extraction_date=now.isoformat() + "Z",
                chunk_index=item.chunk_index,
                total_chunks=total,
                page_numbers=item.page_numbers,
                section_heading=item.section_heading,
                language=language,
            )

            note = Note(
                id=note_id,
                title=item.title,
                body=item.body,
                summary=item.summary,
                tags=item.tags,
                links=[],
                created_at=now,
                updated_at=now,
                status="SEED",
                source=source,
            )
            notes.append(note)

        # Second pass: resolve relations to actual note IDs
        for i, item in enumerate(items):
            for rel in item.relations:
                target_idx = rel.get("to_index")
                if target_idx in id_map:
                    notes[i].links.append({
                        "to": id_map[target_idx],
                        "type": rel.get("type", "related"),
                    })

        return notes

    def _discover_links(
        self,
        new_notes: List[Note],
        new_note_ids: List[str],
        link_mode: str,
    ) -> List[Dict]:
        """Discover links between new notes and existing notes."""
        from .agents.link_discovery import LinkDiscoveryAgent

        agent = LinkDiscoveryAgent(self.repo, self.llm)
        return agent.discover(new_notes, new_note_ids, link_mode)
