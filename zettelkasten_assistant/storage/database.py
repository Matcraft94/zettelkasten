
import sqlite3
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime
from ..models.note import Note
from .utils import inverse_link_type

class ZKDB:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()
        self._vec_enabled = False
        self._init_vec()

    def _init_schema(self):
        c = self.conn.cursor()
        c.execute("PRAGMA foreign_keys = ON;")
        c.executescript("""
        CREATE TABLE IF NOT EXISTS zettel(
            id TEXT PRIMARY KEY,
            title TEXT,
            body TEXT,
            summary TEXT,
            created_at TEXT,
            updated_at TEXT
        );
        CREATE TABLE IF NOT EXISTS tag(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE
        );
        CREATE TABLE IF NOT EXISTS zettel_tag(
            zettel_id TEXT,
            tag_id INTEGER,
            PRIMARY KEY(zettel_id, tag_id),
            FOREIGN KEY(zettel_id) REFERENCES zettel(id) ON DELETE CASCADE,
            FOREIGN KEY(tag_id) REFERENCES tag(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS link(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_id TEXT NOT NULL,
            target_id TEXT NOT NULL,
            type TEXT NOT NULL,
            inverse_type TEXT NOT NULL,
            description TEXT,
            created_at TEXT,
            FOREIGN KEY(source_id) REFERENCES zettel(id) ON DELETE CASCADE,
            FOREIGN KEY(target_id) REFERENCES zettel(id) ON DELETE CASCADE
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS zettel_fts
        USING fts5(title, body, summary, content='zettel', content_rowid='rowid');
        CREATE TRIGGER IF NOT EXISTS zettel_ai AFTER INSERT ON zettel BEGIN
          INSERT INTO zettel_fts(rowid, title, body, summary)
          VALUES (new.rowid, new.title, new.body, COALESCE(new.summary,''));
        END;
        CREATE TRIGGER IF NOT EXISTS zettel_ad AFTER DELETE ON zettel BEGIN
          INSERT INTO zettel_fts(zettel_fts, rowid, title, body, summary)
          VALUES('delete', old.rowid, old.title, old.body, COALESCE(old.summary,''));
        END;
        CREATE TRIGGER IF NOT EXISTS zettel_au AFTER UPDATE ON zettel BEGIN
          INSERT INTO zettel_fts(zettel_fts, rowid, title, body, summary)
          VALUES('delete', old.rowid, old.title, old.body, COALESCE(old.summary,''));
          INSERT INTO zettel_fts(rowid, title, body, summary)
          VALUES (new.rowid, new.title, new.body, COALESCE(new.summary,''));
        END;
        CREATE INDEX IF NOT EXISTS idx_tag_name ON tag(name);
        CREATE INDEX IF NOT EXISTS idx_zettag_z ON zettel_tag(zettel_id);
        CREATE INDEX IF NOT EXISTS idx_zettag_t ON zettel_tag(tag_id);
        CREATE INDEX IF NOT EXISTS idx_link_from ON link(source_id);
        CREATE INDEX IF NOT EXISTS idx_link_to ON link(target_id);
        CREATE INDEX IF NOT EXISTS idx_link_type ON link(type);
        CREATE TABLE IF NOT EXISTS source_document(
            id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            original_path TEXT DEFAULT '',
            file_hash TEXT NOT NULL,
            file_size INTEGER DEFAULT 0,
            mime_type TEXT DEFAULT '',
            upload_date TEXT NOT NULL,
            status TEXT DEFAULT 'uploaded',
            extraction_method TEXT DEFAULT '',
            language TEXT DEFAULT 'auto',
            notes_created INTEGER DEFAULT 0,
            error_message TEXT DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS idx_source_hash ON source_document(file_hash);
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=NORMAL;
        """)
        self.conn.commit()

    def _init_vec(self):
        """Try to load sqlite-vec extension. Graceful fallback if not available."""
        try:
            import sqlite_vec
            self.conn.enable_load_extension(True)
            sqlite_vec.load(self.conn)
            self.conn.enable_load_extension(False)
            self._vec_enabled = True
            self._init_vec_schema()
        except Exception as e:
            print(f"[DB] sqlite-vec not available (vector search disabled): {e}")
            self._vec_enabled = False

    def _init_vec_schema(self, dimensions: int = 768):
        """Create virtual table for vector embeddings."""
        self.conn.execute(
            f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_notes USING vec0(embedding float[{dimensions}])"
        )
        self.conn.commit()

    # ------------------- Note CRUD -------------------
    def upsert_note(self, note: Note):
        c = self.conn.cursor()
        c.execute("""
            INSERT INTO zettel(id, title, body, summary, created_at, updated_at)
            VALUES(?,?,?,?,?,?)
            ON CONFLICT(id) DO UPDATE SET
                title=excluded.title,
                body=excluded.body,
                summary=excluded.summary,
                updated_at=excluded.updated_at
        """, (note.id, note.title, note.body, note.summary,
               note.created_at.isoformat(), note.updated_at.isoformat()))
        # Tags
        c.execute("DELETE FROM zettel_tag WHERE zettel_id=?", (note.id,))
        for t in note.tags:
            c.execute("INSERT OR IGNORE INTO tag(name) VALUES(?)", (t,))
            tid = c.execute("SELECT id FROM tag WHERE name=?", (t,)).fetchone()["id"]
            c.execute("INSERT INTO zettel_tag(zettel_id, tag_id) VALUES(?,?)", (note.id, tid))
        # Links (outgoing)
        c.execute("DELETE FROM link WHERE source_id=?", (note.id,))
        for l in note.links:
            to = l.get("to"); typ = l.get("type","related")
            inv = inverse_link_type(typ)
            c.execute("INSERT INTO link(source_id, target_id, type, inverse_type, created_at) VALUES(?,?,?,?,?)",
                      (note.id, to, typ, inv, datetime.utcnow().isoformat()))
        self.conn.commit()

    def delete_note(self, note_id: str):
        self.delete_embedding(note_id)
        self.conn.execute("DELETE FROM zettel WHERE id=?", (note_id,))
        self.conn.commit()

    def get_note(self, note_id: str) -> Optional[Note]:
        c = self.conn.cursor()
        r = c.execute("SELECT * FROM zettel WHERE id=?", (note_id,)).fetchone()
        if not r:
            return None
        # tags
        tags = [row["name"] for row in c.execute(
            "SELECT t.name FROM tag t JOIN zettel_tag zt ON t.id=zt.tag_id WHERE zt.zettel_id=?", (note_id,)
        ).fetchall()]
        # links (outgoing)
        links = [{"to": row["target_id"], "type": row["type"]} for row in c.execute(
            "SELECT target_id, type FROM link WHERE source_id=?", (note_id,)
        ).fetchall()]
        from datetime import datetime
        try:
            created = datetime.fromisoformat(r["created_at"])
        except Exception:
            created = datetime.utcnow()
        try:
            updated = datetime.fromisoformat(r["updated_at"])
        except Exception:
            updated = created
        return Note(id=r["id"], title=r["title"], body=r["body"], summary=r["summary"] or "", tags=tags, links=links,
                    created_at=created, updated_at=updated, status="PERMANENT")

    # ------------------- Vector Search -------------------
    def upsert_embedding(self, note_id: str, vector: list):
        """Insert or update embedding for a note. Uses DELETE+INSERT (sqlite-vec limitation)."""
        if not self._vec_enabled:
            return
        import struct
        serialized = struct.pack(f"{len(vector)}f", *vector)
        # Get the rowid for this note
        row = self.conn.execute("SELECT rowid FROM zettel WHERE id=?", (note_id,)).fetchone()
        if not row:
            return
        rowid = row["rowid"]
        self.conn.execute("DELETE FROM vec_notes WHERE rowid=?", (rowid,))
        self.conn.execute("INSERT INTO vec_notes(rowid, embedding) VALUES (?, ?)", (rowid, serialized))
        self.conn.commit()

    def delete_embedding(self, note_id: str):
        """Delete embedding for a note."""
        if not self._vec_enabled:
            return
        row = self.conn.execute("SELECT rowid FROM zettel WHERE id=?", (note_id,)).fetchone()
        if row:
            self.conn.execute("DELETE FROM vec_notes WHERE rowid=?", (row["rowid"],))
            self.conn.commit()

    def vector_search(self, query_vector: list, top_k: int = 10) -> list:
        """Search notes by vector similarity (cosine distance)."""
        if not self._vec_enabled:
            return []
        import struct
        serialized = struct.pack(f"{len(query_vector)}f", *query_vector)
        # Two-step: get rowids from vec_notes, then fetch note details
        vec_rows = self.conn.execute("""
            SELECT rowid, distance FROM vec_notes
            WHERE embedding MATCH ? ORDER BY distance LIMIT ?
        """, (serialized, top_k)).fetchall()
        results = []
        for vr in vec_rows:
            note = self.conn.execute(
                "SELECT id, title, summary FROM zettel WHERE rowid=?", (vr["rowid"],)
            ).fetchone()
            if note:
                results.append({
                    "id": note["id"], "title": note["title"],
                    "summary": note["summary"] or "", "distance": vr["distance"],
                })
        return results

    def hybrid_search(self, query: str, query_vector: list, top_k: int = 10,
                      rrf_k: int = 60, alpha: float = 0.5) -> list:
        """Hybrid search combining FTS5 and vector search with Reciprocal Rank Fusion.

        Args:
            query: Text query for FTS5
            query_vector: Embedding vector for semantic search
            top_k: Number of results to return
            rrf_k: RRF constant (default 60, from Cormack et al.)
            alpha: Weight for vector results (1-alpha for FTS5). 0.5 = balanced.
        """
        if not self._vec_enabled:
            return self.search(query)

        import struct
        serialized = struct.pack(f"{len(query_vector)}f", *query_vector)

        # RRF fusion: score = (1-alpha)/(k+fts_rank) + alpha/(k+vec_rank)
        rows = self.conn.execute("""
            WITH fts_results AS (
                SELECT rowid, ROW_NUMBER() OVER (ORDER BY rank) AS fts_rank
                FROM zettel_fts
                WHERE zettel_fts MATCH ?
                LIMIT ?
            ),
            vec_results AS (
                SELECT rowid, ROW_NUMBER() OVER (ORDER BY distance) AS vec_rank
                FROM vec_notes
                WHERE embedding MATCH ?
                LIMIT ?
            )
            SELECT
                COALESCE(f.rowid, v.rowid) as rowid,
                COALESCE(?, 0) * COALESCE(1.0 / (? + f.fts_rank), 0) +
                COALESCE(?, 0) * COALESCE(1.0 / (? + v.vec_rank), 0) as rrf_score
            FROM fts_results f
            FULL OUTER JOIN vec_results v ON f.rowid = v.rowid
            ORDER BY rrf_score DESC
            LIMIT ?
        """, (query, top_k * 2, serialized, top_k * 2,
              1.0 - alpha, rrf_k, alpha, rrf_k, top_k)).fetchall()

        # Fetch note details for matched rowids
        results = []
        for r in rows:
            note = self.conn.execute(
                "SELECT id, title, summary FROM zettel WHERE rowid=?", (r["rowid"],)
            ).fetchone()
            if note:
                results.append({
                    "id": note["id"],
                    "title": note["title"],
                    "summary": note["summary"] or "",
                    "score": r["rrf_score"],
                    "source": "hybrid",
                })
        return results

    @property
    def vec_enabled(self) -> bool:
        """Whether sqlite-vec is available for vector search."""
        return self._vec_enabled

    # ------------------- Search & Analytics -------------------
    def search(self, query: str, tag: Optional[str] = None) -> list:
        c = self.conn.cursor()
        if tag:
            sql = """
            SELECT z.id, z.title,
                   snippet(zettel_fts, 1, '<mark>', '</mark>', ' ... ', 10) AS snippet
            FROM zettel_fts
            JOIN zettel z ON zettel_fts.rowid = z.rowid
            JOIN zettel_tag zt ON z.id = zt.zettel_id
            JOIN tag t ON zt.tag_id = t.id
            WHERE t.name = ? AND zettel_fts MATCH ?
            ORDER BY rank
            """
            rows = c.execute(sql, (tag, query)).fetchall()
        else:
            sql = """
            SELECT z.id, z.title,
                   snippet(zettel_fts, 1, '<mark>', '</mark>', ' ... ', 10) AS snippet
            FROM zettel_fts
            JOIN zettel z ON zettel_fts.rowid = z.rowid
            WHERE zettel_fts MATCH ?
            ORDER BY rank
            """
            rows = c.execute(sql, (query,)).fetchall()
        return [dict(r) for r in rows]

    def backlinks(self, note_id: str) -> list:
        rows = self.conn.execute(
            "SELECT source_id, inverse_type as type FROM link WHERE target_id=?", (note_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def central_notes(self, top_n: int=5) -> list:
        rows = self.conn.execute("""
            SELECT z.id, z.title,
                   (SELECT COUNT(*) FROM link WHERE source_id=z.id OR target_id=z.id) AS degree
            FROM zettel z
            ORDER BY degree DESC
            LIMIT ?
        """, (top_n,)).fetchall()
        return [dict(r) for r in rows]

    def orphaned_notes(self) -> list:
        rows = self.conn.execute("""
            SELECT z.id, z.title FROM zettel z
            WHERE z.id NOT IN (SELECT source_id FROM link)
              AND z.id NOT IN (SELECT target_id FROM link)
        """).fetchall()
        return [dict(r) for r in rows]

    # ------------------- Source Document CRUD -------------------
    def upsert_source_document(self, doc_id: str, filename: str, file_hash: str,
                               file_size: int = 0, mime_type: str = "",
                               original_path: str = "", language: str = "auto"):
        self.conn.execute("""
            INSERT INTO source_document(id, filename, original_path, file_hash,
                                        file_size, mime_type, upload_date, status, language)
            VALUES(?,?,?,?,?,?,datetime('now'),'uploaded',?)
            ON CONFLICT(id) DO UPDATE SET
                filename=excluded.filename,
                file_hash=excluded.file_hash,
                file_size=excluded.file_size,
                mime_type=excluded.mime_type,
                status='uploaded'
        """, (doc_id, filename, original_path, file_hash, file_size, mime_type, language))
        self.conn.commit()

    def get_source_document(self, doc_id: str) -> Optional[dict]:
        r = self.conn.execute(
            "SELECT * FROM source_document WHERE id=?", (doc_id,)
        ).fetchone()
        return dict(r) if r else None

    def find_source_by_hash(self, file_hash: str) -> Optional[dict]:
        r = self.conn.execute(
            "SELECT * FROM source_document WHERE file_hash=?", (file_hash,)
        ).fetchone()
        return dict(r) if r else None

    def update_source_status(self, doc_id: str, status: str,
                             extraction_method: str = "",
                             notes_created: int = 0, error_message: str = ""):
        self.conn.execute("""
            UPDATE source_document
            SET status=?, extraction_method=?, notes_created=?, error_message=?
            WHERE id=?
        """, (status, extraction_method, notes_created, error_message, doc_id))
        self.conn.commit()

    def list_source_documents(self, status: Optional[str] = None,
                              limit: int = 50, offset: int = 0) -> list:
        if status:
            rows = self.conn.execute(
                "SELECT * FROM source_document WHERE status=? ORDER BY upload_date DESC LIMIT ? OFFSET ?",
                (status, limit, offset),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM source_document ORDER BY upload_date DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_source_document(self, doc_id: str):
        self.conn.execute("DELETE FROM source_document WHERE id=?", (doc_id,))
        self.conn.commit()

