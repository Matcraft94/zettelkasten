import hashlib
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

from ..config import ZK_UPLOAD_DIR, ZK_MAX_UPLOAD_SIZE_MB


class UploadStorage:
    """Manages uploaded document files on disk."""

    def __init__(self, upload_dir: Optional[Path] = None):
        self.upload_dir = Path(upload_dir) if upload_dir else ZK_UPLOAD_DIR
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    def _doc_dir(self, doc_id: str) -> Path:
        return self.upload_dir / doc_id

    @staticmethod
    def compute_hash(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def save_upload(
        self, file_bytes: bytes, filename: str, mime_type: str = ""
    ) -> Tuple[str, str]:
        """Save uploaded file and return (document_id, file_hash).

        Raises ValueError if file exceeds max size.
        """
        max_bytes = ZK_MAX_UPLOAD_SIZE_MB * 1024 * 1024
        if len(file_bytes) > max_bytes:
            raise ValueError(
                f"File too large ({len(file_bytes)} bytes). "
                f"Maximum: {ZK_MAX_UPLOAD_SIZE_MB} MB."
            )

        file_hash = self.compute_hash(file_bytes)
        doc_id = datetime.utcnow().strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:8]
        doc_dir = self._doc_dir(doc_id)
        doc_dir.mkdir(parents=True, exist_ok=True)

        # Save original file
        original_path = doc_dir / filename
        original_path.write_bytes(file_bytes)

        # Save metadata
        meta = {
            "document_id": doc_id,
            "filename": filename,
            "mime_type": mime_type,
            "file_hash": file_hash,
            "file_size": len(file_bytes),
            "upload_date": datetime.utcnow().isoformat() + "Z",
        }
        (doc_dir / "metadata.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        return doc_id, file_hash

    def get_upload_path(self, doc_id: str) -> Optional[Path]:
        """Return path to the original uploaded file, or None if not found."""
        doc_dir = self._doc_dir(doc_id)
        if not doc_dir.exists():
            return None
        meta_path = doc_dir / "metadata.json"
        if not meta_path.exists():
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        original = doc_dir / meta["filename"]
        return original if original.exists() else None

    def get_metadata(self, doc_id: str) -> Optional[dict]:
        """Return upload metadata dict, or None if not found."""
        meta_path = self._doc_dir(doc_id) / "metadata.json"
        if not meta_path.exists():
            return None
        return json.loads(meta_path.read_text(encoding="utf-8"))

    def delete_upload(self, doc_id: str) -> bool:
        """Delete uploaded file and metadata. Returns True if found and deleted."""
        doc_dir = self._doc_dir(doc_id)
        if not doc_dir.exists():
            return False
        import shutil
        shutil.rmtree(doc_dir)
        return True
