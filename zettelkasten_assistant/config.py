
from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv()

ZK_NOTES_DIR = Path(os.getenv("ZK_NOTES_DIR", "./data/notes")).resolve()
ZK_DB_PATH = Path(os.getenv("ZK_DB_PATH", "./data/db/zettelkasten.db")).resolve()
ZK_HOST = os.getenv("ZK_HOST", "127.0.0.1")
ZK_PORT = int(os.getenv("ZK_PORT", "8088"))

ZK_LLM_PROVIDER = os.getenv("ZK_LLM_PROVIDER", "stub")  # openai | anthropic | zai | kimi | moonshot | ollama | stub
ZK_LLM_MODEL = os.getenv("ZK_LLM_MODEL", "")  # optional: override default model per provider
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_API_BASE = os.getenv("OPENAI_API_BASE", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ZAI_API_KEY = os.getenv("ZAI_API_KEY", "")
# kimi: two auth modes --
#   1. API key from membership page (set KIMI_API_KEY=sk-kimi-...)
#   2. OAuth tokens from kimi-cli (run 'kimi login' first), no API key needed
KIMI_API_KEY = os.getenv("KIMI_API_KEY", "")

MOONSHOT_API_KEY = os.getenv("MOONSHOT_API_KEY", "")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")

# Embedding Configuration (for vector search)
ZK_EMBEDDING_PROVIDER = os.getenv("ZK_EMBEDDING_PROVIDER", "stub")  # ollama | sentence-transformers | stub
ZK_EMBEDDING_MODEL = os.getenv("ZK_EMBEDDING_MODEL", "nomic-embed-text")
ZK_EMBEDDING_DIMENSIONS = int(os.getenv("ZK_EMBEDDING_DIMENSIONS", "768"))
ZK_EMBEDDING_BATCH_SIZE = int(os.getenv("ZK_EMBEDDING_BATCH_SIZE", "32"))

# Summary Configuration
ZK_SUMMARY_MAX_LENGTH = int(os.getenv("ZK_SUMMARY_MAX_LENGTH", "280"))

# Document Ingestion Configuration
ZK_UPLOAD_DIR = Path(os.getenv("ZK_UPLOAD_DIR", "./data/uploads")).resolve()
ZK_MAX_UPLOAD_SIZE_MB = int(os.getenv("ZK_MAX_UPLOAD_SIZE_MB", "100"))
ZK_MAX_CHUNKS_PER_DOC = int(os.getenv("ZK_MAX_CHUNKS_PER_DOC", "50"))
ZK_INGEST_CHUNK_SIZE = int(os.getenv("ZK_INGEST_CHUNK_SIZE", "2000"))
ZK_INGEST_CHUNK_OVERLAP = int(os.getenv("ZK_INGEST_CHUNK_OVERLAP", "200"))
ZK_INGEST_ASYNC_THRESHOLD = int(os.getenv("ZK_INGEST_ASYNC_THRESHOLD", "10"))

# Ensure directories exist
ZK_NOTES_DIR.mkdir(parents=True, exist_ok=True)
ZK_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
ZK_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
