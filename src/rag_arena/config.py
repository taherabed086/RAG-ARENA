"""All settings in one place, so every module uses the same values."""
from pathlib import Path

# config.py -> rag_arena/ -> src/ -> project root
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
DB_DIR = ROOT_DIR / "chroma_db"

CHUNK_SIZE = 400     # characters per chunk
CHUNK_OVERLAP = 80   # characters shared by neighbouring chunks
TOP_K = 3            # chunks given to the LLM

EMBED_MODEL = "intfloat/multilingual-e5-small"
LLM_MODEL = "qwen2.5:7b"
OLLAMA_URL = "http://localhost:11434/api/generate"
COLLECTION_NAME = "pdf_chunks"
