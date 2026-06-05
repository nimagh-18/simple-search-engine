# config.py
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
REGISTRY_PATH = BASE_DIR / ".documents_registry.json"
TFIDF_VECTORS_PATH = BASE_DIR / ".tfidf_vectors.json"
INVERT_INDEX_PATH = BASE_DIR / ".invert_index.json"
DOCUMENTS_DIR = BASE_DIR / "ir_documents"

ENCODING_UTF8 = "utf-8"

STOPWORDS: set[str] = {"the", "is", "at", "which", "on", "and", "a", "an", "to", "in", "of"}
