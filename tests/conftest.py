"""
Shared Test Fixtures
========================
Fixtures shared between multiple test files.
All fixtures are independent of the project's real files and use tmp_path.
"""

import json

import pytest

from simple_search_engine.utils import JsonWrapper

# ── JSON Wrapper ────────────────────────────────────────────────────────────────


@pytest.fixture
def json_wrapper():
    """A JsonWrapper instance with utf-8 encoding."""
    return JsonWrapper("utf-8")


# ── Sample Documents ────────────────────────────────────────────────────────────


SAMPLE_DOC_CONTENTS = {
    "doc1.txt": "machine learning is a subset of artificial intelligence",
    "doc2.txt": "deep learning uses neural networks for pattern recognition",
    "doc3.txt": "natural language processing helps computers understand human language",
    "doc4.txt": "search engine optimization improves website visibility",
    "doc5.txt": "network security protects systems from cyber attacks and encryption",
}


@pytest.fixture
def sample_documents(tmp_path):
    """Create sample text files in tmp_path and return the directory."""
    docs_dir = tmp_path / "ir_documents"
    docs_dir.mkdir()

    for filename, content in SAMPLE_DOC_CONTENTS.items():
        (docs_dir / filename).write_text(content, encoding="utf-8")

    return docs_dir


# ── Sample Inverted Index ───────────────────────────────────────────────────────


@pytest.fixture
def sample_inverted_index():
    """Sample inverted index based on SAMPLE_DOC_CONTENTS (without stopwords)."""
    return {
        "machine": {1: [0]},
        "learning": {1: [1], 2: [1]},
        "subset": {1: [3]},
        "artificial": {1: [5]},
        "intelligence": {1: [6]},
        "deep": {2: [0]},
        "uses": {2: [2]},
        "neural": {2: [3]},
        "networks": {2: [4]},
        "pattern": {2: [6]},
        "recognition": {2: [7]},
        "natural": {3: [0]},
        "language": {3: [1, 6]},
        "processing": {3: [2]},
        "helps": {3: [3]},
        "computers": {3: [4]},
        "understand": {3: [5]},
        "human": {3: [6]},
        "search": {4: [0]},
        "engine": {4: [1]},
        "optimization": {4: [2]},
        "improves": {4: [3]},
        "website": {4: [4]},
        "visibility": {4: [5]},
        "network": {5: [0]},
        "security": {5: [1]},
        "protects": {5: [2]},
        "systems": {5: [3]},
        "from": {5: [4]},
        "cyber": {5: [5]},
        "attacks": {5: [6]},
        "encryption": {5: [8]},
    }


# ── Sample TF-IDF ──────────────────────────────────────────────────────────────


@pytest.fixture
def sample_tfidf():
    """Sample TF-IDF matrix (simplified values)."""
    return {
        1: {"machine": 0.7, "learning": 0.3, "subset": 0.7, "artificial": 0.7, "intelligence": 0.7},
        2: {
            "deep": 0.7,
            "learning": 0.3,
            "uses": 0.7,
            "neural": 0.7,
            "networks": 0.7,
            "pattern": 0.7,
            "recognition": 0.7,
        },
        3: {
            "natural": 0.7,
            "language": 0.4,
            "processing": 0.7,
            "helps": 0.7,
            "computers": 0.7,
            "understand": 0.7,
            "human": 0.7,
        },
        4: {"search": 0.7, "engine": 0.7, "optimization": 0.7, "improves": 0.7, "website": 0.7, "visibility": 0.7},
        5: {
            "network": 0.7,
            "security": 0.7,
            "protects": 0.7,
            "systems": 0.7,
            "from": 0.7,
            "cyber": 0.7,
            "attacks": 0.7,
            "encryption": 0.7,
        },
    }


# ── Sample K-gram Index ────────────────────────────────────────────────────────


@pytest.fixture
def sample_kgram_index(sample_inverted_index):
    """K-gram index built from sample_inverted_index."""
    from simple_search_engine.indexing.kgram_index import kgram_index

    return kgram_index(sample_inverted_index)


# ── Registry Helper ─────────────────────────────────────────────────────────────


@pytest.fixture
def sample_registry(tmp_path, sample_documents):
    """Create a sample registry file and return its path."""
    registry_path = tmp_path / ".documents_registry.json"
    docs_dir = sample_documents

    registry = {
        "index_metadata": {"version": 1.0, "last_updated": "2025-01-01T00:00:00", "total_documents": 5},
        "documents": {},
        "command_history": [],
    }

    for i, file_path in enumerate(sorted(docs_dir.iterdir()), start=1):
        registry["documents"][str(i)] = {
            "original_path": str(file_path.absolute()),
            "added_at": "2025-01-01T00:00:00",
            "file_hash": "fakehash",
            "file_size": file_path.stat().st_size,
            "last_modified": "2025-01-01T00:00:00",
            "last_indexed_at": None,
            "status": "pending indexing",
            "metadata": {"title": file_path.name, "type": ".txt"},
        }

    registry_path.write_text(json.dumps(registry, indent=4), encoding="utf-8")
    return registry_path
