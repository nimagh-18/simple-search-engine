"""
Tests for indexing/inverted_index.py
====================================
Tests for doc_tokenizer, get_index_needed_paths, sort_index, save_index,
update_registry_status and index.
"""

import json
from collections import defaultdict
from pathlib import Path

import pytest

from simple_search_engine.indexing.inverted_index import (
    doc_tokenizer,
    get_index_needed_paths,
    index,
    save_index,
    sort_index,
    update_registry_status,
)
from simple_search_engine.utils import JsonWrapper


# ══════════════════════════════════════════════════════════════════════════════
# doc_tokenizer
# ══════════════════════════════════════════════════════════════════════════════


class TestDocTokenizer:
    """Test file tokenization."""

    def test_simple_text(self, tmp_path):
        """Simple text should yield words with correct positions."""
        doc = tmp_path / "doc.txt"
        doc.write_text("hello world", encoding="utf-8")
        tokens = list(doc_tokenizer(doc, "utf-8"))
        assert tokens == [("hello", 0), ("world", 1)]

    def test_lowercase_output(self, tmp_path):
        """Output should be lowercase."""
        doc = tmp_path / "doc.txt"
        doc.write_text("Hello WORLD MiXeD", encoding="utf-8")
        tokens = list(doc_tokenizer(doc, "utf-8"))
        words = [t[0] for t in tokens]
        assert words == ["hello", "world", "mixed"]

    def test_positions_sequential(self, tmp_path):
        """Positions should be sequential and ascending."""
        doc = tmp_path / "doc.txt"
        doc.write_text("one two three four five", encoding="utf-8")
        tokens = list(doc_tokenizer(doc, "utf-8"))
        positions = [t[1] for t in tokens]
        assert positions == [0, 1, 2, 3, 4]

    def test_punctuation_splits_tokens(self, tmp_path):
        """Punctuation should split tokens."""
        doc = tmp_path / "doc.txt"
        doc.write_text("hello, world! foo-bar", encoding="utf-8")
        tokens = list(doc_tokenizer(doc, "utf-8"))
        words = [t[0] for t in tokens]
        assert words == ["hello", "world", "foo", "bar"]

    def test_numbers_included(self, tmp_path):
        """Numbers should be part of tokens (isalnum)."""
        doc = tmp_path / "doc.txt"
        doc.write_text("version 3 of python3", encoding="utf-8")
        tokens = list(doc_tokenizer(doc, "utf-8"))
        words = [t[0] for t in tokens]
        assert "3" in words
        assert "python3" in words

    def test_empty_file(self, tmp_path):
        """Empty file should yield no tokens."""
        doc = tmp_path / "empty.txt"
        doc.write_text("", encoding="utf-8")
        tokens = list(doc_tokenizer(doc, "utf-8"))
        assert tokens == []

    def test_single_word(self, tmp_path):
        """Single-word file."""
        doc = tmp_path / "single.txt"
        doc.write_text("hello", encoding="utf-8")
        tokens = list(doc_tokenizer(doc, "utf-8"))
        assert tokens == [("hello", 0)]

    def test_multiple_spaces(self, tmp_path):
        """Multiple spaces should not cause issues."""
        doc = tmp_path / "spaces.txt"
        doc.write_text("hello   world    test", encoding="utf-8")
        tokens = list(doc_tokenizer(doc, "utf-8"))
        words = [t[0] for t in tokens]
        assert words == ["hello", "world", "test"]

    def test_newlines_separate_tokens(self, tmp_path):
        """Newlines should separate tokens."""
        doc = tmp_path / "newlines.txt"
        doc.write_text("line1\nline2\nline3", encoding="utf-8")
        tokens = list(doc_tokenizer(doc, "utf-8"))
        words = [t[0] for t in tokens]
        assert words == ["line1", "line2", "line3"]

    def test_tabs_separate_tokens(self, tmp_path):
        """Tabs should separate tokens."""
        doc = tmp_path / "tabs.txt"
        doc.write_text("col1\tcol2\tcol3", encoding="utf-8")
        tokens = list(doc_tokenizer(doc, "utf-8"))
        words = [t[0] for t in tokens]
        assert words == ["col1", "col2", "col3"]

    def test_special_characters_only(self, tmp_path):
        """File with only special characters."""
        doc = tmp_path / "special.txt"
        doc.write_text("!@#$%^&*()", encoding="utf-8")
        tokens = list(doc_tokenizer(doc, "utf-8"))
        assert tokens == []

    def test_small_chunk_size(self, tmp_path):
        """Small chunk_size should yield the same result."""
        doc = tmp_path / "chunks.txt"
        doc.write_text("hello world foo bar", encoding="utf-8")
        normal = list(doc_tokenizer(doc, "utf-8"))
        small = list(doc_tokenizer(doc, "utf-8", chunk_size=3))
        assert normal == small

    def test_word_at_chunk_boundary(self, tmp_path):
        """A word at a chunk boundary should be read correctly."""
        doc = tmp_path / "boundary.txt"
        # chunk_size=5 -> "hello" is exactly one full chunk
        doc.write_text("hello world", encoding="utf-8")
        tokens = list(doc_tokenizer(doc, "utf-8", chunk_size=5))
        words = [t[0] for t in tokens]
        assert words == ["hello", "world"]


# ══════════════════════════════════════════════════════════════════════════════
# get_index_needed_paths
# ══════════════════════════════════════════════════════════════════════════════


class TestGetIndexNeededPaths:
    """Test filtering files that need indexing."""

    def test_returns_pending_docs(self, tmp_path, json_wrapper, sample_documents):
        """Only pending documents should be returned."""
        registry_path = tmp_path / "reg.json"
        registry = {
            "documents": {
                "1": {"original_path": str(list(sample_documents.iterdir())[0]), "status": "pending indexing"},
                "2": {"original_path": str(list(sample_documents.iterdir())[1]), "status": "indexed"},
            }
        }
        registry_path.write_text(json.dumps(registry), encoding="utf-8")

        result = get_index_needed_paths(json_wrapper, registry_path)
        assert len(result) == 1
        assert result[0][0] == 1

    def test_no_pending_docs(self, tmp_path, json_wrapper, sample_documents):
        """When all are indexed, result should be empty."""
        registry_path = tmp_path / "reg.json"
        registry = {
            "documents": {
                "1": {"original_path": str(list(sample_documents.iterdir())[0]), "status": "indexed"},
            }
        }
        registry_path.write_text(json.dumps(registry), encoding="utf-8")

        result = get_index_needed_paths(json_wrapper, registry_path)
        assert result == []

    def test_skips_nonexistent_files(self, tmp_path, json_wrapper):
        """Nonexistent files should be ignored."""
        registry_path = tmp_path / "reg.json"
        registry = {
            "documents": {
                "1": {"original_path": "/nonexistent/file.txt", "status": "pending indexing"},
            }
        }
        registry_path.write_text(json.dumps(registry), encoding="utf-8")

        result = get_index_needed_paths(json_wrapper, registry_path)
        assert result == []

    def test_returns_doc_id_as_int(self, tmp_path, json_wrapper, sample_documents):
        """doc_id should be an int."""
        registry_path = tmp_path / "reg.json"
        file_path = list(sample_documents.iterdir())[0]
        registry = {
            "documents": {
                "42": {"original_path": str(file_path), "status": "pending indexing"},
            }
        }
        registry_path.write_text(json.dumps(registry), encoding="utf-8")

        result = get_index_needed_paths(json_wrapper, registry_path)
        assert result[0][0] == 42
        assert isinstance(result[0][0], int)


# ══════════════════════════════════════════════════════════════════════════════
# sort_index
# ══════════════════════════════════════════════════════════════════════════════


class TestSortIndex:
    """Test index sorting."""

    def test_sorts_doc_ids(self):
        """doc_ids should be sorted in ascending order."""
        idx = defaultdict(lambda: defaultdict(list))
        idx["term"][3] = [0]
        idx["term"][1] = [5]
        idx["term"][2] = [10]

        sorted_idx = sort_index(idx)
        assert list(sorted_idx["term"].keys()) == [1, 2, 3]

    def test_preserves_positions(self):
        """Positions should be preserved."""
        idx = defaultdict(lambda: defaultdict(list))
        idx["hello"][1] = [0, 5, 10]

        sorted_idx = sort_index(idx)
        assert sorted_idx["hello"][1] == [0, 5, 10]

    def test_empty_index(self):
        """Empty index should yield empty output."""
        idx = defaultdict(lambda: defaultdict(list))
        sorted_idx = sort_index(idx)
        assert sorted_idx == {}

    def test_multiple_terms(self):
        """Multiple terms should all be sorted."""
        idx = defaultdict(lambda: defaultdict(list))
        idx["beta"][2] = [0]
        idx["beta"][1] = [5]
        idx["alpha"][3] = [0]
        idx["alpha"][1] = [10]

        sorted_idx = sort_index(idx)
        assert list(sorted_idx["alpha"].keys()) == [1, 3]
        assert list(sorted_idx["beta"].keys()) == [1, 2]


# ══════════════════════════════════════════════════════════════════════════════
# save_index
# ══════════════════════════════════════════════════════════════════════════════


class TestSaveIndex:
    """Test saving index to file."""

    def test_saves_valid_json(self, tmp_path):
        """Output should be valid JSON."""
        idx = {"hello": {1: [0, 5]}, "world": {2: [3]}}
        path = tmp_path / "index.json"
        save_index(idx, path, "utf-8")

        content = json.loads(path.read_text(encoding="utf-8"))
        assert "hello" in content
        assert "world" in content

    def test_creates_file(self, tmp_path):
        """File should be created."""
        path = tmp_path / "new_index.json"
        assert not path.exists()
        save_index({}, path, "utf-8")
        assert path.exists()


# ══════════════════════════════════════════════════════════════════════════════
# update_registry_status
# ══════════════════════════════════════════════════════════════════════════════


class TestUpdateRegistryStatus:
    """Test changing document status from pending to indexed."""

    def test_updates_status(self, tmp_path, json_wrapper, sample_documents):
        """Status should change to 'indexed'."""
        registry_path = tmp_path / "reg.json"
        file_path = list(sample_documents.iterdir())[0]
        registry = {
            "documents": {
                "1": {"original_path": str(file_path), "status": "pending indexing"},
            }
        }
        registry_path.write_text(json.dumps(registry), encoding="utf-8")

        update_registry_status(json_wrapper, registry_path, [(1, file_path)], "utf-8")

        content = json.loads(registry_path.read_text(encoding="utf-8"))
        assert content["documents"]["1"]["status"] == "indexed"

    def test_leaves_other_docs_unchanged(self, tmp_path, json_wrapper, sample_documents):
        """Other documents should remain unchanged."""
        files = sorted(sample_documents.iterdir())
        registry_path = tmp_path / "reg.json"
        registry = {
            "documents": {
                "1": {"original_path": str(files[0]), "status": "pending indexing"},
                "2": {"original_path": str(files[1]), "status": "pending indexing"},
            }
        }
        registry_path.write_text(json.dumps(registry), encoding="utf-8")

        # Only update doc 1
        update_registry_status(json_wrapper, registry_path, [(1, files[0])], "utf-8")

        content = json.loads(registry_path.read_text(encoding="utf-8"))
        assert content["documents"]["1"]["status"] == "indexed"
        assert content["documents"]["2"]["status"] == "pending indexing"


# ══════════════════════════════════════════════════════════════════════════════
# index (full pipeline)
# ══════════════════════════════════════════════════════════════════════════════


class TestIndexPipeline:
    """Test the full indexing process."""

    def test_creates_inverted_index(self, tmp_path, json_wrapper, sample_registry, sample_documents):
        """Inverted index should be created."""
        inverted_index_path = tmp_path / "index.json"
        stop_words = frozenset({"is", "a", "the", "of", "and"})

        index(json_wrapper, sample_registry, inverted_index_path, "utf-8", stop_words)

        assert inverted_index_path.exists()
        content = json.loads(inverted_index_path.read_text(encoding="utf-8"))
        assert len(content) > 0

    def test_excludes_stopwords(self, tmp_path, json_wrapper, sample_registry, sample_documents):
        """Stopwords should not appear in the index."""
        inverted_index_path = tmp_path / "index.json"
        stop_words = frozenset({"is", "a", "the", "of", "and"})

        index(json_wrapper, sample_registry, inverted_index_path, "utf-8", stop_words)

        content = json.loads(inverted_index_path.read_text(encoding="utf-8"))
        for sw in stop_words:
            assert sw not in content

    def test_no_pending_docs_early_return(self, tmp_path, json_wrapper):
        """If no pending documents exist, it should return early."""
        registry_path = tmp_path / "reg.json"
        registry = {"documents": {"1": {"original_path": "/x", "status": "indexed"}}}
        registry_path.write_text(json.dumps(registry), encoding="utf-8")
        inverted_index_path = tmp_path / "index.json"

        index(json_wrapper, registry_path, inverted_index_path, "utf-8", frozenset())

        assert not inverted_index_path.exists()

    def test_updates_registry_after_index(self, tmp_path, json_wrapper, sample_registry, sample_documents):
        """After indexing, document status should become 'indexed'."""
        inverted_index_path = tmp_path / "index.json"

        index(json_wrapper, sample_registry, inverted_index_path, "utf-8", frozenset())

        content = json.loads(sample_registry.read_text(encoding="utf-8"))
        for doc_info in content["documents"].values():
            assert doc_info["status"] == "indexed"

    def test_merges_with_existing_index(self, tmp_path, json_wrapper, sample_documents):
        """New index should merge with an existing one."""
        docs_dir = sample_documents
        files = sorted(docs_dir.iterdir())

        # First index only the first document
        registry_path = tmp_path / "reg.json"
        registry = {
            "documents": {
                "1": {"original_path": str(files[0]), "status": "pending indexing"},
            }
        }
        registry_path.write_text(json.dumps(registry), encoding="utf-8")
        inverted_index_path = tmp_path / "index.json"

        index(json_wrapper, registry_path, inverted_index_path, "utf-8", frozenset())

        first_index = json.loads(inverted_index_path.read_text(encoding="utf-8"))
        first_term_count = len(first_index)

        # Now add the second document
        registry["documents"]["2"] = {"original_path": str(files[1]), "status": "pending indexing"}
        registry_path.write_text(json.dumps(registry), encoding="utf-8")

        index(json_wrapper, registry_path, inverted_index_path, "utf-8", frozenset())

        merged_index = json.loads(inverted_index_path.read_text(encoding="utf-8"))
        assert len(merged_index) >= first_term_count

    def test_handles_corrupted_existing_index(self, tmp_path, json_wrapper, sample_registry, sample_documents):
        """Corrupted index should be handled gracefully."""
        inverted_index_path = tmp_path / "index.json"
        inverted_index_path.write_text("corrupted{{{", encoding="utf-8")

        # Should not raise an error
        index(json_wrapper, sample_registry, inverted_index_path, "utf-8", frozenset())

        content = json.loads(inverted_index_path.read_text(encoding="utf-8"))
        assert len(content) > 0
