"""
Tests for io/create_json.py
==========================
Tests for initialize_or_update_registry under various conditions.
"""

import json

import pytest

from simple_search_engine.io.create_json import initialize_or_update_registry


class TestInitializeOrUpdateRegistry:
    """Test registry creation and updates."""

    def test_creates_new_registry(self, tmp_path, sample_documents):
        """If registry doesn't exist, it should be created."""
        registry_path = tmp_path / "new_registry.json"
        assert not registry_path.exists()

        initialize_or_update_registry(registry_path, sample_documents, "utf-8")

        assert registry_path.exists()
        content = json.loads(registry_path.read_text(encoding="utf-8"))
        assert "index_metadata" in content
        assert "documents" in content
        assert "command_history" in content

    def test_registers_all_txt_files(self, tmp_path, sample_documents):
        """All .txt files should be registered."""
        registry_path = tmp_path / "reg.json"
        initialize_or_update_registry(registry_path, sample_documents, "utf-8")

        content = json.loads(registry_path.read_text(encoding="utf-8"))
        txt_count = sum(1 for f in sample_documents.iterdir() if f.suffix == ".txt")
        assert content["index_metadata"]["total_documents"] == txt_count

    def test_ignores_non_txt_files(self, tmp_path):
        """Non-txt files should not be registered."""
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        (docs_dir / "readme.md").write_text("# Hello", encoding="utf-8")
        (docs_dir / "data.csv").write_text("a,b,c", encoding="utf-8")
        (docs_dir / "valid.txt").write_text("text content", encoding="utf-8")

        registry_path = tmp_path / "reg.json"
        initialize_or_update_registry(registry_path, docs_dir, "utf-8")

        content = json.loads(registry_path.read_text(encoding="utf-8"))
        assert content["index_metadata"]["total_documents"] == 1

    def test_does_not_duplicate_existing_docs(self, tmp_path, sample_documents):
        """Re-running should not duplicate existing files."""
        registry_path = tmp_path / "reg.json"

        initialize_or_update_registry(registry_path, sample_documents, "utf-8")
        first_content = json.loads(registry_path.read_text(encoding="utf-8"))
        first_count = first_content["index_metadata"]["total_documents"]

        initialize_or_update_registry(registry_path, sample_documents, "utf-8")
        second_content = json.loads(registry_path.read_text(encoding="utf-8"))
        second_count = second_content["index_metadata"]["total_documents"]

        assert first_count == second_count

    def test_adds_new_docs_to_existing_registry(self, tmp_path, sample_documents):
        """New files should be added to the existing registry."""
        registry_path = tmp_path / "reg.json"

        initialize_or_update_registry(registry_path, sample_documents, "utf-8")
        first_content = json.loads(registry_path.read_text(encoding="utf-8"))
        first_count = first_content["index_metadata"]["total_documents"]

        # Add a new file
        (sample_documents / "new_doc.txt").write_text("brand new document", encoding="utf-8")

        initialize_or_update_registry(registry_path, sample_documents, "utf-8")
        second_content = json.loads(registry_path.read_text(encoding="utf-8"))
        second_count = second_content["index_metadata"]["total_documents"]

        assert second_count == first_count + 1

    def test_document_fields(self, tmp_path, sample_documents):
        """Each document should have all required fields."""
        registry_path = tmp_path / "reg.json"
        initialize_or_update_registry(registry_path, sample_documents, "utf-8")

        content = json.loads(registry_path.read_text(encoding="utf-8"))
        for doc_id, doc_info in content["documents"].items():
            assert "original_path" in doc_info
            assert "added_at" in doc_info
            assert "file_hash" in doc_info
            assert "file_size" in doc_info
            assert "last_modified" in doc_info
            assert "status" in doc_info
            assert "metadata" in doc_info
            assert doc_info["status"] == "pending indexing"

    def test_document_metadata(self, tmp_path, sample_documents):
        """Each document's metadata should have title and type."""
        registry_path = tmp_path / "reg.json"
        initialize_or_update_registry(registry_path, sample_documents, "utf-8")

        content = json.loads(registry_path.read_text(encoding="utf-8"))
        for doc_info in content["documents"].values():
            metadata = doc_info["metadata"]
            assert "title" in metadata
            assert "type" in metadata
            assert metadata["type"] == ".txt"

    def test_command_history_recorded(self, tmp_path, sample_documents):
        """Each addition should be recorded in command_history."""
        registry_path = tmp_path / "reg.json"
        initialize_or_update_registry(registry_path, sample_documents, "utf-8")

        content = json.loads(registry_path.read_text(encoding="utf-8"))
        num_docs = content["index_metadata"]["total_documents"]
        assert len(content["command_history"]) == num_docs

    def test_command_history_fields(self, tmp_path, sample_documents):
        """Each history record should have the required fields."""
        registry_path = tmp_path / "reg.json"
        initialize_or_update_registry(registry_path, sample_documents, "utf-8")

        content = json.loads(registry_path.read_text(encoding="utf-8"))
        for entry in content["command_history"]:
            assert "timestamp" in entry
            assert "command" in entry
            assert entry["command"] == "add"
            assert "doc_id" in entry
            assert "path" in entry

    def test_handles_corrupted_json(self, tmp_path, sample_documents):
        """Corrupted JSON should be handled gracefully by starting fresh."""
        registry_path = tmp_path / "reg.json"
        registry_path.write_text("this is not json{{{", encoding="utf-8")

        initialize_or_update_registry(registry_path, sample_documents, "utf-8")

        content = json.loads(registry_path.read_text(encoding="utf-8"))
        assert content["index_metadata"]["total_documents"] > 0

    def test_empty_documents_dir(self, tmp_path):
        """Empty directory should create an empty registry."""
        docs_dir = tmp_path / "empty_docs"
        docs_dir.mkdir()
        registry_path = tmp_path / "reg.json"

        initialize_or_update_registry(registry_path, docs_dir, "utf-8")

        content = json.loads(registry_path.read_text(encoding="utf-8"))
        assert content["index_metadata"]["total_documents"] == 0
        assert content["documents"] == {}

    def test_incremental_doc_ids(self, tmp_path, sample_documents):
        """doc_ids should be sequential and incrementing."""
        registry_path = tmp_path / "reg.json"
        initialize_or_update_registry(registry_path, sample_documents, "utf-8")

        content = json.loads(registry_path.read_text(encoding="utf-8"))
        doc_ids = sorted(int(k) for k in content["documents"].keys())
        assert doc_ids == list(range(1, len(doc_ids) + 1))

    def test_last_updated_is_set(self, tmp_path, sample_documents):
        """last_updated should have a value."""
        registry_path = tmp_path / "reg.json"
        initialize_or_update_registry(registry_path, sample_documents, "utf-8")

        content = json.loads(registry_path.read_text(encoding="utf-8"))
        assert content["index_metadata"]["last_updated"] != ""
        assert content["index_metadata"]["last_updated"] is not None

    def test_version_is_set(self, tmp_path, sample_documents):
        """version should be 1.0."""
        registry_path = tmp_path / "reg.json"
        initialize_or_update_registry(registry_path, sample_documents, "utf-8")

        content = json.loads(registry_path.read_text(encoding="utf-8"))
        assert content["index_metadata"]["version"] == 1.0
