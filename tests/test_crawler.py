"""
Tests for io/crawler.py
=====================
Tests for get_hash_file with various algorithms and conditions.
"""

import hashlib
from pathlib import Path

import pytest

from simple_search_engine.io.crawler import get_hash_file


class TestGetHashFile:
    """Test the get_hash_file function."""

    def test_sha256_default(self, tmp_path):
        """Default sha256 algorithm should produce correct result."""
        file = tmp_path / "test.txt"
        file.write_text("hello world", encoding="utf-8")
        result = get_hash_file(file)
        expected = hashlib.sha256(b"hello world").hexdigest()
        assert result == expected

    def test_md5_algorithm(self, tmp_path):
        """md5 algorithm should produce correct result."""
        file = tmp_path / "test.txt"
        file.write_text("hello world", encoding="utf-8")
        result = get_hash_file(file, algoritm="md5")
        expected = hashlib.md5(b"hello world").hexdigest()
        assert result == expected

    def test_sha1_algorithm(self, tmp_path):
        """sha1 algorithm should produce correct result."""
        file = tmp_path / "test.txt"
        file.write_text("hello world", encoding="utf-8")
        result = get_hash_file(file, algoritm="sha1")
        expected = hashlib.sha1(b"hello world").hexdigest()
        assert result == expected

    def test_empty_file(self, tmp_path):
        """Hash of an empty file should be a known value."""
        file = tmp_path / "empty.txt"
        file.write_bytes(b"")
        result = get_hash_file(file)
        expected = hashlib.sha256(b"").hexdigest()
        assert result == expected

    def test_deterministic(self, tmp_path):
        """Hash of the same file should always be identical."""
        file = tmp_path / "consistent.txt"
        file.write_text("same content", encoding="utf-8")
        hash1 = get_hash_file(file)
        hash2 = get_hash_file(file)
        assert hash1 == hash2

    def test_different_content_different_hash(self, tmp_path):
        """Files with different content should have different hashes."""
        file1 = tmp_path / "a.txt"
        file2 = tmp_path / "b.txt"
        file1.write_text("content A", encoding="utf-8")
        file2.write_text("content B", encoding="utf-8")
        assert get_hash_file(file1) != get_hash_file(file2)

    def test_same_content_same_hash(self, tmp_path):
        """Files with identical content should have identical hashes."""
        file1 = tmp_path / "copy1.txt"
        file2 = tmp_path / "copy2.txt"
        file1.write_text("identical", encoding="utf-8")
        file2.write_text("identical", encoding="utf-8")
        assert get_hash_file(file1) == get_hash_file(file2)

    def test_different_chunk_sizes_same_result(self, tmp_path):
        """Different chunk_size values should produce the same result."""
        file = tmp_path / "chunks.txt"
        file.write_text("a" * 10000, encoding="utf-8")
        hash_small = get_hash_file(file, chunk_size=64)
        hash_large = get_hash_file(file, chunk_size=8192)
        hash_huge = get_hash_file(file, chunk_size=99999)
        assert hash_small == hash_large == hash_huge

    def test_binary_content(self, tmp_path):
        """Hashing binary content should work correctly."""
        file = tmp_path / "binary.bin"
        file.write_bytes(bytes(range(256)))
        result = get_hash_file(file)
        expected = hashlib.sha256(bytes(range(256))).hexdigest()
        assert result == expected

    def test_nonexistent_file_raises(self, tmp_path):
        """Nonexistent file should raise FileNotFoundError."""
        file = tmp_path / "no_such_file.txt"
        with pytest.raises(FileNotFoundError):
            get_hash_file(file)

    def test_hash_length_sha256(self, tmp_path):
        """SHA-256 hash should be 64 hex characters."""
        file = tmp_path / "len.txt"
        file.write_text("x", encoding="utf-8")
        result = get_hash_file(file)
        assert len(result) == 64

    def test_large_file(self, tmp_path):
        """Large file should be hashed without errors."""
        file = tmp_path / "large.txt"
        # ~100KB file
        file.write_text("x" * 100_000, encoding="utf-8")
        result = get_hash_file(file)
        assert isinstance(result, str)
        assert len(result) == 64
