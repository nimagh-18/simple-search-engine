"""
Tests for utils.py
=================
Tests for get_batched_terms and JsonWrapper.
"""

import json
from pathlib import Path

import pytest

from simple_search_engine.utils import JsonWrapper, get_batched_terms


# ══════════════════════════════════════════════════════════════════════════════
# get_batched_terms
# ══════════════════════════════════════════════════════════════════════════════


class TestGetBatchedTerms:
    """Test the itertools.pairwise wrapper."""

    def test_normal_input(self):
        """Normal input should yield consecutive pairs."""
        result = list(get_batched_terms(["a", "b", "c"]))
        assert result == [("a", "b"), ("b", "c")]

    def test_two_elements(self):
        """Two elements should yield one pair."""
        result = list(get_batched_terms(["x", "y"]))
        assert result == [("x", "y")]

    def test_single_element(self):
        """One element should yield empty (cannot form a pair)."""
        result = list(get_batched_terms(["only"]))
        assert result == []

    def test_empty_input(self):
        """Empty input should yield empty."""
        result = list(get_batched_terms([]))
        assert result == []

    def test_four_elements(self):
        """Four elements should yield three pairs."""
        result = list(get_batched_terms(["a", "b", "c", "d"]))
        assert result == [("a", "b"), ("b", "c"), ("c", "d")]

    def test_generator_input(self):
        """Should work with generators."""
        gen = (x for x in ["p", "q", "r"])
        result = list(get_batched_terms(gen))
        assert result == [("p", "q"), ("q", "r")]

    def test_string_input(self):
        """String is also iterable — should yield character pairs."""
        result = list(get_batched_terms("abc"))
        assert result == [("a", "b"), ("b", "c")]


# ══════════════════════════════════════════════════════════════════════════════
# JsonWrapper
# ══════════════════════════════════════════════════════════════════════════════


class TestJsonWrapper:
    """Test JsonWrapper.load and JsonWrapper.save."""

    def test_save_and_load_roundtrip(self, tmp_path, json_wrapper):
        """Save and load should preserve data."""
        data = {"key": "value", "nested": {"a": 1}}
        path = tmp_path / "test.json"
        json_wrapper.save(path, data)
        loaded = json_wrapper.load(path)
        assert loaded == data

    def test_load_converts_digit_keys(self, tmp_path, json_wrapper):
        """Numeric string keys should be converted to int."""
        data = {"1": {"name": "doc1"}, "2": {"name": "doc2"}}
        path = tmp_path / "digits.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        loaded = json_wrapper.load(path)
        assert 1 in loaded
        assert 2 in loaded
        assert "1" not in loaded

    def test_load_preserves_non_digit_keys(self, tmp_path, json_wrapper):
        """Non-numeric keys should remain unchanged."""
        data = {"hello": "world", "foo": "bar"}
        path = tmp_path / "strings.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        loaded = json_wrapper.load(path)
        assert "hello" in loaded
        assert "foo" in loaded

    def test_load_mixed_keys(self, tmp_path, json_wrapper):
        """Mix of numeric and non-numeric keys."""
        data = {"1": "a", "name": "b", "42": "c"}
        path = tmp_path / "mixed.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        loaded = json_wrapper.load(path)
        assert 1 in loaded
        assert "name" in loaded
        assert 42 in loaded

    def test_save_creates_file(self, tmp_path, json_wrapper):
        """save should create a new file."""
        path = tmp_path / "new_file.json"
        assert not path.exists()
        json_wrapper.save(path, {"test": True})
        assert path.exists()

    def test_save_overwrites_existing(self, tmp_path, json_wrapper):
        """save should replace existing file contents."""
        path = tmp_path / "overwrite.json"
        json_wrapper.save(path, {"old": True})
        json_wrapper.save(path, {"new": True})
        loaded = json_wrapper.load(path)
        assert "new" in loaded
        assert "old" not in loaded

    def test_save_with_indent(self, tmp_path, json_wrapper):
        """Output should be indented (readable)."""
        path = tmp_path / "indented.json"
        json_wrapper.save(path, {"a": 1})
        content = path.read_text(encoding="utf-8")
        assert "\n" in content
        assert "  " in content

    def test_load_empty_dict(self, tmp_path, json_wrapper):
        """Loading an empty dict."""
        path = tmp_path / "empty.json"
        path.write_text("{}", encoding="utf-8")
        loaded = json_wrapper.load(path)
        assert loaded == {}

    def test_load_invalid_json_raises(self, tmp_path, json_wrapper):
        """Corrupted JSON should raise an error."""
        path = tmp_path / "invalid.json"
        path.write_text("not valid json{{{", encoding="utf-8")
        with pytest.raises(json.JSONDecodeError):
            json_wrapper.load(path)

    def test_load_nonexistent_file_raises(self, tmp_path, json_wrapper):
        """Nonexistent file should raise FileNotFoundError."""
        path = tmp_path / "nonexistent.json"
        with pytest.raises(FileNotFoundError):
            json_wrapper.load(path)

    def test_encoding_parameter(self, tmp_path):
        """Custom encoding should work."""
        wrapper = JsonWrapper("ascii")
        path = tmp_path / "ascii.json"
        wrapper.save(path, {"key": "value"})
        loaded = wrapper.load(path)
        assert loaded == {"key": "value"}

    def test_nested_digit_keys(self, tmp_path, json_wrapper):
        """Numeric keys in nested levels should also be converted."""
        data = {"outer": {"1": "inner_val"}}
        path = tmp_path / "nested_digits.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        loaded = json_wrapper.load(path)
        assert 1 in loaded["outer"]
