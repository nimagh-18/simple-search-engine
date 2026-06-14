"""
Tests for indexing/kgram_index.py
================================
Tests for kgram_index and save_kgram_index.
"""

import json

import pytest

from simple_search_engine.indexing.kgram_index import kgram_index, save_kgram_index
from simple_search_engine.utils import JsonWrapper


class TestKgramIndex:
    """Test k-gram index construction."""

    def test_creates_bigrams(self):
        """Should create correct bigrams."""
        fake_index = {"hello": {1: [0]}, "world": {2: [0]}}
        result = kgram_index(fake_index)
        assert "$h" in result
        assert "hello" in result["$h"]

    def test_dollar_wrapping(self):
        """Word should be wrapped with $: $word$."""
        fake_index = {"ab": {1: [0]}}
        result = kgram_index(fake_index)
        assert "$a" in result
        assert "ab" in result
        assert "b$" in result

    def test_multiple_terms_shared_bigram(self):
        """Multiple words sharing a bigram should be grouped under one key."""
        fake_index = {"network": {1: [0]}, "networks": {2: [0]}}
        result = kgram_index(fake_index)
        assert "network" in result["$n"]
        assert "networks" in result["$n"]

    def test_single_char_word(self):
        """Single-character word: $a$ -> bigrams $a and a$."""
        fake_index = {"a": {1: [0]}}
        result = kgram_index(fake_index)
        assert "$a" in result
        assert "a$" in result
        assert "a" in result["$a"]
        assert "a" in result["a$"]

    def test_two_char_word(self):
        """Two-character word: $ab$ -> $a, ab, b$."""
        fake_index = {"ab": {1: [0]}}
        result = kgram_index(fake_index)
        keys = set(result.keys())
        assert {"$a", "ab", "b$"}.issubset(keys)

    def test_long_word(self):
        """Long word should have all bigrams."""
        fake_index = {"testing": {1: [0]}}
        result = kgram_index(fake_index)
        # $testing$ -> $t, te, es, st, ti, in, ng, g$
        expected_bigrams = ["$t", "te", "es", "st", "ti", "in", "ng", "g$"]
        for bg in expected_bigrams:
            assert bg in result, f"bigram '{bg}' not found"
            assert "testing" in result[bg]

    def test_empty_index(self):
        """Empty index should yield empty output."""
        result = kgram_index({})
        assert result == {}

    def test_result_is_dict(self):
        """Output should be a dict (not defaultdict)."""
        fake_index = {"test": {1: [0]}}
        result = kgram_index(fake_index)
        assert type(result) is dict

    def test_all_values_are_lists(self):
        """All values should be lists."""
        fake_index = {"hello": {1: [0]}, "world": {2: [0]}}
        result = kgram_index(fake_index)
        for v in result.values():
            assert isinstance(v, list)

    def test_no_duplicate_terms_in_bigram(self):
        """A term should not appear twice under the same bigram."""
        # "aa" -> $a, aa, a$ — each bigram should contain "aa" only once
        fake_index = {"aa": {1: [0]}}
        result = kgram_index(fake_index)
        for term_list in result.values():
            assert term_list.count("aa") == 1


class TestSaveKgramIndex:
    """Test saving k-gram index."""

    def test_saves_to_file(self, tmp_path):
        """File should be created."""
        jw = JsonWrapper("utf-8")
        path = tmp_path / "kgram.json"
        fake_index = {"hello": {1: [0]}}

        save_kgram_index(jw, path, fake_index)

        assert path.exists()
        content = json.loads(path.read_text(encoding="utf-8"))
        assert len(content) > 0

    def test_saved_content_matches_kgram_index(self, tmp_path):
        """Saved content should match kgram_index output."""
        jw = JsonWrapper("utf-8")
        path = tmp_path / "kgram.json"
        fake_index = {"test": {1: [0]}, "data": {2: [5]}}

        expected = kgram_index(fake_index)
        save_kgram_index(jw, path, fake_index)

        loaded = jw.load(path)
        assert loaded == expected
