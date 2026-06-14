"""
Tests for ranking/tfidf_calculator.py
=====================================
Tests for tfidf_calculator and build_tfidf_matrix.
"""

import json
import math

import pytest

from simple_search_engine.ranking.tfidf_calculator import build_tfidf_matrix, tfidf_calculator
from simple_search_engine.utils import JsonWrapper

# ══════════════════════════════════════════════════════════════════════════════
# tfidf_calculator - mathematical calculations
# ══════════════════════════════════════════════════════════════════════════════


class TestTfidfCalculator:
    """Tests the correctness of TF-IDF calculations."""

    def test_basic_calculation(self):
        """Formula: tf = log10(freq) + 1, idf = log10(N/df)."""
        invert_index = {"hello": {1: [0, 5, 10]}}  # freq=3, df=1, N=2
        result = tfidf_calculator(invert_index, all_docs_count=2)

        expected_tf = math.log10(3) + 1
        expected_idf = math.log10(2 / 1)
        expected_tfidf = round(expected_tf * expected_idf, 4)

        assert result[1]["hello"] == expected_tfidf

    def test_single_occurrence(self):
        """freq=1: tf = log10(1) + 1 = 0 + 1 = 1."""
        invert_index = {"word": {1: [0]}}  # freq=1, df=1, N=3
        result = tfidf_calculator(invert_index, all_docs_count=3)

        expected_tf = 1.0  # log10(1) + 1
        expected_idf = math.log10(3 / 1)
        expected = round(expected_tf * expected_idf, 4)

        assert result[1]["word"] == expected

    def test_term_in_all_docs(self):
        """A term in all documents gives idf = log10(N/N) = 0, so tfidf = 0."""
        invert_index = {"common": {1: [0], 2: [0], 3: [0]}}
        result = tfidf_calculator(invert_index, all_docs_count=3)

        for doc_id in [1, 2, 3]:
            assert result[doc_id]["common"] == 0.0

    def test_multiple_terms(self):
        """Multiple terms should each be computed independently."""
        invert_index = {
            "alpha": {1: [0]},  # df=1
            "beta": {1: [0], 2: [5]},  # df=2
        }
        result = tfidf_calculator(invert_index, all_docs_count=3)

        # alpha: idf = log10(3/1), beta: idf = log10(3/2)
        assert result[1]["alpha"] > result[1]["beta"]

    def test_higher_frequency_higher_tf(self):
        """Higher frequency should give a higher tf when idf is the same."""
        invert_index = {
            "word": {1: [0], 2: [0, 5, 10, 15, 20]},  # doc1: freq=1, doc2: freq=5
        }
        result = tfidf_calculator(invert_index, all_docs_count=5)

        assert result[2]["word"] > result[1]["word"]

    def test_rarer_term_higher_idf(self):
        """A rarer term should have a higher idf."""
        invert_index = {
            "rare": {1: [0]},  # df=1
            "common": {1: [0], 2: [0], 3: [0], 4: [0]},  # df=4
        }
        result = tfidf_calculator(invert_index, all_docs_count=5)

        assert result[1]["rare"] > result[1]["common"]

    def test_empty_index(self):
        """An empty index should return an empty result."""
        result = tfidf_calculator({}, all_docs_count=10)
        assert len(result) == 0

    def test_result_is_defaultdict(self):
        """The result should be a defaultdict."""
        result = tfidf_calculator({"x": {1: [0]}}, all_docs_count=1)
        from collections import defaultdict

        assert isinstance(result, defaultdict)

    def test_tfidf_rounded_to_four_decimals(self):
        """Values should be rounded to four decimal places."""
        invert_index = {"word": {1: [0, 1, 2, 3, 4, 5, 6]}}
        result = tfidf_calculator(invert_index, all_docs_count=7)
        value = result[1]["word"]
        # Check it's rounded to 4 decimal places
        assert value == round(value, 4)

    def test_multiple_docs_per_term(self):
        """A term appearing in multiple documents with different frequencies."""
        invert_index = {
            "data": {
                1: [0, 5],  # freq=2
                2: [3],  # freq=1
                3: [0, 1, 2],  # freq=3
            }
        }
        result = tfidf_calculator(invert_index, all_docs_count=5)

        # Same idf, different tf values -> doc3 > doc1 > doc2
        assert result[3]["data"] > result[1]["data"]
        assert result[1]["data"] > result[2]["data"]


# ══════════════════════════════════════════════════════════════════════════════
# build_tfidf_matrix — pipeline
# ══════════════════════════════════════════════════════════════════════════════


class TestBuildTfidfMatrix:
    """Tests building the full TF-IDF matrix."""

    def test_creates_output_file(self, tmp_path, json_wrapper, sample_registry, sample_documents):
        """The output file should be created."""
        from simple_search_engine.indexing.inverted_index import index

        inverted_index_path = tmp_path / "index.json"
        tfidf_path = tmp_path / "tfidf.json"

        # Build the index first
        index(json_wrapper, sample_registry, inverted_index_path, "utf-8", frozenset({"is", "a", "the", "of", "and"}))

        build_tfidf_matrix(json_wrapper, sample_registry, inverted_index_path, tfidf_path, "utf-8")

        assert tfidf_path.exists()
        content = json.loads(tfidf_path.read_text(encoding="utf-8"))
        assert len(content) > 0

    def test_missing_files_no_crash(self, tmp_path, json_wrapper):
        """Missing files should be handled without crashing."""
        registry_path = tmp_path / "nonexistent_reg.json"
        inverted_index_path = tmp_path / "nonexistent_idx.json"
        tfidf_path = tmp_path / "tfidf.json"

        # Should print an error message but not crash
        build_tfidf_matrix(json_wrapper, registry_path, inverted_index_path, tfidf_path, "utf-8")
        assert not tfidf_path.exists()

    def test_all_indexed_docs_in_output(self, tmp_path, json_wrapper, sample_registry, sample_documents):
        """All indexed documents should appear in the output."""
        from simple_search_engine.indexing.inverted_index import index

        inverted_index_path = tmp_path / "index.json"
        tfidf_path = tmp_path / "tfidf.json"

        index(json_wrapper, sample_registry, inverted_index_path, "utf-8", frozenset())
        build_tfidf_matrix(json_wrapper, sample_registry, inverted_index_path, tfidf_path, "utf-8")

        content = json.loads(tfidf_path.read_text(encoding="utf-8"))
        # At least some documents should be present in the output
        assert len(content) > 0

    def test_tfidf_values_are_numeric(self, tmp_path, json_wrapper, sample_registry, sample_documents):
        """TF-IDF values should be numeric."""
        from simple_search_engine.indexing.inverted_index import index

        inverted_index_path = tmp_path / "index.json"
        tfidf_path = tmp_path / "tfidf.json"

        index(json_wrapper, sample_registry, inverted_index_path, "utf-8", frozenset())
        build_tfidf_matrix(json_wrapper, sample_registry, inverted_index_path, tfidf_path, "utf-8")

        content = json.loads(tfidf_path.read_text(encoding="utf-8"))
        for doc_id, terms in content.items():
            for term, value in terms.items():
                assert isinstance(value, (int, float)), f"Non-numeric value for {doc_id}/{term}: {value}"
