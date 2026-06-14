"""
Tests for ranking/ranking.py
=============================
Tests for rank_documents.
"""

import pytest

from simple_search_engine.ranking.ranking import rank_documents


class TestRankDocuments:
    """Tests document ranking based on TF-IDF."""

    def test_higher_score_first(self):
        """The document with the higher score should come first."""
        tfidf = {
            1: {"python": 0.5, "code": 0.3},
            2: {"python": 1.5, "code": 0.8},
        }
        result = rank_documents([1, 2], ["python", "code"], tfidf)
        assert result[0] == 2

    def test_empty_doc_ids(self):
        """An empty list should return an empty list."""
        result = rank_documents([], ["python"], {})
        assert result == []

    def test_missing_term_score_zero(self):
        """A term missing from a document contributes 0."""
        tfidf = {1: {"java": 2.0}, 2: {"python": 3.0}}
        result = rank_documents([1, 2], ["python"], tfidf)
        assert result[0] == 2

    def test_tie_breaking_stable(self):
        """Equal scores should be processed without errors."""
        tfidf = {1: {"x": 1.0}, 2: {"x": 1.0}}
        result = rank_documents([1, 2], ["x"], tfidf)
        assert set(result) == {1, 2}

    def test_three_docs_ranking(self):
        """Three documents with different scores."""
        tfidf = {
            1: {"a": 1.0, "b": 0.5},
            2: {"a": 2.0, "b": 1.0},
            3: {"a": 0.5, "b": 0.1},
        }
        result = rank_documents([1, 2, 3], ["a", "b"], tfidf)
        assert result == [2, 1, 3]

    def test_empty_query_terms(self):
        """Empty query terms mean every document has score 0."""
        tfidf = {1: {"a": 1.0}, 2: {"b": 2.0}}
        result = rank_documents([1, 2], [], tfidf)
        assert set(result) == {1, 2}

    def test_doc_not_in_tfidf(self):
        """A doc_id missing from tfidf has score 0."""
        tfidf = {1: {"a": 1.0}}
        result = rank_documents([1, 2], ["a"], tfidf)
        assert result[0] == 1  # doc 1 has score, doc 2 doesn't

    def test_single_doc(self):
        """Only one document."""
        tfidf = {1: {"term": 0.5}}
        result = rank_documents([1], ["term"], tfidf)
        assert result == [1]

    def test_multiple_query_terms(self):
        """Multiple terms should have their scores summed."""
        tfidf = {
            1: {"a": 1.0, "b": 2.0, "c": 3.0},
            2: {"a": 5.0},  # total: 5.0
        }
        # doc 1: 1+2+3=6, doc 2: 5+0+0=5
        result = rank_documents([1, 2], ["a", "b", "c"], tfidf)
        assert result[0] == 1

    def test_preserves_all_doc_ids(self):
        """All input doc_ids should be preserved in the output."""
        tfidf = {1: {"a": 1.0}, 2: {"b": 2.0}, 3: {"c": 3.0}}
        result = rank_documents([1, 2, 3], ["a"], tfidf)
        assert set(result) == {1, 2, 3}

    def test_descending_order(self):
        """The output should be sorted in descending score order."""
        tfidf = {
            1: {"x": 1.0},
            2: {"x": 3.0},
            3: {"x": 2.0},
        }
        result = rank_documents([1, 2, 3], ["x"], tfidf)
        assert result == [2, 3, 1]

    def test_input_order_irrelevant(self):
        """The input order of doc_ids should not affect the output."""
        tfidf = {1: {"x": 1.0}, 2: {"x": 3.0}, 3: {"x": 2.0}}
        result1 = rank_documents([1, 2, 3], ["x"], tfidf)
        result2 = rank_documents([3, 1, 2], ["x"], tfidf)
        assert result1 == result2
