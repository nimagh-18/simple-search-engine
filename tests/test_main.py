"""
Tests for __main__.py
=====================
Tests for extract_query_terms and load_resources.
"""

import json

import pytest

from simple_search_engine.__main__ import extract_query_terms, load_resources
from simple_search_engine.query.node_types import AndNode, NotNode, OrNode, PhraseNode, WordNode
from simple_search_engine.utils import JsonWrapper

# ══════════════════════════════════════════════════════════════════════════════
# extract_query_terms
# ══════════════════════════════════════════════════════════════════════════════


class TestExtractQueryTerms:
    """Tests extracting query terms from the AST."""

    def test_word_node(self):
        """WordNode should return a single-item list."""
        node = WordNode("hello")
        assert extract_query_terms(node) == ["hello"]

    def test_phrase_node(self):
        """PhraseNode should split the words."""
        node = PhraseNode("machine learning")
        assert extract_query_terms(node) == ["machine", "learning"]

    def test_and_node(self):
        """AndNode should collect terms from both sides."""
        node = AndNode(WordNode("a"), WordNode("b"))
        assert extract_query_terms(node) == ["a", "b"]

    def test_or_node(self):
        """OrNode should collect terms from both sides."""
        node = OrNode(WordNode("x"), WordNode("y"))
        assert extract_query_terms(node) == ["x", "y"]

    def test_not_node(self):
        """NotNode should return an empty list."""
        node = NotNode(WordNode("excluded"))
        assert extract_query_terms(node) == []

    def test_nested_and_or(self):
        """(a & b) | c should return a, b, and c."""
        node = OrNode(AndNode(WordNode("a"), WordNode("b")), WordNode("c"))
        assert extract_query_terms(node) == ["a", "b", "c"]

    def test_nested_with_not(self):
        """a & !b should return only a."""
        node = AndNode(WordNode("a"), NotNode(WordNode("b")))
        assert extract_query_terms(node) == ["a"]

    def test_phrase_in_and(self):
        """ "hello world" & test should return hello, world, and test."""
        node = AndNode(PhraseNode("hello world"), WordNode("test"))
        result = extract_query_terms(node)
        assert result == ["hello", "world", "test"]

    def test_complex_tree(self):
        """((a & b) | "c d") & !e should return a, b, c, and d."""
        node = AndNode(
            OrNode(
                AndNode(WordNode("a"), WordNode("b")),
                PhraseNode("c d"),
            ),
            NotNode(WordNode("e")),
        )
        result = extract_query_terms(node)
        assert result == ["a", "b", "c", "d"]

    def test_deeply_nested_not(self):
        """!!a - NotNode(NotNode(WordNode)) - both NOT nodes return empty results."""
        node = NotNode(NotNode(WordNode("a")))
        assert extract_query_terms(node) == []

    def test_phrase_three_words(self):
        """A three-word PhraseNode."""
        node = PhraseNode("a b c")
        assert extract_query_terms(node) == ["a", "b", "c"]


# ══════════════════════════════════════════════════════════════════════════════
# load_resources
# ══════════════════════════════════════════════════════════════════════════════


class TestLoadResources:
    """Tests load_resources."""

    def test_missing_tfidf_raises(self, tmp_path, json_wrapper):
        """A missing tfidf file should raise FileNotFoundError."""
        registry_path = tmp_path / "reg.json"
        registry_path.write_text("{}", encoding="utf-8")
        inv_path = tmp_path / "inv.json"
        tfidf_path = tmp_path / "nonexistent_tfidf.json"

        with pytest.raises(FileNotFoundError):
            load_resources(json_wrapper, registry_path, inv_path, tfidf_path)

    def test_missing_registry_raises(self, tmp_path, json_wrapper):
        """A missing registry file should raise FileNotFoundError."""
        registry_path = tmp_path / "nonexistent_reg.json"
        inv_path = tmp_path / "inv.json"
        tfidf_path = tmp_path / "tfidf.json"
        tfidf_path.write_text("{}", encoding="utf-8")

        with pytest.raises(FileNotFoundError):
            load_resources(json_wrapper, registry_path, inv_path, tfidf_path)

    def test_successful_load(self, tmp_path, json_wrapper):
        """A successful load should return three values."""
        registry_path = tmp_path / "reg.json"
        inv_path = tmp_path / "inv.json"
        tfidf_path = tmp_path / "tfidf.json"

        registry = {"documents": {"1": {"title": "doc1"}}}
        inv = {"hello": {"1": [0]}}
        tfidf = {"1": {"hello": 0.5}}

        json_wrapper.save(registry_path, registry)
        json_wrapper.save(inv_path, inv)
        json_wrapper.save(tfidf_path, tfidf)

        tfidf_matrix, invert_index, documents = load_resources(
            json_wrapper,
            registry_path,
            inv_path,
            tfidf_path,
        )

        assert tfidf_matrix is not None
        assert invert_index is not None
        assert documents is not None

    def test_returns_documents_section(self, tmp_path, json_wrapper):
        """The third return value should be the registry's documents section."""
        registry_path = tmp_path / "reg.json"
        inv_path = tmp_path / "inv.json"
        tfidf_path = tmp_path / "tfidf.json"

        registry = {"documents": {"1": {"title": "test_doc"}}}
        json_wrapper.save(registry_path, registry)
        json_wrapper.save(inv_path, {})
        json_wrapper.save(tfidf_path, {})

        _, _, documents = load_resources(json_wrapper, registry_path, inv_path, tfidf_path)
        assert 1 in documents  # key converted to int
        assert documents[1]["title"] == "test_doc"
