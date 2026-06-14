"""
Tests for query/evaluater.py
============================
Tests for QueryEvaluator and _get_kgram_candidates.
"""

from simple_search_engine.query.evaluater import QueryEvaluator, _get_kgram_candidates
from simple_search_engine.query.node_types import AndNode, NotNode, OrNode, PhraseNode, WordNode

# ══════════════════════════════════════════════════════════════════════════════
# _get_kgram_candidates (helper function)
# ══════════════════════════════════════════════════════════════════════════════


class TestGetKgramCandidates:
    """Direct tests for the _get_kgram_candidates helper function."""

    def test_exact_match(self, sample_kgram_index):
        """A full word should return itself as a candidate."""
        candidates = _get_kgram_candidates("machine", sample_kgram_index)
        assert "machine" in candidates

    def test_prefix_wildcard(self, sample_kgram_index):
        """learn* should find learning."""
        candidates = _get_kgram_candidates("learn*", sample_kgram_index)
        assert "learning" in candidates

    def test_suffix_wildcard(self, sample_kgram_index):
        """*work should find network."""
        candidates = _get_kgram_candidates("*work", sample_kgram_index)
        assert "network" in candidates

    def test_infix_wildcard(self, sample_kgram_index):
        """*earn* should find learning."""
        candidates = _get_kgram_candidates("*earn*", sample_kgram_index)
        assert "learning" in candidates

    def test_both_ends_wildcard(self, sample_kgram_index):
        """ne*k combines prefix ne and suffix k."""
        candidates = _get_kgram_candidates("ne*k", sample_kgram_index)
        assert "network" in candidates

    def test_no_matching_candidates(self, sample_kgram_index):
        """A word with no candidates."""
        candidates = _get_kgram_candidates("zzxyz*", sample_kgram_index)
        assert candidates == set()

    def test_only_stars_returns_empty(self):
        """A lone * should return empty because there is no non-star bigram."""
        candidates = _get_kgram_candidates("*", {})
        assert candidates == set()

    def test_empty_kgram_index(self):
        """An empty index should return empty."""
        candidates = _get_kgram_candidates("hello", {})
        assert candidates == set()


# ══════════════════════════════════════════════════════════════════════════════
# visit_word — Exact Match
# ══════════════════════════════════════════════════════════════════════════════


class TestVisitWord:
    """Tests visit_word for normal words."""

    def test_existing_word(self, sample_inverted_index, sample_tfidf, sample_kgram_index):
        """An existing word should return doc_ids and positions."""
        evaluator = QueryEvaluator(sample_inverted_index, sample_tfidf, sample_kgram_index)
        result = evaluator.visit_word(WordNode("machine"))
        assert 1 in result
        assert result[1] == [0]

    def test_nonexistent_word(self, sample_inverted_index, sample_tfidf, sample_kgram_index):
        """A nonexistent word should return empty."""
        evaluator = QueryEvaluator(sample_inverted_index, sample_tfidf, sample_kgram_index)
        result = evaluator.visit_word(WordNode("zzxnonexistent"))
        assert result == {}

    def test_word_in_multiple_docs(self, sample_inverted_index, sample_tfidf, sample_kgram_index):
        """A word that appears in multiple documents."""
        evaluator = QueryEvaluator(sample_inverted_index, sample_tfidf, sample_kgram_index)
        result = evaluator.visit_word(WordNode("learning"))
        assert 1 in result
        assert 2 in result


# ══════════════════════════════════════════════════════════════════════════════
# visit_word — Wildcard
# ══════════════════════════════════════════════════════════════════════════════


class TestVisitWordWildcard:
    """Tests visit_word with wildcards."""

    def test_prefix_wildcard(self, sample_inverted_index, sample_tfidf, sample_kgram_index):
        """learn* should find learning."""
        evaluator = QueryEvaluator(sample_inverted_index, sample_tfidf, sample_kgram_index)
        result = evaluator.visit_word(WordNode("learn*"))
        # learning appears in docs 1 and 2
        assert 1 in result or 2 in result

    def test_suffix_wildcard(self, sample_inverted_index, sample_tfidf, sample_kgram_index):
        """*work should find network."""
        evaluator = QueryEvaluator(sample_inverted_index, sample_tfidf, sample_kgram_index)
        result = evaluator.visit_word(WordNode("*work"))
        assert 5 in result  # network is in doc 5

    def test_wildcard_no_match(self, sample_inverted_index, sample_tfidf, sample_kgram_index):
        """A wildcard with no results."""
        evaluator = QueryEvaluator(sample_inverted_index, sample_tfidf, sample_kgram_index)
        result = evaluator.visit_word(WordNode("zzxyz*"))
        assert result == {}

    def test_wildcard_merged_sorted(self, sample_inverted_index, sample_tfidf, sample_kgram_index):
        """Wildcard results should be sorted."""
        evaluator = QueryEvaluator(sample_inverted_index, sample_tfidf, sample_kgram_index)
        result = evaluator.visit_word(WordNode("net*"))
        doc_ids = list(result.keys())
        assert doc_ids == sorted(doc_ids)


# ══════════════════════════════════════════════════════════════════════════════
# visit_phrase
# ══════════════════════════════════════════════════════════════════════════════


class TestVisitPhrase:
    """Tests visit_phrase."""

    def test_existing_phrase(self, sample_inverted_index, sample_tfidf, sample_kgram_index):
        """ "machine learning" should find doc 1."""
        evaluator = QueryEvaluator(sample_inverted_index, sample_tfidf, sample_kgram_index)
        result = evaluator.visit_phrase(PhraseNode("machine learning"))
        assert 1 in result

    def test_phrase_not_found(self, sample_inverted_index, sample_tfidf, sample_kgram_index):
        """A phrase that does not exist."""
        evaluator = QueryEvaluator(sample_inverted_index, sample_tfidf, sample_kgram_index)
        result = evaluator.visit_phrase(PhraseNode("learning machine"))
        # "learning machine" is reversed, so it should not match.
        # learning at pos 1, machine at pos 0 -> pos2 - pos1 = 0 - 1 = -1 != 1
        assert 1 not in result

    def test_phrase_stricter_than_and(self, sample_inverted_index, sample_tfidf, sample_kgram_index):
        """Phrase should be a subset of AND."""
        evaluator = QueryEvaluator(sample_inverted_index, sample_tfidf, sample_kgram_index)
        phrase_result = evaluator.visit_phrase(PhraseNode("machine learning"))
        and_result = evaluator.visit_and(AndNode(WordNode("machine"), WordNode("learning")))
        assert set(phrase_result.keys()).issubset(set(and_result.keys()))

    def test_search_engine_phrase(self, sample_inverted_index, sample_tfidf, sample_kgram_index):
        """ "search engine" should find doc 4."""
        evaluator = QueryEvaluator(sample_inverted_index, sample_tfidf, sample_kgram_index)
        result = evaluator.visit_phrase(PhraseNode("search engine"))
        assert 4 in result


# ══════════════════════════════════════════════════════════════════════════════
# visit_and
# ══════════════════════════════════════════════════════════════════════════════


class TestVisitAnd:
    """Tests visit_and."""

    def test_common_docs(self, sample_inverted_index, sample_tfidf, sample_kgram_index):
        """AND should return only common documents."""
        evaluator = QueryEvaluator(sample_inverted_index, sample_tfidf, sample_kgram_index)
        result = evaluator.visit_and(AndNode(WordNode("machine"), WordNode("learning")))
        assert 1 in result  # both are in doc 1

    def test_no_common_docs(self, sample_inverted_index, sample_tfidf, sample_kgram_index):
        """AND with no shared members should be empty."""
        evaluator = QueryEvaluator(sample_inverted_index, sample_tfidf, sample_kgram_index)
        result = evaluator.visit_and(AndNode(WordNode("machine"), WordNode("network")))
        assert result == {}

    def test_and_preserves_all_positions(self, sample_inverted_index, sample_tfidf, sample_kgram_index):
        """AND should preserve the positions of both terms."""
        evaluator = QueryEvaluator(sample_inverted_index, sample_tfidf, sample_kgram_index)
        result = evaluator.visit_and(AndNode(WordNode("machine"), WordNode("learning")))
        # doc 1: machine=[0], learning=[1] -> positions = [0, 1]
        assert 1 in result
        assert 0 in result[1]
        assert 1 in result[1]


# ══════════════════════════════════════════════════════════════════════════════
# visit_or
# ══════════════════════════════════════════════════════════════════════════════


class TestVisitOr:
    """Tests visit_or."""

    def test_union_docs(self, sample_inverted_index, sample_tfidf, sample_kgram_index):
        """OR should return the union of documents."""
        evaluator = QueryEvaluator(sample_inverted_index, sample_tfidf, sample_kgram_index)
        result = evaluator.visit_or(OrNode(WordNode("machine"), WordNode("network")))
        assert 1 in result  # machine
        assert 5 in result  # network

    def test_or_with_overlap(self, sample_inverted_index, sample_tfidf, sample_kgram_index):
        """OR with an overlapping member."""
        evaluator = QueryEvaluator(sample_inverted_index, sample_tfidf, sample_kgram_index)
        result = evaluator.visit_or(OrNode(WordNode("machine"), WordNode("learning")))
        assert 1 in result  # both
        assert 2 in result  # learning only

    def test_or_idempotent(self, sample_inverted_index, sample_tfidf, sample_kgram_index):
        """X | X should be equal to X."""
        evaluator = QueryEvaluator(sample_inverted_index, sample_tfidf, sample_kgram_index)
        single = evaluator.visit_word(WordNode("machine"))
        doubled = evaluator.visit_or(OrNode(WordNode("machine"), WordNode("machine")))
        assert set(single.keys()) == set(doubled.keys())


# ══════════════════════════════════════════════════════════════════════════════
# visit_not
# ══════════════════════════════════════════════════════════════════════════════


class TestVisitNot:
    """Tests visit_not."""

    def test_not_excludes_docs(self, sample_inverted_index, sample_tfidf, sample_kgram_index):
        """NOT should exclude the specified documents."""
        evaluator = QueryEvaluator(sample_inverted_index, sample_tfidf, sample_kgram_index)
        result = evaluator.visit_not(NotNode(WordNode("machine")))
        assert 1 not in result  # machine is in doc 1
        # The other documents should remain
        assert 2 in result
        assert 3 in result
        assert 4 in result
        assert 5 in result

    def test_not_nonexistent(self, sample_inverted_index, sample_tfidf, sample_kgram_index):
        """NOT on a nonexistent word returns all documents."""
        evaluator = QueryEvaluator(sample_inverted_index, sample_tfidf, sample_kgram_index)
        result = evaluator.visit_not(NotNode(WordNode("zzxnonexistent")))
        assert set(result.keys()) == set(sample_tfidf.keys())

    def test_not_returns_empty_positions(self, sample_inverted_index, sample_tfidf, sample_kgram_index):
        """NOT should return empty positions."""
        evaluator = QueryEvaluator(sample_inverted_index, sample_tfidf, sample_kgram_index)
        result = evaluator.visit_not(NotNode(WordNode("machine")))
        for positions in result.values():
            assert positions == []

    def test_not_all_docs(self, sample_inverted_index, sample_tfidf, sample_kgram_index):
        """NOT over all documents should return an empty set."""
        # Build an evaluator that includes all doc_ids in the inverted index.
        evaluator = QueryEvaluator(sample_inverted_index, sample_tfidf, sample_kgram_index)
        # Instead of NOT on a single term, use NOT over an OR of all documents.
        # The simplest approach is NOT on a word that appears in all 5 documents.
        # Since no word appears in all 5 documents, use accept directly.
        all_words_node = OrNode(
            OrNode(
                OrNode(
                    OrNode(WordNode("machine"), WordNode("deep")),
                    WordNode("natural"),
                ),
                WordNode("search"),
            ),
            WordNode("network"),
        )
        not_node = NotNode(all_words_node)
        result = not_node.accept(evaluator)
        assert result == {}

    def test_double_not_identity(self, sample_inverted_index, sample_tfidf, sample_kgram_index):
        """!!X should be equal to X."""
        evaluator = QueryEvaluator(sample_inverted_index, sample_tfidf, sample_kgram_index)
        original = evaluator.visit_word(WordNode("machine"))
        # !!machine via AST
        double_not_node = NotNode(NotNode(WordNode("machine")))
        double_not_result = double_not_node.accept(evaluator)
        assert set(original.keys()) == set(double_not_result.keys())


# ══════════════════════════════════════════════════════════════════════════════
# Full AST Evaluation (via accept)
# ══════════════════════════════════════════════════════════════════════════════


class TestFullEvaluation:
    """Tests full AST evaluation through accept."""

    def test_simple_word_via_accept(self, sample_inverted_index, sample_tfidf, sample_kgram_index):
        """WordNode.accept should call visit_word."""
        evaluator = QueryEvaluator(sample_inverted_index, sample_tfidf, sample_kgram_index)
        node = WordNode("machine")
        result = node.accept(evaluator)
        assert 1 in result

    def test_compound_query_via_accept(self, sample_inverted_index, sample_tfidf, sample_kgram_index):
        """(machine | deep) & !network."""
        evaluator = QueryEvaluator(sample_inverted_index, sample_tfidf, sample_kgram_index)
        node = AndNode(
            OrNode(WordNode("machine"), WordNode("deep")),
            NotNode(WordNode("network")),
        )
        result = node.accept(evaluator)
        # machine=[1], deep=[2], network=[5]
        # OR(machine, deep) = {1, 2}
        # NOT(network) = {1, 2, 3, 4}
        # AND = {1, 2}
        assert set(result.keys()) == {1, 2}

    def test_and_commutativity(self, sample_inverted_index, sample_tfidf, sample_kgram_index):
        """A & B should equal B & A."""
        evaluator = QueryEvaluator(sample_inverted_index, sample_tfidf, sample_kgram_index)
        ab = AndNode(WordNode("machine"), WordNode("learning")).accept(evaluator)
        ba = AndNode(WordNode("learning"), WordNode("machine")).accept(evaluator)
        assert set(ab.keys()) == set(ba.keys())

    def test_or_commutativity(self, sample_inverted_index, sample_tfidf, sample_kgram_index):
        """A | B should equal B | A."""
        evaluator = QueryEvaluator(sample_inverted_index, sample_tfidf, sample_kgram_index)
        ab = OrNode(WordNode("machine"), WordNode("network")).accept(evaluator)
        ba = OrNode(WordNode("network"), WordNode("machine")).accept(evaluator)
        assert set(ab.keys()) == set(ba.keys())
