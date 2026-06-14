"""
Integration tests
=================
End-to-end tests for the full search engine flow using a mini-corpus built in tmp_path.
No dependency on the project's real files.

Also includes corpus-dependent tests from the legacy file, if real files exist.
"""

import json
from pathlib import Path

import pytest

from simple_search_engine.indexing.inverted_index import index
from simple_search_engine.indexing.kgram_index import kgram_index, save_kgram_index
from simple_search_engine.io.create_json import initialize_or_update_registry
from simple_search_engine.query.evaluater import QueryEvaluator
from simple_search_engine.query.parser import QueryParser
from simple_search_engine.ranking.ranking import rank_documents
from simple_search_engine.ranking.tfidf_calculator import build_tfidf_matrix
from simple_search_engine.utils import JsonWrapper

# ══════════════════════════════════════════════════════════════════════════════
# Helper
# ══════════════════════════════════════════════════════════════════════════════


def run_query_on_engine(raw_query: str, inv, tfidf, kg) -> list[int]:
    """Run a query and return a sorted list of doc_ids."""
    parser = QueryParser(raw_query)
    ast = parser.parse()
    evaluator = QueryEvaluator(inv, tfidf, kg)
    result = ast.accept(evaluator)
    return sorted(result.keys())


# ══════════════════════════════════════════════════════════════════════════════
# Integration with mini-corpus
# ══════════════════════════════════════════════════════════════════════════════


class TestIntegrationMiniCorpus:
    """End-to-end tests with a mini-corpus, independent of real files."""

    @pytest.fixture(autouse=True)
    def setup_engine(self, tmp_path, sample_documents):
        """Build the full search engine infrastructure."""
        self.json_wrapper = JsonWrapper("utf-8")
        self.registry_path = tmp_path / ".documents_registry.json"
        self.inverted_index_path = tmp_path / ".invert_index.json"
        self.tfidf_path = tmp_path / ".tfidf_vectors.json"
        self.kgram_path = tmp_path / ".kgram_index.json"
        self.stop_words = frozenset({"is", "a", "the", "of", "and", "to", "in", "on", "at", "an", "which"})

        # 1. Build the registry
        initialize_or_update_registry(self.registry_path, sample_documents, "utf-8")

        # 2. Indexing
        index(self.json_wrapper, self.registry_path, self.inverted_index_path, "utf-8", self.stop_words)

        # 3. TF-IDF
        build_tfidf_matrix(
            self.json_wrapper,
            self.registry_path,
            self.inverted_index_path,
            self.tfidf_path,
            "utf-8",
        )

        # 4. K-gram
        inv = self.json_wrapper.load(self.inverted_index_path)
        save_kgram_index(self.json_wrapper, self.kgram_path, inv)

        # Load resources
        self.inv = self.json_wrapper.load(self.inverted_index_path)
        self.tfidf = self.json_wrapper.load(self.tfidf_path)
        self.kg = self.json_wrapper.load(self.kgram_path)

    def _query(self, raw_query: str) -> list[int]:
        return run_query_on_engine(raw_query, self.inv, self.tfidf, self.kg)

    # ── Exact Word ──────────────────────────────────────────────────────────

    def test_exact_word_found(self):
        """An existing word should return results."""
        result = self._query("machine")
        assert len(result) > 0

    def test_exact_word_not_found(self):
        """A nonexistent word should return an empty result."""
        result = self._query("zzxnonexistent")
        assert result == []

    def test_case_insensitive(self):
        """Lowercase and uppercase should produce the same result."""
        lower = self._query("machine")
        upper = self._query("MACHINE")
        assert lower == upper

    def test_stopword_not_indexed(self):
        """A stopword should not return results."""
        result = self._query("is")
        assert result == []

    # ── AND ──────────────────────────────────────────────────────────────────

    def test_and_basic(self):
        """AND for two terms in one document."""
        result = self._query("machine & learning")
        assert len(result) > 0

    def test_and_no_common(self):
        """AND with no common member."""
        result = self._query("machine & network")
        assert result == []

    # ── OR ───────────────────────────────────────────────────────────────────

    def test_or_union(self):
        """OR should be the union of results."""
        machine = set(self._query("machine"))
        network = set(self._query("network"))
        or_result = set(self._query("machine | network"))
        assert or_result == machine | network

    def test_or_idempotent(self):
        """X | X = X."""
        single = self._query("machine")
        doubled = self._query("machine | machine")
        assert single == doubled

    # ── NOT ──────────────────────────────────────────────────────────────────

    def test_not_excludes(self):
        """NOT should remove the specified doc_ids."""
        all_ids = set(self.tfidf.keys())
        machine_ids = set(self._query("machine"))
        not_result = set(self._query("!machine"))
        assert not_result == all_ids - machine_ids

    def test_not_nonexistent_returns_all(self):
        """NOT on a nonexistent word returns all documents."""
        result = self._query("!zzxnonexistent")
        assert len(result) == len(self.tfidf)

    def test_double_not_identity(self):
        """!!X = X."""
        original = self._query("machine")
        double_not = self._query("!!machine")
        assert original == double_not

    # ── Phrase ───────────────────────────────────────────────────────────────

    def test_phrase_found(self):
        """An existing phrase should return results."""
        result = self._query('"machine learning"')
        assert len(result) > 0

    def test_phrase_wrong_order(self):
        """Incorrect order should not return results."""
        forward = self._query('"machine learning"')
        backward = self._query('"learning machine"')
        assert forward != backward or backward == []

    def test_phrase_stricter_than_and(self):
        """Phrase should be a subset of AND."""
        phrase = set(self._query('"machine learning"'))
        boolean = set(self._query("machine & learning"))
        assert phrase.issubset(boolean)

    def test_search_engine_phrase(self):
        """ "search engine" should be found."""
        result = self._query('"search engine"')
        assert len(result) > 0

    # ── Wildcard ─────────────────────────────────────────────────────────────

    def test_prefix_wildcard(self):
        """learn* should find learning."""
        result = self._query("learn*")
        learning = self._query("learning")
        assert set(learning).issubset(set(result))

    def test_suffix_wildcard(self):
        """*work should find network."""
        result = self._query("*work")
        assert len(result) > 0

    def test_wildcard_no_match(self):
        """A wildcard with no results."""
        result = self._query("zzxyz*")
        assert result == []

    # ── Compound ─────────────────────────────────────────────────────────────

    def test_compound_and_or_not(self):
        """(machine | deep) & !network."""
        result = self._query("(machine | deep) & !network")
        assert all(doc_id not in self._query("network") for doc_id in result)

    def test_precedence_and_over_or(self):
        """a | b & c = a | (b & c)."""
        explicit = self._query("machine | (learning & deep)")
        implicit = self._query("machine | learning & deep")
        assert explicit == implicit

    # ── Ranking ──────────────────────────────────────────────────────────────

    def test_ranking_returns_all_matched(self):
        """Ranking should return all matched doc_ids."""
        result = self._query("learning")
        query_terms = ["learning"]
        ranked = rank_documents(result, query_terms, self.tfidf)
        assert set(ranked) == set(result)

    def test_ranking_descending(self):
        """Ranking should be in descending score order."""
        result = self._query("learning")
        query_terms = ["learning"]
        ranked = rank_documents(result, query_terms, self.tfidf)
        scores = [sum(self.tfidf.get(d, {}).get(t, 0) for t in query_terms) for d in ranked]
        assert scores == sorted(scores, reverse=True)

    # ── Edge Cases ───────────────────────────────────────────────────────────

    def test_empty_query_raises(self):
        """An empty query should raise ValueError."""
        with pytest.raises(ValueError):
            self._query("")

    def test_unclosed_phrase_raises(self):
        """An unclosed phrase should raise ValueError."""
        with pytest.raises(ValueError):
            self._query('"unclosed')

    def test_result_always_sorted(self):
        """Results should always be sorted ascending."""
        queries = ["machine", "learn*", "*work", "machine & learning", "machine | network", "!machine"]
        for q in queries:
            result = self._query(q)
            assert result == sorted(result), f"Result for '{q}' is not sorted"

    def test_and_commutativity(self):
        """A & B = B & A."""
        ab = self._query("machine & learning")
        ba = self._query("learning & machine")
        assert ab == ba

    def test_or_commutativity(self):
        """A | B = B | A."""
        ab = self._query("machine | network")
        ba = self._query("network | machine")
        assert ab == ba


# ══════════════════════════════════════════════════════════════════════════════
# Integration with real corpus (skip if files don't exist)
# ══════════════════════════════════════════════════════════════════════════════


REAL_CORPUS_BASE = Path(__file__).parent.parent
REAL_INV_PATH = REAL_CORPUS_BASE / ".invert_index.json"
REAL_TFIDF_PATH = REAL_CORPUS_BASE / ".tfidf_vectors.json"
REAL_KGRAM_PATH = REAL_CORPUS_BASE / ".kgram_index.json"

has_real_corpus = REAL_INV_PATH.exists() and REAL_TFIDF_PATH.exists() and REAL_KGRAM_PATH.exists()


@pytest.fixture(scope="module")
def real_resources():
    """Load real resources and skip if they do not exist."""
    if not has_real_corpus:
        pytest.skip("Real corpus files not found")
    jw = JsonWrapper("utf-8")
    inv = jw.load(REAL_INV_PATH)
    tfidf = jw.load(REAL_TFIDF_PATH)
    kg = jw.load(REAL_KGRAM_PATH)
    return inv, tfidf, kg


def _real_query(raw_query: str, real_resources) -> list[int]:
    inv, tfidf, kg = real_resources
    return run_query_on_engine(raw_query, inv, tfidf, kg)


@pytest.mark.skipif(not has_real_corpus, reason="Real corpus files not available")
class TestRealCorpus:
    """Main tests with the real 50-document corpus migrated from the legacy file."""

    # ── Exact Word ──────────────────────────────────────────────────────────

    def test_single_term_software(self, real_resources):
        result = _real_query("software", real_resources)
        assert result == [1, 6, 19, 29, 32, 33, 36, 37, 41]

    def test_single_term_retrieval(self, real_resources):
        result = _real_query("retrieval", real_resources)
        assert result == [1, 17]

    def test_single_term_blockchain(self, real_resources):
        result = _real_query("blockchain", real_resources)
        assert result == [5, 15, 50]

    def test_single_term_quantum(self, real_resources):
        result = _real_query("quantum", real_resources)
        assert result == [30, 43, 45]

    def test_single_term_not_found(self, real_resources):
        result = _real_query("zzxnonsenseword", real_resources)
        assert result == []

    def test_case_insensitive(self, real_resources):
        lower = _real_query("software", real_resources)
        upper = _real_query("SOFTWARE", real_resources)
        assert lower == upper

    # ── AND ──────────────────────────────────────────────────────────────────

    def test_and_software_machine(self, real_resources):
        result = _real_query("software & machine", real_resources)
        assert result == [6]

    def test_and_network_security(self, real_resources):
        result = _real_query("network & security", real_resources)
        assert result == [3, 4, 9, 29, 37]

    def test_and_no_intersection(self, real_resources):
        result = _real_query("blockchain & quantum", real_resources)
        assert result == []

    def test_and_three_terms(self, real_resources):
        result = _real_query("data & security & network", real_resources)
        assert result == [3, 4, 9, 29, 37]

    # ── OR ───────────────────────────────────────────────────────────────────

    def test_or_retrieval_blockchain(self, real_resources):
        result = _real_query("retrieval | blockchain", real_resources)
        assert result == [1, 5, 15, 17, 50]

    def test_or_quantum_blockchain(self, real_resources):
        result = _real_query("quantum | blockchain", real_resources)
        assert result == [5, 15, 30, 43, 45, 50]

    def test_or_includes_both(self, real_resources):
        r_net = set(_real_query("network", real_resources))
        r_enc = set(_real_query("encryption", real_resources))
        r_or = set(_real_query("network | encryption", real_resources))
        assert r_or == r_net | r_enc

    def test_or_idempotent(self, real_resources):
        single = _real_query("machine", real_resources)
        doubled = _real_query("machine | machine", real_resources)
        assert single == doubled

    # ── NOT ──────────────────────────────────────────────────────────────────

    def test_not_security(self, real_resources):
        inv, tfidf, kg = real_resources
        all_ids = set(tfidf.keys())
        sec_ids = set(_real_query("security", real_resources))
        result = _real_query("!security", real_resources)
        assert set(result) == all_ids - sec_ids

    def test_not_rare_term(self, real_resources):
        result = _real_query("!retrieval", real_resources)
        assert len(result) == 48

    def test_not_nonexistent(self, real_resources):
        result = _real_query("!zzxnonsenseword", real_resources)
        assert len(result) == 50

    def test_double_not(self, real_resources):
        original = _real_query("software", real_resources)
        double_not = _real_query("!!software", real_resources)
        assert original == double_not

    # ── Compound Boolean ────────────────────────────────────────────────────

    def test_network_and_security_or_encryption(self, real_resources):
        result = _real_query("network & (security | encryption)", real_resources)
        assert result == [3, 4, 9, 29, 37]

    def test_blockchain_or_quantum_not_network(self, real_resources):
        result = _real_query("(blockchain | quantum) & !network", real_resources)
        assert result == [15, 30, 43, 45, 50]

    def test_precedence_and_over_or(self, real_resources):
        explicit = _real_query("retrieval | (network & security)", real_resources)
        implicit = _real_query("retrieval | network & security", real_resources)
        assert explicit == implicit

    def test_deeply_nested_parens(self, real_resources):
        result = _real_query("(software & machine) | (network & security)", real_resources)
        assert result == [3, 4, 6, 9, 29, 37]

    # ── Wildcard ─────────────────────────────────────────────────────────────

    def test_prefix_soft(self, real_resources):
        result = _real_query("soft*", real_resources)
        sw = set(_real_query("software", real_resources))
        assert sw.issubset(set(result))

    def test_suffix_tems(self, real_resources):
        result = _real_query("*tems", real_resources)
        assert len(result) > 0

    def test_suffix_tems_and_software(self, real_resources):
        result = _real_query("*tems & software", real_resources)
        assert result == [1, 6, 32, 37, 41]

    def test_infix_rypt(self, real_resources):
        result = _real_query("*rypt*", real_resources)
        assert result == [3, 4, 5, 9, 29, 30, 43, 50]

    def test_ne_k_wildcard(self, real_resources):
        result = _real_query("ne*k", real_resources)
        net = set(_real_query("network", real_resources))
        assert net.issubset(set(result))

    # ── Phrase ───────────────────────────────────────────────────────────────

    def test_phrase_machine_learning(self, real_resources):
        result = _real_query('"machine learning"', real_resources)
        assert result == [13, 17, 27, 30, 31, 47]

    def test_phrase_deep_learning(self, real_resources):
        result = _real_query('"deep learning"', real_resources)
        assert result == [13, 27]

    def test_phrase_artificial_intelligence(self, real_resources):
        result = _real_query('"artificial intelligence"', real_resources)
        assert result == [27, 38, 47]

    def test_phrase_search_engine(self, real_resources):
        result = _real_query('"search engine"', real_resources)
        assert result == [1]

    def test_phrase_stricter_than_and(self, real_resources):
        phrase = set(_real_query('"machine learning"', real_resources))
        boolean = set(_real_query("machine & learning", real_resources))
        assert phrase.issubset(boolean)

    # ── Phrase + Wildcard ────────────────────────────────────────────────────

    def test_phrase_deep_learn_wildcard(self, real_resources):
        result = _real_query('"deep learn*"', real_resources)
        assert result == [13, 27]

    def test_phrase_neural_net_wildcard(self, real_resources):
        result = _real_query('"neural net*"', real_resources)
        assert result == [13, 27, 47]

    # ── Full Compound ────────────────────────────────────────────────────────

    def test_wildcard_and_phrase_and_not(self, real_resources):
        result = _real_query('((soft* & *tems) | "search engin*") & !work', real_resources)
        assert result == [6, 15, 17, 32, 37]

    def test_triple_operation(self, real_resources):
        result = _real_query("(blockchain | quantum) & !network", real_resources)
        assert result == [15, 30, 43, 45, 50]

    # ── Edge Cases ───────────────────────────────────────────────────────────

    def test_and_commutativity(self, real_resources):
        ab = _real_query("network & security", real_resources)
        ba = _real_query("security & network", real_resources)
        assert ab == ba

    def test_or_commutativity(self, real_resources):
        ab = _real_query("blockchain | quantum", real_resources)
        ba = _real_query("quantum | blockchain", real_resources)
        assert ab == ba

    def test_result_always_sorted(self, real_resources):
        queries = [
            "soft*",
            "*tems",
            "*rypt*",
            '"machine learning"',
            "network & security",
            "blockchain | quantum",
            "!retrieval",
        ]
        for q in queries:
            result = _real_query(q, real_resources)
            assert result == sorted(result), f"Result for '{q}' is not sorted"
