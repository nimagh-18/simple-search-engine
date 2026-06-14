from __future__ import annotations

import fnmatch
from abc import ABC, abstractmethod
from collections import defaultdict

from simple_search_engine.query.node_types import AndNode, NotNode, OrNode, PhraseNode, WordNode
from simple_search_engine.query.search_engine import QueryOps, intersect, positional_intersect
from simple_search_engine.utils import get_batched_terms


def _get_kgram_candidates(word: str, kgram_index: dict[str, list[str]]) -> set[str]:
    wrapped_word = f"${word}$"
    bigrams: list[str] = []

    for i in range(len(wrapped_word) - 1):
        char1 = wrapped_word[i]
        char2 = wrapped_word[i + 1]

        if char1 != "*" and char2 != "*":
            bigrams.append(char1 + char2)

    if not bigrams:
        return set()

    candidates = set(kgram_index.get(bigrams[0], set()))
    for bg in bigrams[1:]:
        candidates = candidates.intersection(kgram_index.get(bg, set()))
        if not candidates:
            break

    return candidates


class BaseEvaluator(ABC):
    @abstractmethod
    def visit_word(self, node: WordNode) -> dict[int, list[int]]:
        pass

    @abstractmethod
    def visit_phrase(self, node: PhraseNode) -> dict[int, list[int]]:
        pass

    @abstractmethod
    def visit_and(self, node: AndNode) -> dict[int, list[int]]:
        pass

    @abstractmethod
    def visit_or(self, node: OrNode) -> dict[int, list[int]]:
        pass

    @abstractmethod
    def visit_not(self, node: NotNode) -> dict[int, list[int]]:
        pass


class QueryEvaluator(BaseEvaluator):
    def __init__(
        self,
        inverted_index: dict[str, dict[int, list[int]]],
        tfidf_vectors: dict[int, dict[str, float]],
        kgram_index: dict[str, list[str]],
    ):
        self.inverted_index = inverted_index
        self.tfidf_vectors = tfidf_vectors
        self.kgram_index = kgram_index

    def visit_word(self, node: WordNode) -> dict[int, list[int]]:
        word = node.word

        if "*" not in word:
            return self.inverted_index.get(word, {})

        candidates = _get_kgram_candidates(word, self.kgram_index)

        if not candidates:
            return {}

        valid_words = fnmatch.filter(candidates, word)

        if not valid_words:
            return {}

        merged_result: defaultdict[int, list[int]] = defaultdict(list)

        for valid_word in valid_words:
            doc_data = self.inverted_index.get(valid_word, {})

            for doc_id, positions in doc_data.items():
                merged_result[doc_id].extend(positions)

        for doc_id in merged_result:
            merged_result[doc_id].sort()

        return dict(sorted(merged_result.items()))

    def visit_phrase(self, node: PhraseNode) -> dict[int, list[int]]:
        batched_terms = get_batched_terms(node.phrase.split())
        if not batched_terms:
            return {}

        expected_doc_data = None

        for batched_term in batched_terms:
            term1, term2 = batched_term
            term1_data = self.visit_word(WordNode(term1))
            term2_data = self.visit_word(WordNode(term2))

            doc_data = intersect(term1_data, term2_data, QueryOps.AND)

            expected_doc_data = positional_intersect(doc_data, expected_doc_data)

        return {doc_id: sorted(pos_set) for doc_id, pos_set in expected_doc_data.items()}

    def visit_and(self, node: AndNode) -> dict[int, list[int]]:
        left_dict = node.left.accept(self)
        right_dict = node.right.accept(self)

        result_list = intersect(left_dict, right_dict, QueryOps.AND)

        return {obj.doc_id: list(obj.term1_positions) + list(obj.term2_positions) for obj in result_list}

    def visit_or(self, node: OrNode) -> dict[int, list[int]]:
        left_dict = node.left.accept(self)
        right_dict = node.right.accept(self)

        result_list = intersect(left_dict, right_dict, QueryOps.OR)

        return {obj.doc_id: list(obj.term1_positions) + list(obj.term2_positions) for obj in result_list}

    def visit_not(self, node: NotNode) -> dict[int, list[int]]:
        excluded_docs = node.operand.accept(self)

        all_doc_ids = set(self.tfidf_vectors.keys())

        matched_doc_ids = all_doc_ids - set(excluded_docs.keys())

        return {doc_id: [] for doc_id in sorted(matched_doc_ids)}
