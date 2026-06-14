"""
Tests for query/search_engine.py
================================
Tests for intersect and positional_intersect.
"""

import pytest

from simple_search_engine.query.search_engine import DocMatch, QueryOps, intersect, positional_intersect

# ══════════════════════════════════════════════════════════════════════════════
# intersect — AND
# ══════════════════════════════════════════════════════════════════════════════


class TestIntersectAnd:
    """Tests intersect with the AND operator."""

    def test_common_docs(self):
        """AND should return only the shared doc_ids."""
        t1 = {1: [0], 2: [5], 3: [10]}
        t2 = {2: [3], 3: [8], 4: [1]}
        result = intersect(t1, t2, QueryOps.AND)
        doc_ids = [r.doc_id for r in result]
        assert doc_ids == [2, 3]

    def test_no_common(self):
        """AND with no common members should be empty."""
        t1 = {1: [0], 2: [5]}
        t2 = {3: [3], 4: [8]}
        result = intersect(t1, t2, QueryOps.AND)
        assert result == []

    def test_positions_preserved(self):
        """AND should preserve the positions of both terms."""
        t1 = {1: [2, 5]}
        t2 = {1: [7, 9]}
        result = intersect(t1, t2, QueryOps.AND)
        assert len(result) == 1
        assert result[0].doc_id == 1
        assert result[0].term1_positions == [2, 5]
        assert result[0].term2_positions == [7, 9]

    def test_empty_first_input(self):
        """AND with an empty first input."""
        result = intersect({}, {1: [0]}, QueryOps.AND)
        assert result == []

    def test_empty_second_input(self):
        """AND with an empty second input."""
        result = intersect({1: [0]}, {}, QueryOps.AND)
        assert result == []

    def test_both_empty(self):
        """AND with both inputs empty."""
        result = intersect({}, {}, QueryOps.AND)
        assert result == []

    def test_identical_inputs(self):
        """AND with identical inputs should return all shared doc_ids."""
        t = {1: [0], 2: [5], 3: [10]}
        result = intersect(t, t, QueryOps.AND)
        doc_ids = [r.doc_id for r in result]
        assert doc_ids == [1, 2, 3]

    def test_single_common_doc(self):
        """AND with a single common member."""
        t1 = {1: [0], 2: [5]}
        t2 = {2: [3], 3: [8]}
        result = intersect(t1, t2, QueryOps.AND)
        assert len(result) == 1
        assert result[0].doc_id == 2

    def test_result_sorted_by_doc_id(self):
        """AND results should be sorted by doc_id."""
        t1 = {1: [0], 3: [5], 5: [10]}
        t2 = {1: [1], 3: [6], 5: [11]}
        result = intersect(t1, t2, QueryOps.AND)
        doc_ids = [r.doc_id for r in result]
        assert doc_ids == sorted(doc_ids)


# ══════════════════════════════════════════════════════════════════════════════
# intersect — OR
# ══════════════════════════════════════════════════════════════════════════════


class TestIntersectOr:
    """Tests intersect with the OR operator."""

    def test_all_docs(self):
        """OR should return all doc_ids."""
        t1 = {1: [0], 2: [5]}
        t2 = {3: [3], 4: [8]}
        result = intersect(t1, t2, QueryOps.OR)
        doc_ids = sorted([r.doc_id for r in result])
        assert doc_ids == [1, 2, 3, 4]

    def test_with_overlap(self):
        """OR with overlap should include the shared doc only once."""
        t1 = {1: [0], 2: [5]}
        t2 = {2: [3], 3: [8]}
        result = intersect(t1, t2, QueryOps.OR)
        doc_ids = sorted([r.doc_id for r in result])
        assert doc_ids == [1, 2, 3]

    def test_empty_first_input(self):
        """OR with an empty first input."""
        result = intersect({}, {1: [0], 2: [5]}, QueryOps.OR)
        doc_ids = [r.doc_id for r in result]
        assert doc_ids == [1, 2]

    def test_empty_second_input(self):
        """OR with an empty second input."""
        result = intersect({1: [0], 2: [5]}, {}, QueryOps.OR)
        doc_ids = [r.doc_id for r in result]
        assert doc_ids == [1, 2]

    def test_both_empty(self):
        """OR with both inputs empty."""
        result = intersect({}, {}, QueryOps.OR)
        assert result == []

    def test_overlap_positions_merged(self):
        """A shared doc_id in OR should have positions from both terms."""
        t1 = {1: [0, 5]}
        t2 = {1: [3, 8]}
        result = intersect(t1, t2, QueryOps.OR)
        assert len(result) == 1
        assert result[0].term1_positions == [0, 5]
        assert result[0].term2_positions == [3, 8]

    def test_only_left_positions(self):
        """If a doc_id exists only in t1, term2_positions should be empty."""
        t1 = {1: [0, 5]}
        t2 = {2: [3]}
        result = intersect(t1, t2, QueryOps.OR)
        doc1_match = [r for r in result if r.doc_id == 1][0]
        assert doc1_match.term1_positions == [0, 5]
        assert doc1_match.term2_positions == []

    def test_only_right_positions(self):
        """If a doc_id exists only in t2, term1_positions should be empty."""
        t1 = {1: [0]}
        t2 = {2: [3, 8]}
        result = intersect(t1, t2, QueryOps.OR)
        doc2_match = [r for r in result if r.doc_id == 2][0]
        assert doc2_match.term1_positions == []
        assert doc2_match.term2_positions == [3, 8]

    def test_result_contains_all_doc_ids(self):
        """OR should include all doc_ids, ordered by input order."""
        t1 = {1: [5], 5: [0]}
        t2 = {3: [3]}
        result = intersect(t1, t2, QueryOps.OR)
        doc_ids = {r.doc_id for r in result}
        assert doc_ids == {1, 3, 5}


# ══════════════════════════════════════════════════════════════════════════════
# positional_intersect
# ══════════════════════════════════════════════════════════════════════════════


class TestPositionalIntersect:
    """Tests positional_intersect for adjacency."""

    def test_adjacent_positions_match(self):
        """Adjacent positions (0, 1) should match."""
        matches = [DocMatch(doc_id=1, term1_positions=[0], term2_positions=[1])]
        result = positional_intersect(matches)
        assert 1 in result
        assert 1 in result[1]  # position 1 (term2)

    def test_non_adjacent_no_match(self):
        """Non-adjacent positions should not match."""
        matches = [DocMatch(doc_id=1, term1_positions=[0], term2_positions=[5])]
        result = positional_intersect(matches)
        assert 1 not in result

    def test_multiple_adjacent_pairs(self):
        """Multiple adjacent pairs in one document."""
        matches = [DocMatch(doc_id=1, term1_positions=[0, 5], term2_positions=[1, 6])]
        result = positional_intersect(matches)
        assert 1 in result
        assert {1, 6}.issubset(result[1])

    def test_empty_input(self):
        """An empty input should return an empty output."""
        result = positional_intersect([])
        assert result == {}

    def test_with_previous_positions_filter(self):
        """previous_term2_positions should apply an additional filter."""
        matches = [DocMatch(doc_id=1, term1_positions=[0, 3], term2_positions=[1, 4])]
        previous = {1: {0}}  # Only pos 0 is allowed, so only (0, 1) matches
        result = positional_intersect(matches, previous)
        assert 1 in result
        assert 1 in result[1]
        assert 4 not in result[1]  # (3, 4) did not match because 3 is not in previous

    def test_with_previous_positions_no_match(self):
        """None of the positions are in previous."""
        matches = [DocMatch(doc_id=1, term1_positions=[5], term2_positions=[6])]
        previous = {1: {0}}  # pos 5 is not in previous
        result = positional_intersect(matches, previous)
        assert 1 not in result

    def test_previous_positions_missing_doc(self):
        """If the doc_id is missing from previous, it should be skipped."""
        matches = [DocMatch(doc_id=1, term1_positions=[0], term2_positions=[1])]
        previous = {2: {0}}  # doc 1 is missing
        result = positional_intersect(matches, previous)
        assert 1 not in result

    def test_multiple_docs(self):
        """With multiple documents, only matches should be returned."""
        matches = [
            DocMatch(doc_id=1, term1_positions=[0], term2_positions=[1]),
            DocMatch(doc_id=2, term1_positions=[0], term2_positions=[5]),  # not adjacent
            DocMatch(doc_id=3, term1_positions=[3], term2_positions=[4]),
        ]
        result = positional_intersect(matches)
        assert 1 in result
        assert 2 not in result
        assert 3 in result

    def test_empty_positions(self):
        """Empty positions should not produce a match."""
        matches = [DocMatch(doc_id=1, term1_positions=[], term2_positions=[])]
        result = positional_intersect(matches)
        assert 1 not in result


# ══════════════════════════════════════════════════════════════════════════════
# DocMatch & QueryOps
# ══════════════════════════════════════════════════════════════════════════════


class TestDocMatchAndQueryOps:
    """Tests helper structures."""

    def test_doc_match_attributes(self):
        """DocMatch should have three fields."""
        dm = DocMatch(doc_id=1, term1_positions=[0, 5], term2_positions=[3])
        assert dm.doc_id == 1
        assert dm.term1_positions == [0, 5]
        assert dm.term2_positions == [3]

    def test_query_ops_values(self):
        """QueryOps should have AND, OR, and NONE."""
        assert QueryOps.AND.value == "AND"
        assert QueryOps.OR.value == "OR"
        assert QueryOps.NONE.value == ""
