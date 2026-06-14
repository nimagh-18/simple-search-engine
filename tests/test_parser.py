"""
Tests for query/parser.py
========================
Tests for QueryParser and AST structure.
"""

import pytest

from simple_search_engine.query.node_types import AndNode, NotNode, OrNode, PhraseNode, WordNode
from simple_search_engine.query.parser import QueryParser


# ══════════════════════════════════════════════════════════════════════════════
# Simple Queries — AST Structure
# ══════════════════════════════════════════════════════════════════════════════


class TestParserSimple:
    """Test parsing simple queries and AST structure."""

    def test_single_word(self):
        """A single word should produce a WordNode."""
        ast = QueryParser("hello").parse()
        assert isinstance(ast, WordNode)
        assert ast.word == "hello"

    def test_single_phrase(self):
        """A phrase should produce a PhraseNode."""
        ast = QueryParser('"machine learning"').parse()
        assert isinstance(ast, PhraseNode)
        assert ast.phrase == "machine learning"

    def test_not_word(self):
        """!word should produce NotNode with WordNode."""
        ast = QueryParser("!hello").parse()
        assert isinstance(ast, NotNode)
        assert isinstance(ast.operand, WordNode)
        assert ast.operand.word == "hello"

    def test_case_insensitive(self):
        """Words should be lowercased."""
        ast = QueryParser("HELLO").parse()
        assert isinstance(ast, WordNode)
        assert ast.word == "hello"


# ══════════════════════════════════════════════════════════════════════════════
# Binary Operations
# ══════════════════════════════════════════════════════════════════════════════


class TestParserBinary:
    """Test binary operators AND and OR."""

    def test_and_two_words(self):
        """a & b should produce an AndNode."""
        ast = QueryParser("a & b").parse()
        assert isinstance(ast, AndNode)
        assert isinstance(ast.left, WordNode)
        assert isinstance(ast.right, WordNode)
        assert ast.left.word == "a"
        assert ast.right.word == "b"

    def test_or_two_words(self):
        """a | b should produce an OrNode."""
        ast = QueryParser("a | b").parse()
        assert isinstance(ast, OrNode)
        assert isinstance(ast.left, WordNode)
        assert isinstance(ast.right, WordNode)

    def test_and_chain(self):
        """a & b & c should produce (a & b) & c (left-associative)."""
        ast = QueryParser("a & b & c").parse()
        assert isinstance(ast, AndNode)
        assert isinstance(ast.left, AndNode)  # (a & b)
        assert isinstance(ast.right, WordNode)  # c
        assert ast.right.word == "c"

    def test_or_chain(self):
        """a | b | c should produce (a | b) | c (left-associative)."""
        ast = QueryParser("a | b | c").parse()
        assert isinstance(ast, OrNode)
        assert isinstance(ast.left, OrNode)
        assert isinstance(ast.right, WordNode)
        assert ast.right.word == "c"


# ══════════════════════════════════════════════════════════════════════════════
# Operator Precedence
# ══════════════════════════════════════════════════════════════════════════════


class TestParserPrecedence:
    """Test operator precedence: NOT > AND > OR."""

    def test_and_over_or(self):
        """a | b & c should be parsed as a | (b & c)."""
        ast = QueryParser("a | b & c").parse()
        assert isinstance(ast, OrNode)
        assert isinstance(ast.left, WordNode)
        assert ast.left.word == "a"
        assert isinstance(ast.right, AndNode)

    def test_not_highest_precedence(self):
        """!a & b should be parsed as (!a) & b."""
        ast = QueryParser("!a & b").parse()
        assert isinstance(ast, AndNode)
        assert isinstance(ast.left, NotNode)
        assert isinstance(ast.right, WordNode)

    def test_double_not(self):
        """!!a should produce NOT(NOT(a))."""
        ast = QueryParser("!!a").parse()
        assert isinstance(ast, NotNode)
        assert isinstance(ast.operand, NotNode)
        assert isinstance(ast.operand.operand, WordNode)
        assert ast.operand.operand.word == "a"

    def test_triple_not(self):
        """!!!a should produce NOT(NOT(NOT(a)))."""
        ast = QueryParser("!!!a").parse()
        assert isinstance(ast, NotNode)
        assert isinstance(ast.operand, NotNode)
        assert isinstance(ast.operand.operand, NotNode)


# ══════════════════════════════════════════════════════════════════════════════
# Parentheses
# ══════════════════════════════════════════════════════════════════════════════


class TestParserParentheses:
    """Test parentheses and precedence override."""

    def test_simple_parens(self):
        """(a) should be the same as a."""
        ast = QueryParser("(a)").parse()
        assert isinstance(ast, WordNode)
        assert ast.word == "a"

    def test_parens_change_precedence(self):
        """(a | b) & c should produce (a|b) & c, not a | (b&c)."""
        ast = QueryParser("(a | b) & c").parse()
        assert isinstance(ast, AndNode)
        assert isinstance(ast.left, OrNode)
        assert isinstance(ast.right, WordNode)

    def test_nested_parens(self):
        """((a)) should be the same as a."""
        ast = QueryParser("((a))").parse()
        assert isinstance(ast, WordNode)
        assert ast.word == "a"

    def test_deeply_nested(self):
        """((a & b) | (c & d))."""
        ast = QueryParser("((a & b) | (c & d))").parse()
        assert isinstance(ast, OrNode)
        assert isinstance(ast.left, AndNode)
        assert isinstance(ast.right, AndNode)

    def test_not_with_parens(self):
        """!(a | b) — NOT over an OR."""
        ast = QueryParser("!(a | b)").parse()
        assert isinstance(ast, NotNode)
        assert isinstance(ast.operand, OrNode)


# ══════════════════════════════════════════════════════════════════════════════
# Phrase & Wildcard in AST
# ══════════════════════════════════════════════════════════════════════════════


class TestParserPhraseWildcard:
    """Test phrase and wildcard in AST."""

    def test_phrase_in_and(self):
        """\"hello world\" & test."""
        ast = QueryParser('"hello world" & test').parse()
        assert isinstance(ast, AndNode)
        assert isinstance(ast.left, PhraseNode)
        assert isinstance(ast.right, WordNode)

    def test_phrase_in_or(self):
        """\"a b\" | \"c d\"."""
        ast = QueryParser('"a b" | "c d"').parse()
        assert isinstance(ast, OrNode)
        assert isinstance(ast.left, PhraseNode)
        assert isinstance(ast.right, PhraseNode)

    def test_wildcard_word(self):
        """soft* should be a WordNode."""
        ast = QueryParser("soft*").parse()
        assert isinstance(ast, WordNode)
        assert ast.word == "soft*"

    def test_wildcard_in_and(self):
        """soft* & hard*."""
        ast = QueryParser("soft* & hard*").parse()
        assert isinstance(ast, AndNode)
        assert ast.left.word == "soft*"
        assert ast.right.word == "hard*"


# ══════════════════════════════════════════════════════════════════════════════
# Complex Queries
# ══════════════════════════════════════════════════════════════════════════════


class TestParserComplex:
    """Test complex compound queries."""

    def test_compound_query(self):
        """(a & b) | (c & !d) — combination of all operators."""
        ast = QueryParser("(a & b) | (c & !d)").parse()
        assert isinstance(ast, OrNode)
        assert isinstance(ast.left, AndNode)
        assert isinstance(ast.right, AndNode)
        assert isinstance(ast.right.right, NotNode)

    def test_phrase_with_boolean_and_not(self):
        """\"machine learning\" & !security."""
        ast = QueryParser('"machine learning" & !security').parse()
        assert isinstance(ast, AndNode)
        assert isinstance(ast.left, PhraseNode)
        assert isinstance(ast.right, NotNode)

    def test_complex_wildcard_boolean(self):
        """((soft* & *tems) | \"search engin*\") & !work."""
        ast = QueryParser('((soft* & *tems) | "search engin*") & !work').parse()
        assert isinstance(ast, AndNode)
        assert isinstance(ast.left, OrNode)
        assert isinstance(ast.right, NotNode)


# ══════════════════════════════════════════════════════════════════════════════
# Error Handling
# ══════════════════════════════════════════════════════════════════════════════


class TestParserErrors:
    """Test error handling."""

    def test_empty_query_raises(self):
        """Empty query should raise ValueError."""
        with pytest.raises(ValueError, match="empty"):
            QueryParser("").parse()

    def test_only_spaces_raises(self):
        """Spaces-only should raise ValueError."""
        with pytest.raises(ValueError, match="empty"):
            QueryParser("   ").parse()

    def test_incomplete_and_raises(self):
        """a & without a second operand."""
        with pytest.raises(ValueError):
            QueryParser("a &").parse()

    def test_incomplete_or_raises(self):
        """a | without a second operand."""
        with pytest.raises(ValueError):
            QueryParser("a |").parse()

    def test_unclosed_paren_raises(self):
        """(a without closing parenthesis."""
        with pytest.raises(ValueError):
            QueryParser("(a").parse()

    def test_extra_rparen_raises(self):
        """a) with extra parenthesis."""
        with pytest.raises(ValueError):
            QueryParser("a)").parse()

    def test_trailing_tokens_raises(self):
        """a b — two words without an operator."""
        with pytest.raises(ValueError):
            QueryParser("a b").parse()

    def test_unclosed_phrase_raises(self):
        """\"unclosed phrase without closing quote."""
        with pytest.raises(ValueError, match="Unclosed"):
            QueryParser('"unclosed phrase').parse()

    def test_not_at_end_raises(self):
        """! alone at the end should raise an error."""
        with pytest.raises(ValueError):
            QueryParser("a & !").parse()

    def test_operator_at_start_raises(self):
        """& a — operator at the beginning."""
        with pytest.raises(ValueError):
            QueryParser("& a").parse()

    def test_double_operator_raises(self):
        """a & & b — double operator."""
        with pytest.raises(ValueError):
            QueryParser("a & & b").parse()

    def test_empty_parens_raises(self):
        """() — empty parentheses."""
        with pytest.raises(ValueError):
            QueryParser("()").parse()
