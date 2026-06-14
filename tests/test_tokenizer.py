"""
Tests for query/tokenizer.py
============================
Tests for _tokenizer, Token, TokenTypes and TokenStream.
"""

import pytest

from simple_search_engine.query.tokenizer import Token, TokenStream, TokenTypes


# ══════════════════════════════════════════════════════════════════════════════
# Token Types & Basic Tokens
# ══════════════════════════════════════════════════════════════════════════════


class TestTokenTypes:
    """Test TokenTypes enum."""

    def test_all_types_exist(self):
        """All token types should exist."""
        assert TokenTypes.AND.value == "AND"
        assert TokenTypes.OR.value == "OR"
        assert TokenTypes.NOT.value == "NOT"
        assert TokenTypes.LPAREN.value == "LPAREN"
        assert TokenTypes.RPAREN.value == "RPAREN"
        assert TokenTypes.WORD.value == "WORD"
        assert TokenTypes.PHRASE.value == "PHRASE"

    def test_token_count(self):
        """There should be 7 token types."""
        assert len(TokenTypes) == 7


class TestToken:
    """Test Token structure."""

    def test_token_attributes(self):
        """Token should have type, value, and position."""
        t = Token(TokenTypes.WORD, "hello", 0)
        assert t.type == TokenTypes.WORD
        assert t.value == "hello"
        assert t.position == 0


# ══════════════════════════════════════════════════════════════════════════════
# TokenStream — Basic Token Recognition
# ══════════════════════════════════════════════════════════════════════════════


class TestTokenStreamBasic:
    """Test correct recognition of token types."""

    def test_simple_word(self):
        """A simple word should be WORD."""
        stream = TokenStream("hello")
        tok = stream.consume()
        assert tok.type == TokenTypes.WORD
        assert tok.value == "hello"

    def test_word_lowercase(self):
        """Words should be lowercased."""
        stream = TokenStream("HELLO")
        tok = stream.consume()
        assert tok.value == "hello"

    def test_mixed_case(self):
        """Mixed case should also be lowercased."""
        stream = TokenStream("HeLLo")
        tok = stream.consume()
        assert tok.value == "hello"

    def test_and_operator(self):
        """& should be AND."""
        stream = TokenStream("a & b")
        stream.consume()  # a
        tok = stream.consume()
        assert tok.type == TokenTypes.AND
        assert tok.value == "&"

    def test_or_operator(self):
        """| should be OR."""
        stream = TokenStream("a | b")
        stream.consume()  # a
        tok = stream.consume()
        assert tok.type == TokenTypes.OR

    def test_not_operator(self):
        """! should be NOT."""
        stream = TokenStream("!word")
        tok = stream.consume()
        assert tok.type == TokenTypes.NOT

    def test_lparen(self):
        """( should be LPAREN."""
        stream = TokenStream("(a)")
        tok = stream.consume()
        assert tok.type == TokenTypes.LPAREN

    def test_rparen(self):
        """) should be RPAREN."""
        stream = TokenStream("(a)")
        stream.consume()  # (
        stream.consume()  # a
        tok = stream.consume()
        assert tok.type == TokenTypes.RPAREN

    def test_phrase(self):
        """Text inside "" should be PHRASE."""
        stream = TokenStream('"hello world"')
        tok = stream.consume()
        assert tok.type == TokenTypes.PHRASE
        assert tok.value == "hello world"

    def test_wildcard_preserved(self):
        """* in a word should be preserved."""
        stream = TokenStream("soft*")
        tok = stream.consume()
        assert tok.type == TokenTypes.WORD
        assert tok.value == "soft*"

    def test_suffix_wildcard(self):
        """*word should be a single WORD token."""
        stream = TokenStream("*tems")
        tok = stream.consume()
        assert tok.type == TokenTypes.WORD
        assert tok.value == "*tems"

    def test_infix_wildcard(self):
        """*word* should be a single token."""
        stream = TokenStream("*rypt*")
        tok = stream.consume()
        assert tok.value == "*rypt*"


# ══════════════════════════════════════════════════════════════════════════════
# TokenStream — Complex Sequences
# ══════════════════════════════════════════════════════════════════════════════


class TestTokenStreamSequences:
    """Test complex token sequences."""

    def test_full_boolean_query(self):
        """Full boolean query: a & b | c."""
        stream = TokenStream("a & b | c")
        tokens = []
        while stream.peek():
            tokens.append(stream.consume())
        types = [t.type for t in tokens]
        assert types == [TokenTypes.WORD, TokenTypes.AND, TokenTypes.WORD, TokenTypes.OR, TokenTypes.WORD]

    def test_parenthesized_query(self):
        """Parenthesized query: (a | b) & c."""
        stream = TokenStream("(a | b) & c")
        tokens = []
        while stream.peek():
            tokens.append(stream.consume())
        types = [t.type for t in tokens]
        assert types == [
            TokenTypes.LPAREN, TokenTypes.WORD, TokenTypes.OR, TokenTypes.WORD,
            TokenTypes.RPAREN, TokenTypes.AND, TokenTypes.WORD,
        ]

    def test_not_with_parens(self):
        """!(a & b)."""
        stream = TokenStream("!(a & b)")
        tokens = []
        while stream.peek():
            tokens.append(stream.consume())
        types = [t.type for t in tokens]
        assert types == [
            TokenTypes.NOT, TokenTypes.LPAREN, TokenTypes.WORD,
            TokenTypes.AND, TokenTypes.WORD, TokenTypes.RPAREN,
        ]

    def test_phrase_and_boolean(self):
        """Phrase combined with boolean: "hello world" & test."""
        stream = TokenStream('"hello world" & test')
        tokens = []
        while stream.peek():
            tokens.append(stream.consume())
        types = [t.type for t in tokens]
        assert types == [TokenTypes.PHRASE, TokenTypes.AND, TokenTypes.WORD]

    def test_adjacent_operators(self):
        """Operators without spaces: a&b."""
        stream = TokenStream("a&b")
        tokens = []
        while stream.peek():
            tokens.append(stream.consume())
        values = [t.value for t in tokens]
        assert values == ["a", "&", "b"]

    def test_multiple_spaces(self):
        """Multiple spaces should be ignored."""
        stream = TokenStream("a    &    b")
        tokens = []
        while stream.peek():
            tokens.append(stream.consume())
        values = [t.value for t in tokens]
        assert values == ["a", "&", "b"]


# ══════════════════════════════════════════════════════════════════════════════
# TokenStream — Position Tracking
# ══════════════════════════════════════════════════════════════════════════════


class TestTokenStreamPositions:
    """Test correct position tracking of tokens."""

    def test_word_position(self):
        """First word position should be 0."""
        stream = TokenStream("hello")
        tok = stream.consume()
        assert tok.position == 0

    def test_second_word_position(self):
        """Second word position should be after the space."""
        stream = TokenStream("hello world")
        stream.consume()  # hello
        tok = stream.consume()  # world
        assert tok.position == 6

    def test_operator_position(self):
        """Operator position should be correct."""
        stream = TokenStream("a & b")
        stream.consume()  # a at 0
        tok = stream.consume()  # & at 2
        assert tok.position == 2

    def test_phrase_position(self):
        """Phrase position should be the position of the opening quote."""
        stream = TokenStream('"hello world"')
        tok = stream.consume()
        assert tok.position == 0


# ══════════════════════════════════════════════════════════════════════════════
# TokenStream — Peek & Consume & EOF
# ══════════════════════════════════════════════════════════════════════════════


class TestTokenStreamControl:
    """Test peek, consume and EOF behavior."""

    def test_peek_does_not_consume(self):
        """peek should not consume the token."""
        stream = TokenStream("hello")
        first_peek = stream.peek()
        second_peek = stream.peek()
        assert first_peek == second_peek

    def test_consume_advances(self):
        """consume should advance to the next token."""
        stream = TokenStream("a b")
        tok1 = stream.consume()
        tok2 = stream.consume()
        assert tok1.value == "a"
        assert tok2.value == "b"

    def test_eof_returns_none(self):
        """After consuming all tokens, peek should return None."""
        stream = TokenStream("hello")
        stream.consume()
        assert stream.peek() is None

    def test_consume_at_eof_returns_none(self):
        """consume at EOF should return None."""
        stream = TokenStream("hello")
        stream.consume()
        assert stream.consume() is None

    def test_empty_input_eof(self):
        """Empty input should immediately be EOF."""
        stream = TokenStream("")
        assert stream.peek() is None

    def test_only_spaces_eof(self):
        """Spaces-only input should be EOF."""
        stream = TokenStream("   ")
        assert stream.peek() is None


# ══════════════════════════════════════════════════════════════════════════════
# Error Cases
# ══════════════════════════════════════════════════════════════════════════════


class TestTokenStreamErrors:
    """Test error cases."""

    def test_unclosed_phrase_raises(self):
        """Unclosed quote should raise ValueError."""
        with pytest.raises(ValueError, match="Unclosed"):
            stream = TokenStream('"unclosed')
            while stream.peek():
                stream.consume()

    def test_unclosed_phrase_at_end(self):
        """Unclosed quote at the end of input."""
        with pytest.raises(ValueError, match="Unclosed"):
            stream = TokenStream('word "unclosed')
            while stream.peek():
                stream.consume()

    def test_empty_phrase(self):
        """"" (empty phrase) should yield a PHRASE token with empty value."""
        stream = TokenStream('""')
        tok = stream.consume()
        assert tok.type == TokenTypes.PHRASE
        assert tok.value == ""

    def test_phrase_with_operators_inside(self):
        """Operators inside "" should be part of the phrase."""
        stream = TokenStream('"a & b | c"')
        tok = stream.consume()
        assert tok.type == TokenTypes.PHRASE
        assert tok.value == "a & b | c"
