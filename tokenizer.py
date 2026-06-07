from collections.abc import Generator
from dataclasses import dataclass
from enum import Enum
from typing import Any


class TokenTypes(Enum):
    AND = "AND"
    OR = "OR"
    NOT = "NOT"
    LPAREN = "LPAREN"
    RPAREN = "RPAREN"
    WORD = "WORD"
    PHRASE = "PHRASE"


@dataclass
class Token:
    type: TokenTypes
    value: str
    position: int


def _tokenizer(raw_query: str) -> Generator[Token, Any, None]:
    index = 0
    query_len = len(raw_query)

    token_types_map = {
        "&": TokenTypes.AND,
        "|": TokenTypes.OR,
        "!": TokenTypes.NOT,
        "(": TokenTypes.LPAREN,
        ")": TokenTypes.RPAREN,
    }

    while index < query_len:
        char = raw_query[index]

        if char == " ":
            index += 1
            continue

        if char in token_types_map:
            yield Token(token_types_map[char], char, index)
            index += 1
            continue

        if char == '"':
            start_index = index
            index += 1
            token_chars: list[str] = []

            while index < query_len and raw_query[index] != '"':
                token_chars.append(raw_query[index])
                index += 1

            if index >= query_len:
                raise ValueError(f"Syntax Error: Unclosed phrase starting at position {start_index}")

            index += 1
            yield Token(TokenTypes.PHRASE, "".join(token_chars), start_index)
            continue

        start_index = index
        token_chars = []

        while (
            index < query_len
            and raw_query[index] != " "
            and raw_query[index] not in token_types_map
            and raw_query[index] != '"'
        ):
            token_chars.append(raw_query[index])
            index += 1

        word_str = "".join(token_chars).lower()
        yield Token(TokenTypes.WORD, word_str, start_index)


class TokenStream:
    def __init__(self, raw_query: str):
        self.generator = _tokenizer(raw_query)
        self._current_token = None
        self._advance()

    def _advance(self):
        try:
            self._current_token = next(self.generator)
        except StopIteration:
            self._current_token = None

    def peek(self) -> Token | None:
        return self._current_token

    def consume(self) -> Token | None:
        token = self._current_token
        self._advance()  # جلو بردن ژنراتور واقعی برای پر کردن مجدد بافر
        return token
