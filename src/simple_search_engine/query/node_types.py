from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from simple_search_engine.query.evaluater import QueryEvaluator


class Node(ABC):
    @abstractmethod
    def accept(self, visitor: QueryEvaluator) -> dict[int, list[int]]:
        pass


@dataclass
class WordNode(Node):
    word: str

    def accept(self, visitor: QueryEvaluator) -> dict[int, list[int]]:
        return visitor.visit_word(self)


@dataclass
class PhraseNode(Node):
    phrase: str

    def accept(self, visitor: QueryEvaluator) -> dict[int, list[int]]:
        return visitor.visit_phrase(self)


@dataclass
class NotNode(Node):
    operand: Node

    def accept(self, visitor: QueryEvaluator) -> dict[int, list[int]]:
        return visitor.visit_not(self)


@dataclass
class AndNode(Node):
    left: Node
    right: Node

    def accept(self, visitor: QueryEvaluator) -> dict[int, list[int]]:
        return visitor.visit_and(self)


@dataclass
class OrNode(Node):
    left: Node
    right: Node

    def accept(self, visitor: QueryEvaluator) -> dict[int, list[int]]:
        return visitor.visit_or(self)
