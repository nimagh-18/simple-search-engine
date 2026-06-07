from abc import ABC, abstractmethod
from dataclasses import dataclass

from search_engine import QueryOps, intersect, positional_intersect
from tokenizer import Token, TokenStream, TokenTypes


class Node(ABC):
    @abstractmethod
    def accept(self, visitor: "QueryEvaluator") -> dict[int, list[int]]:
        pass


@dataclass
class WordNode(Node):
    word: str

    def accept(self, visitor: "QueryEvaluator") -> dict[int, list[int]]:
        return visitor.visit_word(self)


@dataclass
class PhraseNode(Node):
    phrase: str

    def accept(self, visitor: "QueryEvaluator") -> dict[int, list[int]]:
        return visitor.visit_phrase(self)


@dataclass
class NotNode(Node):
    operand: Node

    def accept(self, visitor: "QueryEvaluator") -> dict[int, list[int]]:
        return visitor.visit_not(self)


@dataclass
class AndNode(Node):
    left: Node
    right: Node

    def accept(self, visitor: "QueryEvaluator") -> dict[int, list[int]]:
        return visitor.visit_and(self)


@dataclass
class OrNode(Node):
    left: Node
    right: Node

    def accept(self, visitor: "QueryEvaluator") -> dict[int, list[int]]:
        return visitor.visit_or(self)


class QueryEvaluator:
    def __init__(self, inverted_index: dict[str, dict[int, list[int]]], tfidf_vectors: dict[int, dict[str, float]]):
        self.inverted_index = inverted_index
        self.tfidf_vectors = tfidf_vectors

    def visit_word(self, node: WordNode) -> dict[int, list[int]]:
        return self.inverted_index.get(node.word, {})

    def visit_phrase(self, node: PhraseNode) -> dict[int, list[int]]:
        from main import get_batched_terms

        batched_terms = get_batched_terms(node.phrase.split())
        if not batched_terms:
            return {}

        expected_doc_data = None

        for batched_term in batched_terms:
            term1, term2 = batched_term
            term1_data = self.inverted_index.get(term1, {})
            term2_data = self.inverted_index.get(term2, {})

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


class QueryParser:
    def __init__(self, raw_query: str):
        self.token_stream = TokenStream(raw_query)

    def match_token(self, expected_type: TokenTypes) -> Token:
        token = self.token_stream.peek()
        if token and token.type == expected_type:
            return self.token_stream.consume()

        pos = token.position if token else "EOF"
        val = token.value if token else "End of Query"
        raise ValueError(f"Syntax Error: Expected token type '{expected_type.name}', but got '{val}' at position {pos}")

    def parse(self) -> Node:
        if self.token_stream.peek() is None:
            raise ValueError("Syntax Error: Query cannot be empty.")

        ast_root = self.parse_expression()

        if self.token_stream.peek() is not None:
            leftover = self.token_stream.peek()
            raise ValueError(f"Syntax Error: Unexpected trailing tokens starting at position {leftover.position}")

        return ast_root

    def parse_expression(self) -> Node:
        node = self.parse_term()

        while True:
            token = self.token_stream.peek()
            if token and token.type == TokenTypes.OR:
                self.token_stream.consume()
                right_node = self.parse_term()
                node = OrNode(left=node, right=right_node)
            else:
                break

        return node

    def parse_term(self) -> Node:
        node = self.parse_factor()

        while True:
            token = self.token_stream.peek()
            if token and token.type == TokenTypes.AND:
                self.token_stream.consume()
                right_node = self.parse_factor()
                node = AndNode(left=node, right=right_node)
            else:
                break

        return node

    def parse_factor(self) -> Node:
        token = self.token_stream.peek()

        if token is None:
            raise ValueError("Syntax Error: Unexpected end of query inside an expression.")

        if token.type == TokenTypes.NOT:
            self.token_stream.consume()
            operand = self.parse_factor()
            return NotNode(operand=operand)

        if token.type == TokenTypes.LPAREN:
            self.token_stream.consume()
            node = self.parse_expression()
            self.match_token(TokenTypes.RPAREN)
            return node

        if token.type == TokenTypes.WORD:
            self.token_stream.consume()
            return WordNode(word=token.value)

        if token.type == TokenTypes.PHRASE:
            self.token_stream.consume()
            return PhraseNode(phrase=token.value)

        raise ValueError(f"Syntax Error: Unexpected token '{token.value}' at position {token.position}")


def print_tree(node: Node, indent: str = "") -> None:
    if isinstance(node, WordNode):
        print(f"{indent}├── WordNode: '{node.word}'")
    elif isinstance(node, PhraseNode):
        print(f'{indent}├── PhraseNode: "{node.phrase}"')
    elif isinstance(node, NotNode):
        print(f"{indent}├── NotNode (!)")
        print_tree(node.operand, indent + "│   ")
    elif isinstance(node, AndNode):
        print(f"{indent}├── AndNode (&)")
        print_tree(node.left, indent + "│   ")
        print_tree(node.right, indent + "│   ")
    elif isinstance(node, OrNode):
        print(f"{indent}├── OrNode (|)")
        print_tree(node.left, indent + "│   ")
        print_tree(node.right, indent + "│   ")


if __name__ == "__main__":
    test_query = '(search & "engines") | !software'
    print(f"Testing Parser with Query: {test_query}\n")

    try:
        parser = QueryParser(test_query)
        tree_root = parser.parse()
        print("Successfully generated Abstract Syntax Tree (AST):")
        print_tree(tree_root)
    except ValueError as e:
        print(f"Parser Failed! -> {e}")
