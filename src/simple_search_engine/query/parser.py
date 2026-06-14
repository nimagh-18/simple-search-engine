from simple_search_engine.query.node_types import AndNode, Node, NotNode, OrNode, PhraseNode, WordNode
from simple_search_engine.query.tokenizer import Token, TokenStream, TokenTypes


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
