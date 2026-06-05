import json
from collections.abc import Generator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from config import ENCODING_UTF8, INVERT_INDEX_PATH, REGISTRY_PATH, TFIDF_VECTORS_PATH
from crawler import get_hash_file
from create_json import initialize_or_update_registry
from indexing.inverted_index import index
from search_engine import QueryOps, intersect, positional_intersect, rank_documents
from tfidf_calculator import build_tfidf_matrix
from utils import JsonLoader


def load_resources():
    if not Path(TFIDF_VECTORS_PATH).exists() or not REGISTRY_PATH.exists():
        raise FileNotFoundError("please run the indexing process first to generate the necessary files.")

    tfidf_matrix = JsonLoader.load(Path(TFIDF_VECTORS_PATH))

    registry = JsonLoader.load(REGISTRY_PATH)

    invert_index = JsonLoader.load(INVERT_INDEX_PATH)

    return tfidf_matrix, invert_index, registry["documents"]


@dataclass
class PhraseQuery:
    terms: list[str]

    def __len__(self):
        return len(self.terms)

    def __bool__(self):
        return bool(self.terms)


@dataclass
class Query:
    term1: str | PhraseQuery
    op: QueryOps
    term2: str | PhraseQuery


def query_tokenizer(query: str) -> list[Any]:
    index = 0
    chars: list[str] = []
    tokens = []
    phrase_tokens: list[str] = []

    while True:
        if index >= len(query):
            if chars:
                tokens.append("".join(chars))
                chars = []
            break

        if query[index] == "(":
            if chars:
                tokens.append("".join(chars))
                chars = []

            index += 1

            while True:
                if index >= len(query):
                    if chars:
                        phrase_tokens.append("".join(chars))
                        chars = []
                    if phrase_tokens:
                        tokens.append(phrase_tokens)
                        phrase_tokens = []
                    break

                if query[index] == " ":
                    if chars:
                        phrase_tokens.append("".join(chars))
                        chars = []
                    index += 1
                    continue

                if query[index] == ")":
                    if chars:
                        phrase_tokens.append("".join(chars))
                        chars = []
                    index += 1

                    tokens.append(phrase_tokens)
                    phrase_tokens = []
                    break

                chars.append(query[index])
                index += 1
            continue

        if query[index] == " ":
            if chars:
                tokens.append("".join(chars))
                chars = []
            index += 1
            continue

        # --- بخش سوم: عملگرهای منطقی ---
        if query[index] in {"&", "|"}:
            # [اضافه شد] تخلیه بافر کلمات چسبیده به عملگر (مثل ab&aba) قبل از ثبت خود عملگر
            if chars:
                tokens.append("".join(chars))
                chars = []

            tokens.append(query[index])
            index += 1
            continue

        chars.append(query[index])
        index += 1

    return tokens


def get_term_obj(raw_term: Any):
    return PhraseQuery(terms=raw_term) if isinstance(raw_term, list) else raw_term


def query_parser(query: str) -> Query:
    tokens = query_tokenizer(query)

    if len(tokens) == 1:
        return Query(get_term_obj(tokens[0]), QueryOps.NONE, "")

    if len(tokens) != 3:
        print("Error: Invalid query format. Expected 'term1 op term2'")
        return Query("", QueryOps.AND, "")

    raw_term1, raw_op, raw_term2 = tokens

    term1 = get_term_obj(raw_term1)

    op_map = {
        "&": QueryOps.AND,
        "|": QueryOps.OR,
    }
    op = op_map.get(raw_op, QueryOps.AND)

    term2 = get_term_obj(raw_term2)

    return Query(term1=term1, op=op, term2=term2)


def execute(
    term1: str | PhraseQuery,
    op: QueryOps,
    term2: str | PhraseQuery,
    tfidf_matrix: dict[int, dict[str, float]],
    invert_index: dict[str, dict[int, list[int]]],
) -> tuple[
    list[int],
    dict[int, set[int]] | dict[int, list[int]] | None,
    dict[int, set[int]] | dict[int, list[int]] | None,
]:
    if not term1:
        return [], {}, {}
    query_terms: list[str] = []
    for t in [term1, term2]:
        if isinstance(t, PhraseQuery):
            query_terms.extend(t.terms)
        elif t:
            query_terms.append(t)

    term1_data = (
        execute_phrase_query(term1, invert_index) if isinstance(term1, PhraseQuery) else invert_index.get(term1, {})
    )
    term2_data = (
        execute_phrase_query(term2, invert_index) if isinstance(term2, PhraseQuery) else invert_index.get(term2, {})
    )

    if term1 and op and term2:
        intersect_result = intersect(term1_data, term2_data, op)
        doc_ids = [obj.doc_id for obj in intersect_result]
    elif term1 and op == QueryOps.NONE and not term2:
        doc_ids = list(term1_data.keys())
    else:
        doc_ids = []

    return rank_documents(doc_ids, query_terms, tfidf_matrix), term1_data, term2_data


def get_batched_terms(terms: list[str]) -> Generator[tuple[str, str], Any, None]:
    index = 0
    while index < len(terms) - 1:
        yield terms[index], terms[index + 1]

        index += 1


def execute_phrase_query(query: PhraseQuery, invert_index: dict[str, dict[int, list[int]]]):
    batched_terms = get_batched_terms(query.terms)
    expected_doc_data = None

    for batched_term in batched_terms:
        # print(batched_term)

        term1, term2 = batched_term
        term1_data = invert_index.get(term1, {})
        term2_data = invert_index.get(term2, {})

        doc_data = intersect(term1_data, term2_data, QueryOps.AND)

        expected_doc_data = positional_intersect(doc_data, expected_doc_data)

    return expected_doc_data


def print_doc_content(
    doc_path: Path,
    doc_id: int,
    term1_data: dict[int, set[int]] | dict[int, list[int]] | None,
    term2_data: dict[int, set[int]] | dict[int, list[int]] | None,
    term1_len: int,
    term2_len: int,
) -> None:
    def expand_phrase_positions(raw_positions: set[int] | list[int], length: int) -> set[int]:
        positions = set(raw_positions) if raw_positions is not None else set()
        if length <= 1:
            return positions

        expanded: set[int] = set()
        for position in positions:
            start = max(0, position - (length - 1))
            expanded.update(range(start, position + 1))
        return expanded

    term1_positions = expand_phrase_positions(term1_data.get(doc_id, set()) if term1_data else set(), term1_len)
    term2_positions = expand_phrase_positions(term2_data.get(doc_id, set()) if term2_data else set(), term2_len)

    try:
        with doc_path.open(encoding=ENCODING_UTF8) as file:
            token_chars: list[str] = []
            token_index = 0

            print()
            print("\033[1mDocument Content with Highlighted Terms:\033[0m")
            print("-" * 40)

            while char := file.read(1):
                if char.isalnum():
                    token_chars.append(char)
                    continue

                if token_chars:
                    token = "".join(token_chars)
                    if token_index in term1_positions:
                        print(f"\033[93m{token}\033[0m", end="")
                    elif token_index in term2_positions:
                        print(f"\033[94m{token}\033[0m", end="")
                    else:
                        print(token, end="")
                    token_chars = []
                    token_index += 1

                print(char, end="")

            if token_chars:
                token = "".join(token_chars)
                if token_index in term1_positions:
                    print(f"\033[93m{token}\033[0m", end="")
                elif token_index in term2_positions:
                    print(f"\033[94m{token}\033[0m", end="")
                else:
                    print(token, end="")

            print()
            print("-" * 100)
            print()

    except Exception as e:
        print(f"    Error reading document content: {e}")


def add_docs(file_paths: list[Path]) -> None:
    content = JsonLoader.load(REGISTRY_PATH)

    def add_single_document_to_engine(file_path: Path) -> None:
        if not file_path.is_file():
            print(f"    Error: {file_path} is not a valid file.")
            return

        docs = content.get("documents", {})
        command_history = content.get("command_history", [])

        doc_id = max(docs.keys()) + 1 if docs else 1

        docs[doc_id] = {
            "original_path": file_path.absolute(),
            "added_at": datetime.now().isoformat(),
            "file_hash": get_hash_file(file_path),
            "file_size": file_path.stat().st_size,
            "last_modified": datetime.fromtimestamp(file_path.stat().st_mtime).isoformat(),
            "last_indexed_at": None,
            "status": "pending indexing",
            "metadata": {
                "title": file_path.name,
                "type": file_path.suffix,
            },
        }

        command_history.append({
            "timestamp": datetime.now().isoformat(),
            "command": "add",
            "doc_id": doc_id,
            "path": file_path.absolute(),
        })

        content["documents"] = docs
        content["command_history"] = command_history

    for file_path in file_paths:
        print(f"Adding document: {file_path}")

        try:
            add_single_document_to_engine(file_path)
        except Exception as e:
            print(f"    Error adding document: {e}")

    with REGISTRY_PATH.open("w", encoding=ENCODING_UTF8) as f:
        json.dump(content, f, indent=4)


def main():
    initialize_or_update_registry()
    index(REGISTRY_PATH)
    build_tfidf_matrix()

    tfidf_matrix, invert_index, documents = load_resources()

    verbose = False

    try:
        while True:
            verbose = False

            raw_query = input("\033[92mEnter a search query: \033[0m").strip()

            if raw_query == "exit":
                print("\033[91mExiting...\033[0m")
                break

            if raw_query.startswith(":add "):
                files_path_str = raw_query[5:].strip()

                add_docs([Path(file_path) for file_path in files_path_str.split(",")])

                continue

            if "-v" in raw_query:
                verbose = True
                raw_query = raw_query.replace("-v", "")

            parsed_query = query_parser(raw_query)

            term1 = parsed_query.term1
            op = parsed_query.op
            term2 = parsed_query.term2

            doc_ids, term1_data, term2_data = execute(
                term1,
                op,
                term2,
                tfidf_matrix,
                invert_index,
            )

            term1_len = len(term1) if isinstance(term1, PhraseQuery) else 1
            term2_len = len(term2) if isinstance(term2, PhraseQuery) else 1

            if doc_ids:
                print(f"\n🔍 Found {len(doc_ids)} documents matching the query:")

                query_terms: list[str] = []
                for t in [term1, term2]:
                    if isinstance(t, PhraseQuery):
                        query_terms.extend(t.terms)
                    else:
                        query_terms.append(t)

                for rank, doc_id in enumerate(doc_ids, 1):
                    doc_info = documents.get(doc_id, {})
                    doc_metadata = doc_info.get("metadata", {})
                    doc_path = doc_info.get("original_path")

                    title = doc_metadata.get("title", f"Document {doc_id}")

                    doc_vector = tfidf_matrix.get(doc_id, {})

                    score = sum(doc_vector.get(term, 0.0) for term in query_terms)

                    print(
                        f" \033[1;95m{rank}.\033[0m [\033[1;96mID: {doc_id}\033[0m] {title} -> Relevance Score: {score:.4f}",
                    )
                    print(f"    Path: {doc_path}")

                    if verbose:
                        print_doc_content(Path(doc_path), doc_id, term1_data, term2_data, term1_len, term2_len)
                print()
            else:
                print("❌ No matching documents found or invalid query format.\n")

    except KeyboardInterrupt:
        print("\n\033[91mExiting...\033[0m")


if __name__ == "__main__":
    main()
