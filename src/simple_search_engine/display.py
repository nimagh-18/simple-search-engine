from __future__ import annotations

from pathlib import Path
from typing import Any


def print_doc_content(doc_path: Path, query_terms: list[str], encoding: str) -> None:
    try:
        with doc_path.open(encoding=encoding) as file:
            token_chars: list[str] = []

            print()
            print("\033[1mDocument Content with Highlighted Terms:\033[0m")
            print("-" * 40)

            search_set = set(query_terms)

            while char := file.read(1):
                if char.isalnum():
                    token_chars.append(char)
                    continue

                if token_chars:
                    token = "".join(token_chars)
                    if token.lower() in search_set:
                        print(f"\033[93m{token}\033[0m", end="")
                    else:
                        print(token, end="")
                    token_chars = []

                print(char, end="")

            if token_chars:
                token = "".join(token_chars)
                if token.lower() in search_set:
                    print(f"\033[93m{token}\033[0m", end="")
                else:
                    print(token, end="")

            print()
            print("-" * 100)
            print()

    except Exception as e:
        print(f"    Error reading document content: {e}")


def display_search_results(
    ranked_doc_ids: list[int],
    query_terms: list[str],
    documents: dict[Any, Any],
    tfidf_matrix: dict[Any, Any],
    verbose: bool,
    encoding: str,
) -> None:
    if not ranked_doc_ids:
        print(f"\n🔍 Found {len(ranked_doc_ids)} documents matching the query:")
        return

    for rank, doc_id in enumerate(ranked_doc_ids, 1):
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
            print_doc_content(Path(doc_path), query_terms, encoding)
    print()
