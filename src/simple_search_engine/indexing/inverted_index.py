import json
from collections import defaultdict
from collections.abc import Generator
from pathlib import Path
from typing import Any

from simple_search_engine.utils import JsonWrapper


def doc_tokenizer(doc: Path, encoding: str, chunk_size: int = 8192) -> Generator[tuple[str, int], Any, None]:
    current_term_chars: list[str] = []
    term_position = 0

    with doc.open(encoding=encoding) as f:
        while chunk := f.read(chunk_size):
            for char in chunk:
                if char.isalnum():
                    current_term_chars.append(char.lower())
                elif current_term_chars:
                    yield "".join(current_term_chars), term_position
                    current_term_chars = []
                    term_position += 1

    if current_term_chars:
        yield "".join(current_term_chars), term_position


def get_index_needed_paths(json_wrapper: JsonWrapper, registry_path: Path) -> list[tuple[int, Path]]:
    json_content = json_wrapper.load(registry_path)

    needed_paths: list[tuple[int, Path]] = []
    for doc_id, doc_info in json_content["documents"].items():
        doc_path = Path(doc_info["original_path"])
        if doc_path.exists() and doc_info["status"] == "pending indexing":
            needed_paths.append((int(doc_id), doc_path))

    return needed_paths


def sort_index(invert_index: defaultdict[str, defaultdict[int, list[int]]]) -> dict[str, dict[int, list[int]]]:
    return {
        term: dict(sorted(docs_data.items(), key=lambda item: int(item[0]))) for term, docs_data in invert_index.items()
    }


def save_index(invert_index: dict[str, dict[int, list[int]]], inverted_index_path: Path, encoding: str) -> None:
    with inverted_index_path.open("w", encoding=encoding) as jf:
        json.dump(invert_index, jf, indent=2)


def update_registry_status(
    json_wrapper: JsonWrapper, registry_path: Path, indexed_docs: list[tuple[int, Path]], encoding: str
) -> None:
    registry_content = json_wrapper.load(registry_path)

    for doc_id, _ in indexed_docs:
        if doc_id in registry_content["documents"]:
            registry_content["documents"][doc_id]["status"] = "indexed"

    with registry_path.open("r+", encoding=encoding) as jf:
        jf.seek(0)
        json.dump(registry_content, jf, indent=2)
        jf.truncate()


def index(
    json_wrapper: JsonWrapper, registry_path: Path, inverted_index_path: Path, encoding: str, stop_words: frozenset[str]
):
    needed_paths: list[tuple[int, Path]] = get_index_needed_paths(json_wrapper, registry_path)

    if not needed_paths:
        print("No documents to index.")
        return

    invert_index: defaultdict[str, defaultdict[int, list[int]]] = defaultdict(lambda: defaultdict(list))

    try:
        if inverted_index_path.exists():
            existing_index = json_wrapper.load(inverted_index_path)
            for term, docs_data in existing_index.items():
                for doc_id, positions in docs_data.items():
                    invert_index[term][doc_id] = positions
    except json.JSONDecodeError:
        print("Warning: Existing inverted index is corrupted. Starting with an empty index.")

    for doc_id, doc_path in needed_paths:
        for term, term_position in doc_tokenizer(doc_path, encoding):
            if term not in stop_words:
                invert_index[term][doc_id].append(term_position)

    sorted_index = sort_index(invert_index)
    save_index(sorted_index, inverted_index_path, encoding)
    update_registry_status(json_wrapper, registry_path, needed_paths, encoding)
