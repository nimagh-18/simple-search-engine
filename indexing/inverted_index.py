import json
from collections import defaultdict
from collections.abc import Generator
from pathlib import Path
from typing import Any

from config import ENCODING_UTF8, INVERT_INDEX_PATH, STOPWORDS
from utils import JsonLoader


def doc_tokenizer(doc: Path, chunk_size: int = 8192) -> Generator[tuple[str, int], Any, None]:
    current_term_chars: list[str] = []
    term_position = 0

    with doc.open(encoding=ENCODING_UTF8) as f:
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


def get_index_needed_paths(registry_path: Path) -> list[tuple[int, Path]]:
    json_content = JsonLoader.load(registry_path)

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


def save_index(invert_index: dict[str, dict[int, list[int]]]) -> None:
    with INVERT_INDEX_PATH.open("w", encoding=ENCODING_UTF8) as jf:
        json.dump(invert_index, jf, indent=2)


def update_registry_status(indexed_docs: list[tuple[int, Path]]) -> None:
    registry_path = Path(".documents_registry.json")

    registry_content = JsonLoader.load(registry_path)

    for doc_id, _ in indexed_docs:
        doc_id_str = doc_id

        if doc_id_str in registry_content["documents"]:
            registry_content["documents"][doc_id_str]["status"] = "indexed"

    with registry_path.open("r+", encoding=ENCODING_UTF8) as jf:
        jf.seek(0)
        json.dump(registry_content, jf, indent=2)
        jf.truncate()


def index(registry_path: Path):
    needed_paths: list[tuple[int, Path]] = get_index_needed_paths(registry_path)

    if not needed_paths:
        print("No documents to index.")
        return

    invert_index: defaultdict[str, defaultdict[int, list[int]]] = defaultdict(lambda: defaultdict(list))

    try:
        if INVERT_INDEX_PATH.exists():
            existing_index = JsonLoader.load(INVERT_INDEX_PATH)
            for term, docs_data in existing_index.items():
                for doc_id, positions in docs_data.items():
                    invert_index[term][doc_id] = positions
    except json.JSONDecodeError:
        print("Warning: Existing inverted index is corrupted. Starting with an empty index.")

    for doc_id, doc_path in needed_paths:
        for term, term_position in doc_tokenizer(doc_path):
            if term not in STOPWORDS:
                invert_index[term][doc_id].append(term_position)

    sorted_index = sort_index(invert_index)
    save_index(sorted_index)
    update_registry_status(needed_paths)
