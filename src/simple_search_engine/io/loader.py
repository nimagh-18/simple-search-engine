from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from simple_search_engine.utils import JsonWrapper


def load_resources(json_wrapper: JsonWrapper, registry_path: Path, inverted_index_path: Path, tfidf_vectors_path: Path):
    if not Path(tfidf_vectors_path).exists() or not registry_path.exists():
        raise FileNotFoundError("please run the indexing process first to generate the necessary files.")

    tfidf_matrix = json_wrapper.load(Path(tfidf_vectors_path))

    registry = json_wrapper.load(registry_path)

    invert_index = json_wrapper.load(inverted_index_path)

    return tfidf_matrix, invert_index, registry["documents"]
