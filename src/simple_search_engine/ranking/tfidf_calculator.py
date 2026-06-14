import json
import math
from collections import defaultdict
from pathlib import Path

from simple_search_engine.utils import JsonWrapper


def tfidf_calculator(
    invert_index: dict[str, dict[int, list[int]]],
    all_docs_count: int,
) -> defaultdict[int, dict[str, float]]:
    tfidf: defaultdict[int, dict[str, float]] = defaultdict(dict)

    for term, docs_data in invert_index.items():
        df = len(docs_data)
        idf = math.log10(all_docs_count / df)

        for doc_id, positions in docs_data.items():
            tf = math.log10(len(positions)) + 1

            tfidf[doc_id][term] = round(tf * idf, 4)

    return tfidf


def build_tfidf_matrix(
    json_wrapper: JsonWrapper,
    registry_path: Path,
    inverted_index_path: Path,
    tfidf_vectors_path: Path,
    encoding: str,
):
    if not inverted_index_path.exists() or not registry_path.exists():
        print("Error: Missing registry or index cache. Please run indexer first.")
        return

    registry_data = json_wrapper.load(registry_path)
    all_docs_count = registry_data["index_metadata"]["total_documents"]

    invert_index = json_wrapper.load(inverted_index_path)

    print(f"Calculating TF-IDF vectors for {all_docs_count} documents...")
    tfidf_matrix = tfidf_calculator(invert_index, all_docs_count)

    with tfidf_vectors_path.open("w", encoding=encoding) as jf:
        json.dump(tfidf_matrix, jf, indent=2)

    print(f"Successfully saved TF-IDF vectors to {tfidf_vectors_path}")
