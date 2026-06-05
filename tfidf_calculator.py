import json
import math
from collections import defaultdict

from config import ENCODING_UTF8, INVERT_INDEX_PATH, REGISTRY_PATH, TFIDF_VECTORS_PATH
from utils import JsonLoader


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


def build_tfidf_matrix():
    if not INVERT_INDEX_PATH.exists() or not REGISTRY_PATH.exists():
        print("Error: Missing registry or index cache. Please run indexer first.")
        return

    registry_data = JsonLoader.load(REGISTRY_PATH)
    all_docs_count = registry_data["index_metadata"]["total_documents"]

    invert_index = JsonLoader.load(INVERT_INDEX_PATH)

    print(f"Calculating TF-IDF vectors for {all_docs_count} documents...")
    tfidf_matrix = tfidf_calculator(invert_index, all_docs_count)

    with TFIDF_VECTORS_PATH.open("w", encoding=ENCODING_UTF8) as jf:
        json.dump(tfidf_matrix, jf, indent=2)

    print(f"Successfully saved TF-IDF vectors to {TFIDF_VECTORS_PATH}")
