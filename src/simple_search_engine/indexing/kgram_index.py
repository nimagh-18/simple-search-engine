from collections import defaultdict
from pathlib import Path

from simple_search_engine.utils import JsonWrapper, get_batched_terms


def kgram_index(invert_index: dict[str, dict[int, list[int]]]):
    terms = list(invert_index.keys())
    k_gram_index: defaultdict[str, list[str]] = defaultdict(list)

    for original_term in terms:
        wrapped_term = f"${original_term}$"

        for batched in get_batched_terms(wrapped_term):
            batched_term = "".join(batched)

            k_gram_index[batched_term].append(original_term)

    return dict(k_gram_index)


def save_kgram_index(json_wrapper: JsonWrapper, kgram_index_path: Path, invert_index: dict[str, dict[int, list[int]]]):
    json_wrapper.save(kgram_index_path, kgram_index(invert_index))
