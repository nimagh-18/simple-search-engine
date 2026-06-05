from collections import defaultdict
from dataclasses import dataclass
from enum import Enum


class QueryOps(Enum):
    AND = "AND"
    OR = "OR"
    NONE = ""


@dataclass
class I:
    doc_id: int
    term1_positions: list[int]
    term2_positions: list[int]


def intersect(
    term1: dict[int, list[int]],
    term2: dict[int, list[int]],
    op: QueryOps,
) -> list[I]:
    term1_doc_ids = list(term1.keys())
    term2_doc_ids = list(term2.keys())

    doc_id_and_positions: list[I] = []
    p1, p2 = 0, 0

    while (op == QueryOps.AND and p1 < len(term1_doc_ids) and p2 < len(term2_doc_ids)) or (
        op == QueryOps.OR and (p1 < len(term1_doc_ids) or p2 < len(term2_doc_ids))
    ):
        doc_id1 = term1_doc_ids[p1] if p1 < len(term1_doc_ids) else float("inf")
        doc_id2 = term2_doc_ids[p2] if p2 < len(term2_doc_ids) else float("inf")

        if doc_id1 == doc_id2:
            doc_id1_positions = term1[doc_id1]
            doc_id2_positions = term2[doc_id2]
            doc_id_and_positions.append(I(doc_id1, doc_id1_positions, doc_id2_positions))
            p1 += 1
            p2 += 1
        elif doc_id1 < doc_id2:
            if op == QueryOps.OR:
                doc_id1_positions = term1[doc_id1]
                doc_id_and_positions.append(I(doc_id1, doc_id1_positions, []))
            p1 += 1
        else:
            if op == QueryOps.OR:
                doc_id2_positions = term2[doc_id2]
                doc_id_and_positions.append(I(doc_id2, [], doc_id2_positions))
            p2 += 1

    return doc_id_and_positions


def positional_intersect(d: list[I], previous_term2_positions: dict[int, set[int]] | None = None):
    valid_ids: defaultdict[int, set[int]] = defaultdict(set)

    for object in d:
        doc_id = object.doc_id
        term1_pos = object.term1_positions
        term2_pos = object.term2_positions

        p1 = 0
        p2 = 0

        try:
            previous_term2_pos = previous_term2_positions[doc_id] if previous_term2_positions is not None else None
        except KeyError:
            continue

        while p1 < len(term1_pos) and p2 < len(term2_pos):
            current_pos1 = term1_pos[p1]
            current_pos2 = term2_pos[p2]

            if current_pos2 - current_pos1 == 1 and (previous_term2_pos is None or current_pos1 in previous_term2_pos):
                valid_ids[doc_id].add(current_pos2)

                p1 += 1
                p2 += 1

                continue
            if current_pos1 < current_pos2:
                p1 += 1

                continue
            if current_pos2 < current_pos1:
                p2 += 1

                continue
    return dict(valid_ids)


def rank_documents(doc_ids: list[int], query_terms: list[str], tfidf: dict[int, dict[str, float]]) -> list[int]:
    def calculate_score(doc_id: int) -> float:
        doc_vector = tfidf.get(doc_id, {})
        return sum(doc_vector.get(term, 0.0) for term in query_terms)

    return sorted(doc_ids, key=calculate_score, reverse=True)
