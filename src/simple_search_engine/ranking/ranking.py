def rank_documents(doc_ids: list[int], query_terms: list[str], tfidf: dict[int, dict[str, float]]) -> list[int]:
    def calculate_score(doc_id: int) -> float:
        doc_vector = tfidf.get(doc_id, {})
        return sum(doc_vector.get(term, 0.0) for term in query_terms)

    return sorted(doc_ids, key=calculate_score, reverse=True)
