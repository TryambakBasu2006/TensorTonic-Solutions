import copy
import math


def retrieve_top_k(query_embedding, chunks, k):
    """
    Returns: ranked copies of the k most similar chunk records with scores
    """
    if k <= 0 or not chunks:
        return []

    query_norm = math.sqrt(sum(q * q for q in query_embedding))

    scored_chunks = []
    for chunk in chunks:
        chunk_embedding = chunk["embedding"]
        chunk_norm = math.sqrt(sum(c * c for c in chunk_embedding))

        if query_norm == 0.0 or chunk_norm == 0.0:
            similarity = 0.0
        else:
            dot_product = sum(
                q * c for q, c in zip(query_embedding, chunk_embedding)
            )
            similarity = dot_product / (query_norm * chunk_norm)

        record = copy.deepcopy(chunk)
        record["score"] = similarity
        scored_chunks.append(record)

    scored_chunks.sort(key=lambda item: item["score"], reverse=True)
    return scored_chunks[:k]
