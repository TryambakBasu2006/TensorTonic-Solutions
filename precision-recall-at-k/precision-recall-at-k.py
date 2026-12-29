def precision_recall_at_k(recommended: list, relevant: list, k: int) -> list[float]:
    """
    Returns [precision, recall] as a list of two floats.
    """
    if k <= 0:
        return [0.0, 0.0]

    relevant_set = set(relevant)
    if not relevant_set:
        return [0.0, 0.0]

    top_k = recommended[:k]
    hits = len(set(top_k) & relevant_set)

    precision = hits / k
    recall = hits / len(relevant_set)

    return [precision, recall]
