from collections.abc import Sequence
from typing import Hashable


def recall_at_k(
    retrieved_ids: Sequence[Hashable],
    expected_ids: Sequence[Hashable],
    k: int,
) -> float:
    expected_set = set(expected_ids)
    if not expected_set or k <= 0:
        return 0.0

    top_k_set = set(retrieved_ids[:k])
    hits = len(top_k_set & expected_set)
    return hits / len(expected_set)
