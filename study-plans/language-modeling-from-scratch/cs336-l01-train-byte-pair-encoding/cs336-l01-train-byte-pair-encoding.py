from collections import Counter


def train_bpe(corpus: list[str], vocab_size: int) -> dict:
    """
    Returns a dictionary of learned vocab entries and ordered merges.
    """
    if vocab_size <= 256:
        return {"vocab": [], "merges": []}

    token_bytes: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    sequences: list[list[int]] = [list(text.encode("utf-8")) for text in corpus]

    merges: list[list[int]] = []
    vocab: list[list] = []
    next_id = 256

    while len(token_bytes) < vocab_size:
        pair_counts: Counter[tuple[int, int]] = Counter()
        for seq in sequences:
            for i in range(len(seq) - 1):
                pair_counts[(seq[i], seq[i + 1])] += 1

        if not pair_counts:
            break

        left_id, right_id = max(
            pair_counts,
            key=lambda pair: (
                pair_counts[pair],
                token_bytes[pair[0]],
                token_bytes[pair[1]],
            ),
        )
        new_bytes = token_bytes[left_id] + token_bytes[right_id]

        new_id = next_id
        next_id += 1

        token_bytes[new_id] = new_bytes
        merges.append([int(left_id), int(right_id), int(new_id)])
        vocab.append([int(new_id), [int(b) for b in new_bytes]])

        for idx, seq in enumerate(sequences):
            if len(seq) < 2:
                continue
            merged: list[int] = []
            i = 0
            n = len(seq)
            while i < n:
                if i + 1 < n and seq[i] == left_id and seq[i + 1] == right_id:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(seq[i])
                    i += 1
            sequences[idx] = merged

    return {"vocab": vocab, "merges": merges}
