import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = max_len if provided else max(len(seq) for seq in seqs) or 0
    """
    n = len(seqs)
    if max_len is not None:
        l = max_len
    elif n > 0:
        l = max(len(seq) for seq in seqs)
    else:
        l = 0

    padded = np.full((n, l), pad_value, dtype=int)

    for i, seq in enumerate(seqs):
        trunc = seq[:l]
        if trunc:
            padded[i, :len(trunc)] = trunc

    return padded
