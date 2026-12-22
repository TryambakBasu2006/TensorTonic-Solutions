import numpy as np

def dropout(
    x: list,
    p: float = 0.5,
    rng: np.random.Generator = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (output, dropout_pattern) as NumPy arrays matching the shape of x.
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError("Dropout probability p must be between 0 and 1.")

    x_arr = np.asarray(x, dtype=float)

    if p == 1.0:
        dropout_pattern = np.zeros_like(x_arr)
        return np.zeros_like(x_arr), dropout_pattern

    rand = rng.random(x_arr.shape) if rng is not None else np.random.random(x_arr.shape)
    keep_mask = rand >= p
    dropout_pattern = keep_mask / (1.0 - p)
    output = x_arr * dropout_pattern

    return output, dropout_pattern
