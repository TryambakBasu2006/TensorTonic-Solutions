import math


def gaussian_kernel(size: int, sigma: float) -> list:
    """
    Returns a square two-dimensional list representing a normalized Gaussian kernel.
    """
    if size <= 0 or size % 2 == 0:
        raise ValueError("size must be a positive odd integer")
    if sigma <= 0:
        raise ValueError("sigma must be positive")

    half = size // 2
    denom = 2.0 * sigma * sigma
    kernel = []
    total = 0.0

    for y in range(-half, half + 1):
        row = []
        for x in range(-half, half + 1):
            value = math.exp(-(x * x + y * y) / denom)
            row.append(value)
            total += value
        kernel.append(row)

    return [[v / total for v in row] for row in kernel]
