from collections import deque
import numpy as np


def go_group_liberties(board: list, row: int, col: int) -> tuple:
    """
    Returns: a tuple of two sorted coordinate lists: group and liberties.
    """
    grid = np.asarray(board, dtype=int)
    if grid.ndim != 2 or grid.size == 0:
        return [], []

    rows, cols = grid.shape
    sr, sc = int(row), int(col)
    if not (0 <= sr < rows and 0 <= sc < cols):
        return [], []

    color = int(grid[sr, sc])
    if color == 0:
        return [], []

    group = {(sr, sc)}
    liberties = set()
    queue = deque([(sr, sc)])

    while queue:
        r, c = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                val = int(grid[nr, nc])
                if val == 0:
                    liberties.add((nr, nc))
                elif val == color and (nr, nc) not in group:
                    group.add((nr, nc))
                    queue.append((nr, nc))

    return sorted(group), sorted(liberties)
