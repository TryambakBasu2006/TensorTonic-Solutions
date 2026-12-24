import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """
    T_arr = np.asarray(T, dtype=float)
    pts = np.asarray(points, dtype=float)

    if pts.size == 0:
        return np.empty((0, 3), dtype=float)

    is_single = pts.ndim == 1
    pts_2d = np.atleast_2d(pts)  # Shape: (N, 3)

    # Convert to homogeneous coordinates by appending a column of 1s -> (N, 4)
    ones = np.ones((pts_2d.shape[0], 1), dtype=float)
    pts_h = np.hstack([pts_2d, ones])

    # Multiply using T.T because points are stored as row vectors (N, 4)
    transformed_h = pts_h @ T_arr.T

    # Convert back to 3D Cartesian coordinates
    transformed = transformed_h[:, :3] / transformed_h[:, 3:4]

    return transformed[0] if is_single else transformed

    