"""Measure original XYZ points without smoothing, fitting or projection."""
import numpy as np


def point_distance(xyz_mm, first_id, second_id):
    """IDs are row-major indices in the original organized XYZ array."""
    xyz = np.asarray(xyz_mm)
    if xyz.ndim != 3 or xyz.shape[-1] != 3:
        raise ValueError("XYZ 必须为 H×W×3")
    points = xyz.reshape(-1, 3)
    ids = (first_id, second_id)
    if any(not isinstance(i, (int, np.integer)) or not 0 <= i < len(points) for i in ids):
        raise ValueError("测量点索引无效")
    pair = points[list(ids)].astype(np.float64)
    if not np.isfinite(pair).all() or np.any(pair[:, 2] <= 0):
        raise ValueError("测量点没有有效深度")
    return pair, float(np.linalg.norm(pair[1] - pair[0]))
