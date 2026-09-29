"""Single-seed, fixed-plane region growing on organized XYZ in millimetres.

No camera/Qt dependency. The fixed seed plane prevents cumulative normal drift.
Four-connected pixel edges are additionally gated by Euclidean 3D distance.
"""

from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


@dataclass(frozen=True)
class PlaneResult:
    mask: np.ndarray
    normal: np.ndarray
    center_mm: np.ndarray
    rms_mm: float
    valid_fraction: float


def _fit(points):
    if len(points) < 6:
        raise ValueError("种子邻域有效点不足，请换一个平面内部种子")
    center = points.mean(axis=0)
    _, singular, vectors = np.linalg.svd(points - center, full_matrices=False)
    if singular[1] < 1e-6:
        raise ValueError("种子邻域有效点不足或近似共线，请换一个平面内部种子")
    return center, vectors[-1]


def _normals(xyz, valid, radius, max_step):
    # Central differences, with one-sided fallback at holes/image boundaries.
    tangents = []
    for axis in (1, 0):
        tangent = np.zeros_like(xyz)
        for sign in (-1, 1):
            neighbor = np.roll(xyz, sign * radius, axis=axis)
            good = np.roll(valid, sign * radius, axis=axis) & valid
            boundary = [slice(None), slice(None)]
            boundary[axis] = slice(0, radius) if sign > 0 else slice(-radius, None)
            good[tuple(boundary)] = False
            delta = neighbor - xyz
            good &= np.linalg.norm(delta, axis=2) <= max_step * radius
            tangent += np.where(good[..., None], delta * (-sign), 0)
        tangents.append(tangent)
    normal = np.cross(*tangents)
    length = np.linalg.norm(normal, axis=2)
    good = valid & (length > 1e-8)
    normal /= np.where(good, length, 1)[..., None]
    return normal, good


def grow_plane(xyz_mm, valid, seed_uv, *, seed_radius=8, normal_radius=2,
               angle_deg=25.0, distance_mm=2.0, max_step_mm=5.0):
    """Return the seed's four-connected planar component at original resolution.

    seed_uv=(u,v) indexes aligned_bgr/xyz_aligned_mm. Local seed PCA is iteratively
    trimmed at distance_mm; local finite-difference normals are compared without
    sign ambiguity. Invalid pixels are never filled. Input arrays stay untouched.
    """
    xyz = np.asarray(xyz_mm)
    if xyz.ndim != 3 or xyz.shape[2] != 3 or valid.shape != xyz.shape[:2] or valid.dtype != np.bool_:
        raise ValueError("需要 XYZ [H,W,3] 与同尺寸 bool 有效掩码")
    if (not isinstance(seed_radius, int) or not isinstance(normal_radius, int)
            or seed_radius < 1 or normal_radius < 1
            or not all(np.isfinite(x) and x > 0 for x in (angle_deg, distance_mm, max_step_mm))
            or angle_deg >= 90):
        raise ValueError("半径须为正整数；距离须为正数；法线角度须在 0~90° 之间")
    h, w = valid.shape
    u, v = seed_uv
    if not isinstance(u, (int, np.integer)) or not isinstance(v, (int, np.integer)) or not (0 <= u < w and 0 <= v < h):
        raise ValueError("种子必须是图像内整数像素 (u,v)")
    good = valid & np.isfinite(xyz).all(axis=2) & (xyz[..., 2] > 0)
    if not good[v, u]:
        raise ValueError("种子没有有效深度，请在有效平面内重新点选")
    xyz = np.where(good[..., None], xyz, 0).astype(np.float32)
    region = np.s_[max(0, v-seed_radius):v+seed_radius+1, max(0, u-seed_radius):u+seed_radius+1]
    points = xyz[region][good[region]].astype(np.float64)
    points = points[np.linalg.norm(points - xyz[v, u], axis=1) <= max_step_mm * seed_radius]
    for _ in range(4):
        center, normal = _fit(points)
        keep = np.abs((points-center) @ normal) <= distance_mm
        if keep.all():
            break
        points = points[keep]
    center, normal = _fit(points)
    if abs((xyz[v, u]-center) @ normal) > distance_mm:
        raise ValueError("种子不在拟合平面上，请换种子或调整邻域/距离阈值")
    normals, normal_good = _normals(xyz, good, normal_radius, max_step_mm)
    eligible = (normal_good & (np.abs(normals @ normal) >= np.cos(np.deg2rad(angle_deg)))
                & (np.abs((xyz-center) @ normal) <= distance_mm))
    if not eligible[v, u]:
        raise ValueError("种子局部法线不稳定，请选择平面内部或调整法线半径/角度")
    ids = np.arange(h*w, dtype=np.int32).reshape(h, w)
    rows, cols = [], []
    for first, second in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        edge = (eligible[first] & eligible[second]
                & (np.linalg.norm(xyz[first]-xyz[second], axis=2) <= max_step_mm))
        rows.append(ids[first][edge])
        cols.append(ids[second][edge])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    graph = coo_matrix((np.ones(len(rows), np.uint8), (rows, cols)), shape=(h*w, h*w)).tocsr()
    _, labels = connected_components(graph, directed=False)
    mask = (labels.reshape(h, w) == labels[v*w+u]) & eligible
    residual = (xyz[mask]-center) @ normal
    return PlaneResult(mask, normal, center, float(np.sqrt(np.mean(residual**2))),
                       float(mask.sum() / good.sum()))
