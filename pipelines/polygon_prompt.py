"""Convert an ordered simple polygon into SAM's axis-aligned box and negative points.

Coordinates are original-image pixels (u,v). No image rotation or mask clipping.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class PolygonPrompt:
    box: tuple[int, int, int, int]
    negative: list[tuple[int, int]]


def _cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def _intersects(a, b, c, d):
    def on_segment(a, b, p):
        return (_cross(a, b, p) == 0 and min(a[0], b[0]) <= p[0] <= max(a[0], b[0])
                and min(a[1], b[1]) <= p[1] <= max(a[1], b[1]))
    return (any((on_segment(a, b, c), on_segment(a, b, d),
                 on_segment(c, d, a), on_segment(c, d, b)))
            or (_cross(a, b, c)*_cross(a, b, d) < 0
                and _cross(c, d, a)*_cross(c, d, b) < 0))


def polygon_prompt(vertices, image_shape, *, negative_count=16, margin_px=5.0,
                   positive_points=()) -> PolygonPrompt:
    """Validate a simple polygon; sample at most negative_count dispersed background pixels.

Candidates use a deterministic grid of at most 65x65 pixels in the bounding box.
Only strictly exterior pixels with Euclidean edge clearance >= margin_px qualify.
Farthest-point sampling spreads prompts; manual foreground gets the same clearance
and at least one pixel. Small/narrow exterior regions may yield fewer/no points.
"""
    points = np.asarray(vertices)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
            or not np.issubdtype(points.dtype, np.integer)):
        raise ValueError("多边形至少需要 3 个整数像素顶点")
    vertices = [tuple(map(int, p)) for p in points]
    if len(set(vertices)) != len(vertices):
        raise ValueError("多边形顶点不能重复；闭合时无需再点起点")
    h, w = image_shape[:2]
    if any(not (0 <= u < w and 0 <= v < h) for u, v in vertices):
        raise ValueError("多边形顶点超出图像")
    if (not isinstance(negative_count, int) or not 0 <= negative_count <= 128
            or not np.isfinite(margin_px) or margin_px < 0):
        raise ValueError("自动负点数量须为 0~128，边界避让距离须为非负像素数")
    n = len(vertices)
    for i, a in enumerate(vertices):
        b, c = vertices[(i+1) % n], vertices[(i+2) % n]
        if _cross(a, b, c) == 0 and (b[0]-a[0])*(c[0]-b[0]) + (b[1]-a[1])*(c[1]-b[1]) < 0:
            raise ValueError("多边形边不能折返重叠")
        for j in range(i+2, n):
            if i == 0 and j == n-1:
                continue
            if _intersects(a, b, vertices[j], vertices[(j+1) % n]):
                raise ValueError("多边形不能自交，请撤销顶点后重新闭合")
    contour = np.asarray(vertices, np.int32)
    if cv2.contourArea(contour) < 1:
        raise ValueError("多边形面积太小或顶点共线")
    x0, y0 = map(int, contour.min(axis=0))
    x1, y1 = map(int, contour.max(axis=0))
    box = (x0, y0, x1, y1)
    if not negative_count:
        return PolygonPrompt(box, [])
    xs = np.unique(np.linspace(x0, x1, min(65, x1-x0+1)).round().astype(int))
    ys = np.unique(np.linspace(y0, y1, min(65, y1-y0+1)).round().astype(int))
    candidates, clearances = [], []
    for v in ys:
        for u in xs:
            distance = -cv2.pointPolygonTest(contour, (int(u), int(v)), True)
            if distance <= 0 or distance < margin_px:
                continue
            if any((u-pu)**2 + (v-pv)**2 <= max(1.0, margin_px)**2 for pu, pv in positive_points):
                continue
            candidates.append((int(u), int(v)))
            clearances.append(distance)
    if not candidates:
        return PolygonPrompt(box, [])
    coords = np.asarray(candidates, dtype=np.float64)
    nearest = np.full(len(coords), np.inf)
    index = int(np.argmax(clearances))
    selected = []
    for _ in range(min(negative_count, len(coords))):
        selected.append(candidates[index])
        nearest = np.minimum(nearest, ((coords-coords[index])**2).sum(axis=1))
        index = int(nearest.argmax())
    return PolygonPrompt(box, selected)
