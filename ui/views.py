"""Small, Qt-free adapters from a saved Sample to lab preview data."""

import cv2
import numpy as np


def display_rgb(image: np.ndarray) -> np.ndarray:
    """Convert OpenCV BGR/gray uint8 to contiguous RGB uint8 for QImage."""
    if image.dtype != np.uint8:
        raise ValueError("Display image must be uint8")
    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[2] == 3:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        raise ValueError(f"Expected grayscale or BGR image, got {image.shape}")
    return np.ascontiguousarray(rgb)


def depth_jet_rgb(depth_mm: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Jet preview from positive finite depth in millimetres; invalid pixels black."""
    if depth_mm.ndim != 2 or depth_mm.shape != valid.shape or valid.dtype != np.bool_:
        raise ValueError("depth_mm and valid must be matching [H,W] arrays")
    good = valid & np.isfinite(depth_mm) & (depth_mm > 0)
    scaled = np.zeros(depth_mm.shape, dtype=np.uint8)
    if np.any(good):
        low, high = np.percentile(depth_mm[good], [2, 98])
        if high <= low:
            high = low + 1.0
        scaled[good] = np.clip((depth_mm[good] - low) * 255 / (high - low), 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(scaled, cv2.COLORMAP_JET)
    bgr[~good] = 0
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def display_cloud(sample, max_points: int = 200_000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically thin aligned points; keep row-major original pixel IDs.

    Returned XYZ coordinates are in millimetres; colors are RGB uint8.
    """
    if max_points < 1:
        raise ValueError("max_points must be positive")
    ids = np.flatnonzero(sample.valid_aligned)
    if ids.size > max_points:
        ids = ids[np.linspace(0, ids.size - 1, max_points, dtype=np.int64)]
    xyz_mm = sample.xyz_aligned_mm.reshape(-1, 3)[ids]
    rgb = sample.aligned_bgr.reshape(-1, 3)[ids, ::-1].copy()
    return xyz_mm, rgb, ids


def normals_rgb(normals: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Direction RGB: normalized nx/ny/nz mapped from [-1,1] to [0,255]."""
    if normals.shape != (*valid.shape, 3) or valid.dtype != np.bool_:
        raise ValueError("Expected normals [H,W,3] and bool validity [H,W]")
    lengths = np.linalg.norm(normals, axis=-1)
    good = valid & np.isfinite(normals).all(axis=-1) & np.isfinite(lengths) & (lengths > 0)
    rgb = np.zeros(normals.shape, np.uint8)
    rgb[good] = np.clip((normals[good] / lengths[good, None] + 1) * 127.5, 0, 255).astype(np.uint8)
    return rgb


def display_to_pixel(x: float, y: float, widget_size: tuple[int, int],
                     displayed_size: tuple[int, int], image_size: tuple[int, int]):
    """Map a click through a centered, aspect-fitted pixmap to (u,v), or None.

    Sizes are (width, height); displayed_size must be the actual Qt pixmap size.
    """
    widget_w, widget_h = widget_size
    shown_w, shown_h = displayed_size
    image_w, image_h = image_size
    if min(widget_w, widget_h, shown_w, shown_h, image_w, image_h) <= 0:
        raise ValueError("Image and widget dimensions must be positive")
    left = (widget_w - shown_w) / 2
    top = (widget_h - shown_h) / 2
    if not (left <= x < left + shown_w and top <= y < top + shown_h):
        return None
    u = min(int((x - left) * image_w / shown_w), image_w - 1)
    v = min(int((y - top) * image_h / shown_h), image_h - 1)
    return u, v


def blend_mask_rgb(rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Transparent cyan mask overlay on RGB display data."""
    if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3
            or mask.dtype != np.bool_ or mask.shape != rgb.shape[:2]):
        raise ValueError("Expected RGB uint8 [H,W,3] and bool mask [H,W]")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    result = rgb.copy()
    result[mask] = (rgb[mask] * (1 - alpha) + np.array([0, 255, 255]) * alpha).astype(np.uint8)
    return result


def masked_cloud_colors(rgb: np.ndarray, flat_ids: np.ndarray,
                        mask: np.ndarray) -> np.ndarray:
    """Highlight selected display points using their original aligned pixel IDs."""
    if (rgb.dtype != np.uint8 or rgb.shape != (len(flat_ids), 3)
            or flat_ids.ndim != 1 or mask.dtype != np.bool_ or mask.ndim != 2):
        raise ValueError("Cloud colors, pixel IDs, or mask have incompatible shapes")
    if np.any(flat_ids < 0) or np.any(flat_ids >= mask.size):
        raise ValueError("Cloud pixel ID outside aligned mask")
    colors = (rgb.astype(np.float32) * 0.3).astype(np.uint8)
    colors[mask.reshape(-1)[flat_ids]] = (255, 60, 20)
    return colors
