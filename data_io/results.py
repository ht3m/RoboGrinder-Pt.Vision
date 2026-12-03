"""Save compact, reproducible outputs from offline pipeline experiments."""

from datetime import datetime
import json
from pathlib import Path
import re
from urllib.parse import urlsplit, urlunsplit

import cv2
import numpy as np


SCHEMA_VERSION = 1


def _is_image_only(sample):
    return not getattr(sample, "has_depth", True)


def _image_source(sample):
    return {"type": "image2d", "file": sample.path.name,
            "sha256": sample.metadata["sha256"], "exif_orientation_applied": True}


def save_vlm_result(results_root, sample, report, *, now=None):
    """Save a text-only or grounding experiment without requiring a SAM mask."""
    created = now or datetime.now().astimezone()
    parent = Path(results_root) / sample.sample_id
    parent.mkdir(parents=True, exist_ok=True)
    stem = created.strftime("%Y%m%d_%H%M%S") + "_vlm"
    folder = parent / stem
    suffix = 1
    while folder.exists():
        folder = parent / f"{stem}_{suffix:02d}"
        suffix += 1
    payload = {"schema_version": 1, "route": "vlm", "sample_id": sample.sample_id,
               "created_at": created.isoformat(timespec="seconds"),
               "coordinate_system": "targets_pixel: aligned_bgr pixel grid (u,v)",
               "experiment": _without_secrets(report)}
    if _is_image_only(sample):
        payload.update(schema_version=2, source=_image_source(sample),
                       coordinate_system="targets_pixel: EXIF-oriented image pixel grid (u,v)")
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    folder.mkdir()
    (folder / "vlm.json").write_text(encoded + "\n", encoding="utf-8")
    (folder / "reply.txt").write_text((report.get("response") or {}).get("text", ""), encoding="utf-8")
    return folder


def _without_secrets(value):
    """Drop credential-like fields before metadata reaches disk."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            lowered = str(key).lower()
            if lowered in {"api_key", "apikey", "authorization", "token", "secret"}:
                continue
            if lowered in {"url", "endpoint"} and isinstance(item, str):
                parsed = urlsplit(item)
                if parsed.scheme in {"http", "https"}:
                    host = parsed.netloc.rsplit("@", 1)[-1]
                    item = urlunsplit((parsed.scheme, host, parsed.path, "", ""))
            result[str(key)] = _without_secrets(item)
        return result
    if isinstance(value, (list, tuple)):
        return [_without_secrets(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def save_result(results_root, sample, route, mask, *, parameters=None, prompt=None,
                models=None, metrics=None, aligned_bgr=None, now=None):
    """Write original-resolution mask and small metadata; never copy capture arrays."""
    mask = np.asarray(mask)
    if mask.dtype != np.bool_ or mask.ndim != 2:
        raise ValueError("result mask must be bool [H,W]")
    image_only = _is_image_only(sample)
    shape = sample.aligned_bgr.shape[:2] if image_only else sample.valid_aligned.shape
    if mask.shape != shape:
        raise ValueError("result mask must match aligned image/XYZ pixel dimensions")
    if not route or not re.fullmatch(r"[A-Za-z0-9_-]+", route):
        raise ValueError("route must be a short filesystem-safe identifier")
    if aligned_bgr is not None and (aligned_bgr.dtype != np.uint8 or aligned_bgr.shape != (*mask.shape, 3)):
        raise ValueError("aligned_bgr must be uint8 [H,W,3]")

    valid_points = None if image_only else int((mask & sample.valid_aligned).sum())
    pixel_count = int(mask.sum())
    measured = {"mask_pixels": pixel_count,
                "valid_3d_points": valid_points,
                "valid_depth_coverage": (None if image_only else
                                         valid_points / pixel_count if pixel_count else 0.0)}
    measured.update(metrics or {})
    created = now or datetime.now().astimezone()
    stamp = created.strftime("%Y%m%d_%H%M%S")
    parent = Path(results_root) / sample.sample_id
    parent.mkdir(parents=True, exist_ok=True)
    folder = parent / f"{stamp}_{route}"
    suffix = 1
    while folder.exists():
        folder = parent / f"{stamp}_{route}_{suffix:02d}"
        suffix += 1
    folder.mkdir()

    encoded_ok, encoded = cv2.imencode(".png", mask.astype(np.uint8) * 255)
    if not encoded_ok:
        raise RuntimeError("cannot encode result mask")
    (folder / "mask.png").write_bytes(encoded.tobytes())
    files = ["mask.png"]
    if aligned_bgr is not None:
        from ui.views import blend_mask_rgb, display_rgb
        overlay_rgb = blend_mask_rgb(display_rgb(aligned_bgr), mask)
        overlay_bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)
        ok, overlay = cv2.imencode(".png", overlay_bgr)
        if not ok:
            raise RuntimeError("cannot encode result overlay")
        (folder / "overlay.png").write_bytes(overlay.tobytes())
        files.append("overlay.png")
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "created_at": created.astimezone().isoformat(timespec="seconds"),
        "sample_id": sample.sample_id,
        "route": route,
        "mask_shape": list(mask.shape),
        "coordinate_system": "aligned_bgr pixel grid; row-major [v,u]",
        "coordinate_unit": "mm",
        "parameters": _without_secrets(parameters or {}),
        "prompt": _without_secrets(prompt),
        "models": _without_secrets(models or {}),
        "metrics": _without_secrets(measured),
        "files": files,
    }
    if image_only:
        metadata.update(schema_version=2, source=_image_source(sample), coordinate_unit="pixel",
                        coordinate_system="EXIF-oriented image pixel grid; row-major [v,u]")
    (folder / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return folder


def load_result(path):
    """Read and validate one compact saved result."""
    path = Path(path)
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("schema_version") not in (SCHEMA_VERSION, 2):
        raise ValueError(f"unsupported result schema: {metadata.get('schema_version')}")
    if not (path / "mask.png").is_file():
        raise ValueError(f"missing mask.png in {path}")
    raw = cv2.imdecode(np.fromfile(path / "mask.png", dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if raw is None or raw.shape != tuple(metadata.get("mask_shape", ())):
        raise ValueError(f"mask dimensions do not match metadata in {path}")
    return metadata, raw > 0


def compare_results(first_path, second_path):
    """Compare two same-sample results using pixel IoU and saved 3D point counts."""
    first_meta, first_mask = load_result(first_path)
    second_meta, second_mask = load_result(second_path)
    if first_meta.get("sample_id") != second_meta.get("sample_id"):
        raise ValueError("results belong to different samples")
    if first_meta.get("source") != second_meta.get("source"):
        raise ValueError("results refer to different source images or content")
    if first_mask.shape != second_mask.shape:
        raise ValueError("result masks have different dimensions")
    intersection = int(np.logical_and(first_mask, second_mask).sum())
    union = int(np.logical_or(first_mask, second_mask).sum())
    first_points = first_meta.get("metrics", {}).get("valid_3d_points")
    second_points = second_meta.get("metrics", {}).get("valid_3d_points")
    return {"sample_id": first_meta["sample_id"], "iou": intersection / union if union else 1.0,
            "intersection_pixels": intersection, "union_pixels": union,
            "valid_3d_points": [first_points, second_points],
            "valid_3d_points_difference": (second_points - first_points
                                           if first_points is not None and second_points is not None else None)}
