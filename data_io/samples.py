"""Read immutable Mech-Eye v1 samples for offline pipelines.

Images are OpenCV BGR (raw_2d may be grayscale); coordinates are millimetres.
All image/XYZ indices are [v, u], with flat index v * width + u.
"""

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np


REQUIRED_FILES = (
    "2d.png", "depth_mm.tiff", "aligned_bgr.png", "geometry.npz",
    "calibration.json", "parameters.json", "metadata.json",
    "cloud.ply", "cloud_textured.ply",
)


class SampleError(ValueError):
    """A capture is incomplete or violates docs/DATA_FORMAT.md."""


@dataclass(frozen=True)
class Sample:
    path: Path
    raw_2d: np.ndarray  # BGR or grayscale; not assumed aligned to XYZ
    aligned_bgr: np.ndarray  # BGR [Ha, Wa, 3]
    depth_mm: np.ndarray  # float32 [Hd, Wd]
    xyz_depth_mm: np.ndarray  # float32 [Hd, Wd, 3]
    valid_depth: np.ndarray  # bool [Hd, Wd]
    xyz_aligned_mm: np.ndarray  # float32 [Ha, Wa, 3]
    valid_aligned: np.ndarray  # bool [Ha, Wa]
    metadata: dict
    calibration: dict
    parameters: dict
    normals_aligned: np.ndarray | None = None
    curvature_aligned: np.ndarray | None = None
    valid_normals_aligned: np.ndarray | None = None
    robot_context: dict | None = None

    @property
    def sample_id(self) -> str:
        return self.path.name

    @property
    def has_depth(self) -> bool:
        return True


def _image(path: Path) -> np.ndarray:
    # imdecode handles non-ASCII paths on Windows; UNCHANGED preserves float TIFF.
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.size == 0:
        raise SampleError(f"Cannot decode image: {path}")
    return image


def _json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SampleError(f"Expected JSON object: {path}")
    return data


def load_sample(path: str | Path) -> Sample:
    """Load a complete v1 directory; raise SampleError on invalid input."""
    path = Path(path)
    if not path.is_dir():
        raise SampleError(f"Sample directory missing: {path}")
    if (path / "INCOMPLETE").exists():
        raise SampleError(f"Sample is INCOMPLETE: {path}")
    missing = [name for name in REQUIRED_FILES if not (path / name).is_file()]
    if missing:
        raise SampleError(f"Missing sample files in {path}: {', '.join(missing)}")
    try:
        metadata = _json(path / "metadata.json")
        if metadata.get("schema_version") != 1:
            raise SampleError(f"Unsupported schema_version in {path}: {metadata.get('schema_version')!r}")
        if metadata.get("sample_id") != path.name:
            raise SampleError(f"sample_id does not match directory: {path}")
        if metadata.get("coordinate_unit", "mm") != "mm":
            raise SampleError(f"Expected millimetre coordinates: {path}")
        for name in metadata.get("files", []):
            if not isinstance(name, str) or Path(name).name != name or not (path / name).is_file():
                raise SampleError(f"Missing or invalid metadata file entry: {name!r}")

        raw = _image(path / "2d.png")
        aligned = _image(path / "aligned_bgr.png")
        depth = _image(path / "depth_mm.tiff")
        with np.load(path / "geometry.npz", allow_pickle=False) as archive:
            arrays = {name: archive[name].copy() for name in (
                "xyz_depth_mm", "valid_depth", "xyz_aligned_mm", "valid_aligned")}
            normal_names = ("normals_aligned", "curvature_aligned", "valid_normals_aligned")
            normals = {name: archive[name].copy() for name in normal_names if name in archive}
        if normals or "normals_aligned" in metadata.get("capture_extras", []):
            for name in normal_names:
                expected_shape = aligned.shape if name == "normals_aligned" else aligned.shape[:2]
                expected_dtype = np.bool_ if name == "valid_normals_aligned" else np.float32
                if name not in normals or normals[name].shape != expected_shape or normals[name].dtype != expected_dtype:
                    raise SampleError(f"Invalid or missing {name} in {path}")
        if "mraw" in metadata.get("capture_extras", []):
            mraw = path / "capture.mraw"
            if not mraw.is_file() or mraw.stat().st_size == 0:
                raise SampleError(f"Missing or empty MRAW in {path}")
        robot_context = None
        if "robot_context" in metadata.get("capture_extras", []) or (path / "robot_context.json").exists():
            from data_io.robot_context import validate_robot_context
            robot_context = validate_robot_context(_json(path / "robot_context.json"))

        if raw.ndim not in (2, 3) or (raw.ndim == 3 and raw.shape[2] != 3):
            raise SampleError(f"Invalid raw 2D shape in {path}: {raw.shape}")
        if aligned.ndim != 3 or aligned.shape[2] != 3 or aligned.dtype != np.uint8:
            raise SampleError(f"Invalid aligned BGR image in {path}: {aligned.shape}, {aligned.dtype}")
        if depth.ndim != 2 or depth.dtype != np.float32:
            raise SampleError(f"Expected float32 depth_mm [H,W] in {path}")
        if arrays["xyz_depth_mm"].shape != (*depth.shape, 3):
            raise SampleError(f"Depth XYZ shape mismatch in {path}")
        if arrays["valid_depth"].shape != depth.shape:
            raise SampleError(f"Depth valid-mask shape mismatch in {path}")
        if arrays["xyz_aligned_mm"].shape != aligned.shape:
            raise SampleError(f"Aligned XYZ shape mismatch in {path}")
        if arrays["valid_aligned"].shape != aligned.shape[:2]:
            raise SampleError(f"Aligned valid-mask shape mismatch in {path}")
        for name in ("xyz_depth_mm", "xyz_aligned_mm"):
            if arrays[name].dtype != np.float32:
                raise SampleError(f"Expected float32 {name} in {path}")
        for name in ("valid_depth", "valid_aligned"):
            if arrays[name].dtype != np.bool_:
                raise SampleError(f"Expected bool {name} in {path}")
        for key, actual in (("image2d_shape", raw.shape), ("depth_shape", depth.shape),
                            ("aligned_shape", aligned.shape)):
            if key in metadata and metadata[key] != list(actual):
                raise SampleError(f"Metadata {key} mismatch in {path}")
        return Sample(path, raw, aligned, depth, arrays["xyz_depth_mm"],
                      arrays["valid_depth"], arrays["xyz_aligned_mm"],
                      arrays["valid_aligned"], metadata,
                      _json(path / "calibration.json"), _json(path / "parameters.json"),
                      *(normals.get(name) for name in normal_names), robot_context)
    except (OSError, json.JSONDecodeError, KeyError, ValueError, cv2.error) as exc:
        if isinstance(exc, SampleError):
            raise
        raise SampleError(f"Cannot load sample {path}: {exc}") from exc


def list_samples(root: str | Path) -> list[Path]:
    """List structurally complete v1 directories without unpacking every large NPZ.

    load_sample performs full content validation when the user selects a sample.
    """
    root = Path(root)
    if not root.exists():
        return []
    if not root.is_dir():
        raise SampleError(f"Capture root is not a directory: {root}")
    result = []
    candidates = ([root] if (root / "metadata.json").is_file() else
                  sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name))
    for path in candidates:
        try:
            if (path / "INCOMPLETE").exists() or any(
                not (path / name).is_file() for name in REQUIRED_FILES
            ):
                continue
            metadata = _json(path / "metadata.json")
            if (metadata.get("schema_version") != 1 or metadata.get("sample_id") != path.name
                    or metadata.get("coordinate_unit") != "mm"):
                continue
            if any(not (path / name).is_file() for name in metadata.get("files", [])):
                continue
        except (OSError, ValueError, json.JSONDecodeError, TypeError):
            continue
        result.append(path)
    return result


def masked_aligned_points(sample: Sample, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return XYZ mm [N,3] and row-major flat pixel IDs from an aligned bool mask.

    Invalid 3D pixels are excluded. Use IDs to track points after filtering.
    """
    if not sample.has_depth:
        raise ValueError("纯 2D 图像没有三维点")
    if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.shape != sample.valid_aligned.shape:
        raise ValueError(f"Expected bool aligned mask {sample.valid_aligned.shape}; got "
                         f"{getattr(mask, 'shape', None)}, {getattr(mask, 'dtype', None)}")
    selected = mask & sample.valid_aligned
    return sample.xyz_aligned_mm[selected], np.flatnonzero(selected)
