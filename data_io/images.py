"""Import immutable phone photos and decode an EXIF-oriented BGR pixel grid."""

from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageOps


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
IMAGE_FILTER = "图片 (*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp)"


@dataclass(frozen=True)
class ImageSample:
    path: Path
    aligned_bgr: np.ndarray  # uint8 [H,W,3], EXIF orientation already applied
    metadata: dict

    @property
    def sample_id(self):
        return f"image2d_{self.path.name}"

    @property
    def has_depth(self):
        return False


def load_image(path: str | Path) -> ImageSample:
    path = Path(path)
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError(f"不支持的图片格式：{path.name}；请先将 HEIC/HEIF 转为 JPG/PNG")
    content = path.read_bytes()
    try:
        with Image.open(BytesIO(content)) as original:
            rgb = np.asarray(ImageOps.exif_transpose(original).convert("RGB"))
        bgr = np.ascontiguousarray(rgb[..., ::-1])
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError(f"无法读取图片：{path.name}（{exc}）") from exc
    return ImageSample(path, bgr, {"source_type": "image2d", "source_file": path.name,
                                  "sha256": hashlib.sha256(content).hexdigest(),
                                  "exif_orientation_applied": True,
                                  "image_shape": list(bgr.shape)})


def list_images(root: str | Path) -> list[Path]:
    """List supported files in this folder only; decoding happens on selection."""
    root = Path(root)
    if not root.exists():
        return []
    return sorted((p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
                  key=lambda p: p.name.casefold())


def import_images(paths, destination) -> tuple[list[Path], list[str]]:
    """Validate and copy originals without overwriting. Return successes and per-file errors."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    imported, errors = [], []
    for source in dict.fromkeys(Path(p).resolve() for p in paths):
        target = None
        created = False
        try:
            load_image(source)  # Validate before adding to the library; do not re-encode.
            if source.parent == destination.resolve():
                imported.append(source)
                continue
            target = destination / source.name
            suffix = 1
            while True:
                try:
                    output = target.open("xb")
                    created = True
                    break
                except FileExistsError:
                    target = destination / f"{source.stem}_{suffix:02d}{source.suffix}"
                    suffix += 1
            with output, source.open("rb") as original:
                shutil.copyfileobj(original, output)
            imported.append(target)
        except (OSError, ValueError) as exc:
            if created:
                target.unlink(missing_ok=True)
            errors.append(f"{source.name}: {exc}")
    return imported, errors
