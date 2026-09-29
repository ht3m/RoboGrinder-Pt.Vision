"""Manual point/box SAM2 segmentation on SDK-aligned BGR images.

Prompt coordinates are (u, v) pixels of aligned_bgr, not raw 2d.png.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from ui.views import display_rgb


@dataclass(frozen=True)
class Sam2Result:
    masks: np.ndarray  # bool [C, H, W], same pixel grid as aligned_bgr
    scores: np.ndarray  # float [C], predicted SAM2 quality


@dataclass(frozen=True)
class Sam2Model:
    name: str
    checkpoint: Path
    config: str  # Hydra package-relative name, e.g. configs/sam2.1/sam2.1_hiera_s.yaml


def scan_sam2_models(folder: str | Path) -> list[Sam2Model]:
    """Find local checkpoint/config pairs in an official SAM2 repository."""
    root = Path(folder)
    configs = root / "sam2"
    if not (root / "checkpoints").is_dir() or not configs.is_dir():
        return []
    suffix = {"tiny": "t", "small": "s", "base_plus": "b+", "large": "l"}
    found = []
    for checkpoint in sorted((root / "checkpoints").glob("*.pt")):
        stem = checkpoint.stem
        for long_name, short_name in suffix.items():
            if stem.endswith("_" + long_name):
                config_stem = stem[: -len(long_name)] + short_name
                break
        else:
            config_stem = stem
        matches = sorted(configs.glob(f"configs/**/{config_stem}.yaml"))
        if not matches:
            matches = sorted(configs.glob(f"{config_stem}.yaml"))
        if matches:
            found.append(Sam2Model(stem, checkpoint, matches[0].relative_to(configs).as_posix()))
    return found


def create_predictor(checkpoint: str, config: str, device: str | None = None):
    """Load SAM2 only when the route is run; config is a SAM2/Hydra config name."""
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(f"SAM2 checkpoint 不存在：{checkpoint}")
    if not config.strip():
        raise ValueError("SAM2 config 不能为空")
    try:
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except ImportError as exc:
        raise RuntimeError("缺少 torch/SAM2。请按 README 的 SAM2 可选安装说明配置环境。") from exc
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return SAM2ImagePredictor(build_sam2(config, checkpoint, device=device))


def run_sam2(
    aligned_bgr: np.ndarray,
    foreground: Sequence[tuple[int, int]] = (),
    background: Sequence[tuple[int, int]] = (),
    box: tuple[int, int, int, int] | None = None,
    *,
    predictor=None,
    checkpoint: str = "",
    config: str = "",
    device: str | None = None,
) -> Sam2Result:
    """Predict candidate masks. Inject predictor in tests or repeated experiments."""
    rgb = display_rgb(aligned_bgr)
    height, width = rgb.shape[:2]
    points = list(foreground) + list(background)
    if not points and box is None:
        raise ValueError("至少提供一个正点、负点或框")
    for u, v in points:
        if not (0 <= u < width and 0 <= v < height):
            raise ValueError(f"点 ({u}, {v}) 超出对齐图尺寸 {width}×{height}")
    if box is not None:
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 < width and 0 <= y0 < y1 < height):
            raise ValueError(f"框 {box} 超出对齐图尺寸或面积为零")
    coords = np.asarray(points, dtype=np.float32).reshape(-1, 2) if points else None
    labels = np.asarray([1] * len(foreground) + [0] * len(background), dtype=np.int32) if points else None
    box_array = np.asarray(box, dtype=np.float32) if box is not None else None
    if predictor is None:
        predictor = create_predictor(checkpoint, config, device)
        import torch
        with torch.inference_mode():
            predictor.set_image(rgb)
            masks, scores, _ = predictor.predict(point_coords=coords, point_labels=labels,
                                                   box=box_array, multimask_output=True)
    else:
        predictor.set_image(rgb)
        masks, scores, _ = predictor.predict(point_coords=coords, point_labels=labels,
                                               box=box_array, multimask_output=True)
    masks = np.asarray(masks)
    scores = np.asarray(scores).reshape(-1)
    if masks.ndim == 2:
        masks = masks[None]
    if masks.ndim != 3 or masks.shape[1:] != (height, width) or masks.shape[0] != len(scores):
        raise ValueError(f"SAM2 返回的 mask/score 尺寸不匹配：{masks.shape}, {scores.shape}")
    return Sam2Result(masks=masks > 0, scores=scores.astype(np.float32))
