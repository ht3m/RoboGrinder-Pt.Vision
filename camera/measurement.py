"""Lightweight single-shot acquisition; no parameter groups, normals or MRAW."""
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from camera.capture import check


@dataclass
class MeasurementFrame:
    image_bgr: np.ndarray  # original 2D, not necessarily aligned with XYZ
    depth_mm: np.ndarray
    aligned_bgr: np.ndarray
    xyz_mm: np.ndarray  # organized SDK camera coordinates, millimetres
    captured_at: str | None = None

    def validate(self):
        if self.image_bgr.dtype != np.uint8 or self.aligned_bgr.dtype != np.uint8:
            raise ValueError("图像必须为 uint8")
        if self.image_bgr.ndim not in (2, 3) or (self.image_bgr.ndim == 3 and self.image_bgr.shape[-1] != 3):
            raise ValueError("2D 图必须为灰度或 BGR")
        if not np.issubdtype(self.xyz_mm.dtype, np.floating) or not np.issubdtype(self.depth_mm.dtype, np.floating):
            raise ValueError("深度与 XYZ 必须为浮点毫米数据")
        if self.image_bgr.size == 0 or self.depth_mm.ndim != 2 or not self.depth_mm.size:
            raise ValueError("相机返回的图像或深度为空")
        if (self.xyz_mm.ndim != 3 or self.xyz_mm.shape[-1] != 3
                or self.aligned_bgr.shape != self.xyz_mm.shape):
            raise ValueError("对齐纹理与 XYZ 尺寸不匹配")
        return self


def capture_once(index=0):
    """Connect only on request and always disconnect, including failed captures."""
    from mecheye.area_scan_3d_camera import (
        Camera, Frame2DAnd3D, ColorTypeOf2DCamera_Monochrome,
    )
    from mecheye.shared import CoordinateUnit_Millimeter

    infos = Camera.discover_cameras()
    if not 0 <= index < len(infos):
        raise RuntimeError("未发现指定相机；请检查供电、网络，并断开 Viewer 的连接")
    camera = Camera()
    try:
        check(camera.connect(infos[index]), "连接相机")
        # Only the output coordinate unit is set; exposure/filter settings are inherited.
        check(camera.set_point_cloud_unit(CoordinateUnit_Millimeter), "设置毫米单位")
        frame = Frame2DAnd3D()
        started = datetime.now().astimezone().isoformat()
        check(camera.capture_2d_and_3d(frame), "拍摄")
        image = frame.frame_2d()
        mono = image.color_type() == ColorTypeOf2DCamera_Monochrome
        pixels = image.get_gray_scale_image() if mono else image.get_color_image()
        cloud = frame.get_textured_point_cloud()
        return MeasurementFrame(
            pixels.data().copy(), frame.frame_3d().get_depth_map().data().copy(),
            cloud.colors().copy(), cloud.vertices().copy(), captured_at=started,
        ).validate()
    finally:
        camera.disconnect()
