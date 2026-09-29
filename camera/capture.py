"""Mech-Eye acquisition + versioned offline sample files. See docs/DATA_FORMAT.md.

No GUI/model dependencies. Offline readers only need NumPy, OpenCV and JSON.
"""
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
import json
import time

import cv2
import numpy as np


def check(status, action):
    if not status.is_ok():
        raise RuntimeError(f"{action} (SDK {status.error_code}): {status.error_description}")


def plain(value):
    """Serialize SDK structs through their public properties, never SWIG pointers."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if hasattr(value, "to_string"):
        return value.to_string()
    fields = {name: plain(getattr(value, name))
              for name, prop in vars(type(value)).items()
              if isinstance(prop, property) and name != "thisown" and name != "data"}
    if fields:
        return fields
    if hasattr(value, "__len__") and hasattr(value, "__getitem__"):
        return [plain(value[i]) for i in range(len(value))]
    raise TypeError(f"Cannot serialize SDK type {type(value).__name__}")


def read_parameters(camera):
    from mecheye.shared import Parameter

    group = camera.current_user_set()
    status, name = group.get_name()
    check(status, "读取参数组")
    status, names = group.get_available_parameter_names()
    check(status, "枚举参数")
    readers = {getattr(Parameter, key): method for key, method in (
        ("_Int", "int"), ("_Float", "float"), ("_Bool", "bool"),
        ("_Enum", "enum"), ("_Roi", "roi"), ("_Range", "range"),
        ("_FloatArray", "float_array"), ("_RoiArray", "roi_array"),
        ("_ProfileRoi", "profile_roi"))}
    values = {}
    for key in names:
        try:
            parameter = group.get_parameter(key)
            kind = readers[parameter.type()]
            if not parameter.is_readable():
                values[key] = {"type": kind, "unavailable": "not readable"}
                continue
            status, value = getattr(group, f"get_{kind}_value")(key)
            check(status, key)
            values[key] = {"type": kind, "value": plain(value)}
            if kind == "enum":
                status, label = group.get_enum_value_string(key)
                check(status, key)
                values[key]["label"] = label
        except (RuntimeError, TypeError, AttributeError, KeyError) as exc:
            values[key] = {"unavailable": str(exc)}
    return {"user_set": name, "values": values}


@dataclass
class Capture:
    frame: object  # keep SDK frame alive for PLY export / preview
    image2d: np.ndarray
    depth: np.ndarray
    xyz_depth: np.ndarray
    aligned_bgr: np.ndarray
    xyz_aligned: np.ndarray
    metadata: dict
    calibration: dict
    parameters: dict


def capture(camera):
    from mecheye.area_scan_3d_camera import (
        CameraInfo, CameraIntrinsics, ColorTypeOf2DCamera_Monochrome, Frame2DAnd3D,
    )
    from mecheye.shared import CoordinateUnit_Millimeter

    # Unit is explicit; never inherit a previous application's point-cloud unit.
    check(camera.set_point_cloud_unit(CoordinateUnit_Millimeter), "设置毫米单位")
    info, intrinsics = CameraInfo(), CameraIntrinsics()
    check(camera.get_camera_info(info), "读取相机信息")
    check(camera.get_camera_intrinsics(intrinsics), "读取标定")
    parameters = read_parameters(camera)  # snapshot before capture, not on Enter
    started = datetime.now().astimezone()
    tick = time.perf_counter()
    frame = Frame2DAnd3D()
    check(camera.capture_2d_and_3d(frame), "拍照")
    elapsed = time.perf_counter() - tick
    image_frame = frame.frame_2d()
    mono = image_frame.color_type() == ColorTypeOf2DCamera_Monochrome
    image = (image_frame.get_gray_scale_image() if mono else image_frame.get_color_image()).data().copy()
    depth = frame.frame_3d().get_depth_map().data().copy().astype(np.float32)
    xyz = frame.frame_3d().get_untextured_point_cloud().data().copy()
    textured = frame.get_textured_point_cloud()
    aligned = textured.colors().copy()
    xyz_aligned = textured.vertices().copy()
    if image.size == 0 or depth.ndim != 2 or xyz.shape != (*depth.shape, 3):
        raise ValueError("原始深度与 XYZ 数据为空或尺寸不匹配")
    if aligned.ndim != 3 or aligned.shape != xyz_aligned.shape or aligned.shape[2] != 3:
        raise ValueError("SDK 对齐纹理与 XYZ 数据为空或尺寸不匹配")
    calibration = {
        "texture": plain(intrinsics.texture), "depth": plain(intrinsics.depth),
        "depth_to_texture": {
            "rotation": [[float(intrinsics.depth_to_texture.rotation[i][j]) for j in range(3)] for i in range(3)],
            "translation_mm": [float(intrinsics.depth_to_texture.translation[i]) for i in range(3)],
        },
    }
    return Capture(frame, image, depth, xyz, aligned, xyz_aligned, {
        "schema_version": 1,
        "captured_at": started.isoformat(timespec="seconds"),
        "capture_finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "timestamp_source": "host clock; captured_at is start of SDK capture call",
        "capture_duration_s": elapsed,
        "camera": plain(info),
        "versions": {name: version(name) for name in ("MechEyeAPI", "numpy", "opencv-python")},
        "coordinate_unit": "mm", "coordinate_frame": "SDK camera reference frame",
        "image2d_channels": "gray" if mono else "BGR when loaded with OpenCV",
        "depth_shape": list(depth.shape), "image2d_shape": list(image.shape),
        "aligned_shape": list(aligned.shape),
        "alignment": "aligned_bgr.png[v,u] corresponds to xyz_aligned_mm[v,u]; SDK textured point cloud grid",
        "raw_color_alignment": "Do not assume 2d.png is pixel-aligned with either XYZ array",
    }, calibration, parameters)


def valid_xyz(xyz):
    return np.isfinite(xyz).all(axis=-1) & (xyz[..., 2] > 0)


def reserve_folder(root, captured_at):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    base = datetime.fromisoformat(captured_at).strftime("%Y%m%d_%H%M%S")
    for index in range(10000):
        path = root / (base if index == 0 else f"{base}_{index:02d}")
        try:
            path.mkdir()
            return path
        except FileExistsError:
            continue
    raise FileExistsError(f"Too many captures with ID {base}")


def save_capture(shot, output, previews=None):
    """Save an immutable sample. INCOMPLETE remains if any write fails."""
    from mecheye.shared import FileFormat_PLY

    folder = reserve_folder(output, shot.metadata["captured_at"])
    marker = folder / "INCOMPLETE"
    marker.write_text("Save did not finish. Do not use as a complete sample.", encoding="utf-8")
    images = {"2d.png": shot.image2d, "depth_mm.tiff": shot.depth,
              "aligned_bgr.png": shot.aligned_bgr, **(previews or {})}
    for name, array in images.items():
        ok, encoded = cv2.imencode(Path(name).suffix, array)
        if not ok:
            raise OSError(f"Image encoding failed: {name}")
        encoded.tofile(folder / name)  # handles non-ASCII Windows paths
    np.savez_compressed(folder / "geometry.npz",
                        xyz_depth_mm=shot.xyz_depth,
                        valid_depth=valid_xyz(shot.xyz_depth),
                        xyz_aligned_mm=shot.xyz_aligned,
                        valid_aligned=valid_xyz(shot.xyz_aligned))
    check(shot.frame.frame_3d().save_untextured_point_cloud(FileFormat_PLY, str(folder / "cloud.ply")), "保存点云")
    check(shot.frame.save_textured_point_cloud(FileFormat_PLY, str(folder / "cloud_textured.ply")), "保存纹理点云")
    metadata = {**shot.metadata, "sample_id": folder.name,
                "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "files": sorted([*images, "geometry.npz", "cloud.ply", "cloud_textured.ply",
                                 "calibration.json", "parameters.json"])}
    for name, data in (("calibration.json", shot.calibration), ("parameters.json", shot.parameters),
                       ("metadata.json", metadata)):
        (folder / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    marker.unlink()
    return folder
