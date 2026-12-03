from copy import deepcopy
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from camera.collection import CollectionDevices
from data_io.robot_context import load_hand_eye, make_robot_context, validate_robot_context
from data_io.samples import load_sample
from tests.unit.test_capture_io import sample
from tests.unit.test_hand_eye import tcp


def calibration():
    transform = np.eye(4)
    transform[:3, 3] = [10, 20, 30]
    return {"path": "test/result.json", "sha256": "test", "tool_name": "tool0", "report": {
        "format": "hand_eye_fixed_point_calibration", "schema_version": 1, "tool_name": "tool0",
        "capture_config": {"robot_ip": "192.168.6.12"},
        "assumptions": {"camera_coordinates_and_unit_verified": False, "euler_mapping_verified_on_controller": False},
        "fit": {"model": "eye_in_hand_single_fixed_point", "position_unit": "mm", "robot_euler_order": "ZYX",
                "camera_unit_assumption": "mm", "T_tcp_from_camera": transform.tolist()}}}


def context():
    pose = tcp()
    pose["tcp"] = dict(x=100., y=200., z=300., a=90., b=0., c=0.)
    return make_robot_context(calibration(), pose, pose, {"max_translation_mm": .5, "max_angle_deg": .2})


class CollectionTests(unittest.TestCase):
    def test_actual_capture_callbacks_before_normals_and_mraw(self):
        from camera.capture import capture
        events = []
        shot = sample()
        status = SimpleNamespace(is_ok=lambda: True)
        def data(value): return SimpleNamespace(data=lambda: value)
        color = SimpleNamespace(color_type=lambda: 1, get_color_image=lambda: data(shot.image2d))
        depth = SimpleNamespace(get_depth_map=lambda: data(shot.depth),
                                get_untextured_point_cloud=lambda: data(shot.xyz_depth))
        def textured():
            events.append("normals")
            return SimpleNamespace(colors=lambda: shot.aligned_bgr, vertices=lambda: shot.xyz_aligned,
                                   normals=lambda: np.ones((2, 2, 4), np.float32))
        frame = SimpleNamespace(frame_2d=lambda: color, frame_3d=lambda: depth,
                                get_textured_point_cloud_with_normals=textured)
        sdk = SimpleNamespace(CameraInfo=lambda: SimpleNamespace(to_string=lambda: "fake camera"),
            CameraIntrinsics=lambda: SimpleNamespace(texture=1, depth=1,
                depth_to_texture=SimpleNamespace(rotation=np.eye(3), translation=np.zeros(3))),
            Frame2DAnd3D=lambda: frame, ColorTypeOf2DCamera_Monochrome=0)
        def expose(_): events.append("exposure"); return status
        def raw(path):
            events.append("mraw")
            Path(path).write_bytes(b"fake raw")
            return status
        camera = SimpleNamespace(set_point_cloud_unit=lambda _: status, get_camera_info=lambda _: status,
                                 get_camera_intrinsics=lambda _: status, capture_2d_and_3d=expose,
                                 save_virtual_device_file=raw)
        with patch.dict(sys.modules, {"mecheye.area_scan_3d_camera": sdk,
                                      "mecheye.shared": SimpleNamespace(CoordinateUnit_Millimeter=1)}), \
             patch("camera.capture.read_parameters", return_value={}), patch("camera.capture.version", return_value="mock"):
            result = capture(camera, before_capture=lambda: events.append("before"), after_capture=lambda: events.append("after"))
            result.mraw_cache.cleanup()
            self.assertEqual(events, ["before", "exposure", "after", "normals", "mraw"])
            events.clear()
            result = capture(camera, export_mraw=False)
            self.assertEqual(events, ["exposure", "normals"])
            self.assertIsNone(result.mraw_cache)
            self.assertNotIn("mraw", result.metadata["capture_extras"])
            self.assertFalse(result.metadata["capture_options"]["export_mraw"])
            self.assertIsNotNone(result.normals_aligned)
            events.clear()
            def reject(): events.append("after"); raise ValueError("motion")
            with self.assertRaises(ValueError): capture(camera, before_capture=lambda: events.append("before"), after_capture=reject)
            self.assertEqual(events, ["before", "exposure", "after"])

    def test_composition_and_snapshot_ownership(self):
        value = context()
        np.testing.assert_allclose(np.array(value["T_base_from_camera"])[:3, 3], [80, 210, 330], atol=1e-9)
        validate_robot_context(value)
        value["T_base_from_camera"][0][3] += 1
        with self.assertRaises(ValueError): validate_robot_context(value)
        before = tcp()
        bundle = calibration()
        made = make_robot_context(bundle, before, before, {"max_translation_mm": .5, "max_angle_deg": .2})
        before["tcp"]["x"] = 0
        bundle["report"]["fit"]["T_tcp_from_camera"][0][3] = 0
        self.assertEqual(made["robot_before"]["tcp"]["x"], 100)
        self.assertEqual(made["T_tcp_from_camera"][0][3], 10)

    def test_motion_tool_and_controller_rejected(self):
        for problem in ("motion", "tool", "controller"):
            before, after = tcp(), tcp()
            if problem == "motion": after["tcp"]["x"] += 2
            if problem == "tool": before["tool_name"] = after["tool_name"] = "tool1"
            if problem == "controller": before["controller_ip"] = after["controller_ip"] = "192.168.6.11"
            with self.assertRaises(ValueError):
                make_robot_context(calibration(), before, after, {"max_translation_mm": .5, "max_angle_deg": .2})

    def test_calibration_load_and_legacy_tool_resolution(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            file = root / "result.json"
            report = calibration()["report"]
            file.write_text(json.dumps(report), encoding="utf-8")
            loaded = load_hand_eye(file)
            self.assertEqual(loaded["tool_name"], "tool0")
            self.assertEqual(loaded["sha256"], hashlib.sha256(file.read_bytes()).hexdigest())
            del report["tool_name"]
            metadata = root / "source" / "metadata.json"
            metadata.parent.mkdir()
            metadata.write_text(json.dumps({"robot": {"tool_name": "tool0"}}), encoding="utf-8")
            report.update(source_folder=str(metadata.parent), source_files=[{
                "path": "metadata.json", "sha256": hashlib.sha256(metadata.read_bytes()).hexdigest()}])
            file.write_text(json.dumps(report), encoding="utf-8")
            self.assertEqual(load_hand_eye(file)["tool_name"], "tool0")
            metadata.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError): load_hand_eye(file)

    def test_saved_context_normals_mraw_and_no_duplicate(self):
        with TemporaryDirectory() as root, TemporaryDirectory() as cache:
            backend = CollectionDevices()
            shot = backend.shot = sample()
            shot.normals_aligned = np.zeros_like(shot.xyz_aligned)
            shot.normals_aligned[..., 2] = 1
            shot.curvature_aligned = np.zeros((2, 2), np.float32)
            shot.robot_context = context()
            shot.mraw_cache = SimpleNamespace(name=cache)
            (Path(cache) / "capture.mraw").write_bytes(b"fake raw data")
            shot.metadata["capture_extras"] = ["mraw", "normals_aligned", "robot_context"]
            with patch("camera.collection.save_capture", side_effect=OSError("disk full")):
                with self.assertRaises(OSError): backend.save(root)
            self.assertFalse(backend.saved)
            folder = backend.save(root)
            loaded = load_sample(folder)
            self.assertEqual(loaded.robot_context, shot.robot_context)
            self.assertTrue((folder / "normals_rgb.png").is_file())
            with self.assertRaises(ValueError): backend.save(root)
            (folder / "robot_context.json").unlink()
            with self.assertRaises(ValueError): load_sample(folder)

    def test_reading_brackets_capture_and_failure_clears_previous(self):
        backend = CollectionDevices()
        backend.camera = object()
        backend.config = {"max_translation_mm": .5, "max_angle_deg": .2, "export_mraw": False}
        backend.calibration = calibration()
        events = []
        poses = [tcp(), tcp()]
        def read():
            events.append("tcp")
            return poses.pop(0)
        backend.robot = SimpleNamespace(read=read)
        def acquire(camera, before_capture, after_capture, export_mraw):
            self.assertFalse(export_mraw)
            before_capture()
            events.append("exposure")
            after_capture()
            return sample()
        with patch("camera.collection.capture", acquire):
            preview = backend.capture()
        self.assertEqual(events, ["tcp", "exposure", "tcp"])
        self.assertIsNotNone(preview["robot_context"])
        with patch("camera.collection.capture", side_effect=RuntimeError("camera failed")):
            with self.assertRaises(RuntimeError): backend.capture()
        self.assertIsNone(backend.shot)

    def test_robot_close_failure_still_disconnects_camera(self):
        backend = CollectionDevices()
        events = []
        def fail(): raise RuntimeError("disconnect")
        backend.robot = SimpleNamespace(close=fail)
        backend.camera = SimpleNamespace(disconnect=lambda: events.append("camera closed"))
        with self.assertRaises(RuntimeError): backend.close()
        self.assertEqual(events, ["camera closed"])
        self.assertIsNone(backend.camera)


if __name__ == "__main__": unittest.main()
