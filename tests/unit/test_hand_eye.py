from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from camera.hand_eye import HandEyeDevices, capture_pair, check_pair
from data_io.hand_eye import create_session, list_frames, save_frame


def config():
    return dict(camera_ip="", robot_ip="192.168.6.12", sdk_dir="fake_sdk",
                board_model="BDB-5", mounting_mode="eye_to_hand",
                max_translation_mm=0.5, max_angle_deg=0.2)


def tcp():
    return dict(read_at_utc="2026-11-05T06:00:00+00:00", controller_ip="192.168.6.12",
                coordinate_frame="robot_base", position_unit="mm", orientation_unit="degree",
                orientation_convention="EFORT native A/B/C", tool_name="tool0", user_frame_name="wobj0",
                tcp=dict(x=100., y=200., z=300., a=10., b=20., c=30.))


def frame():
    return capture_pair(lambda: (np.full((12, 16, 3), (30, 80, 200), np.uint8), (10., 20., 700.)),
                        tcp, config())


class HandEyeTests(unittest.TestCase):
    def test_snapshot_owns_image_config_and_robot_data(self):
        image = np.zeros((4, 5, 3), np.uint8)
        settings, pose = config(), tcp()
        result = capture_pair(lambda: (image, (1., 2., 3.)), lambda: pose, settings)
        image[:] = 255
        settings["board_model"] = "BDB-7"
        pose["tcp"]["x"] = 900
        self.assertFalse(result.image_bgr.any())
        self.assertEqual(result.config["board_model"], "BDB-5")
        self.assertEqual(result.tcp_before["tcp"]["x"], 100)
        self.assertNotEqual(frame().frame_id, result.frame_id)

    def test_bad_pair_rejected(self):
        for change in ("movement", "angle", "tool", "nonfinite", "unit"):
            with self.subTest(change=change):
                after = tcp()
                if change == "movement": after["tcp"]["x"] += 0.6
                if change == "angle": after["tcp"]["a"] += 0.3
                if change == "tool": after["tool_name"] = "tool1"
                if change == "nonfinite": after["tcp"]["z"] = float("nan")
                if change == "unit": after["position_unit"] = "m"
                with self.assertRaises(ValueError):
                    check_pair(tcp(), after, config())

    def test_native_angle_wrap(self):
        before, after = tcp(), tcp()
        before["tcp"]["a"], after["tcp"]["a"] = 179.95, -179.95
        self.assertAlmostEqual(check_pair(before, after, config())["max_native_abc_delta_deg"], 0.1)

    def test_recognition_failure_yields_no_frame(self):
        def failure(): raise RuntimeError("board missing")
        with self.assertRaisesRegex(RuntimeError, "board missing"):
            capture_pair(failure, tcp, config())

    def test_disconnect_camera_even_if_robot_close_fails(self):
        from unittest.mock import Mock
        devices = HandEyeDevices()
        robot, camera = Mock(), Mock()
        robot.close.side_effect = RuntimeError("disconnect error")
        devices.robot, devices.camera = robot, camera
        with self.assertRaises(RuntimeError):
            devices.close()
        camera.disconnect.assert_called_once()
        self.assertIsNone(devices.camera)
        self.assertIsNone(devices.robot)

    def test_save_roundtrip_duplicate_and_new_frame(self):
        with tempfile.TemporaryDirectory() as folder:
            session = create_session(config(), folder)
            first = frame()
            target = save_frame(session, first)
            meta = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["robot"]["tcp"]["x"], 100)
            self.assertEqual(meta["board"]["xyz"], [10, 20, 700])
            self.assertIsNone(meta["board"]["unit"])
            decoded = cv2.imdecode(np.fromfile(target / "recognition.png", np.uint8), cv2.IMREAD_COLOR)
            np.testing.assert_array_equal(decoded, first.image_bgr)
            with self.assertRaises(FileExistsError):
                save_frame(session, first)
            save_frame(session, frame())
            self.assertEqual(len(list_frames(session)), 2)

    def test_failed_save_not_counted_and_can_retry(self):
        with tempfile.TemporaryDirectory() as folder:
            session = create_session(config(), folder)
            first = frame()
            with patch("data_io.hand_eye.cv2.imencode", return_value=(False, None)):
                with self.assertRaises(OSError):
                    save_frame(session, first)
            self.assertEqual(list_frames(session), [])
            self.assertEqual(len(list(session.glob(".pending_*/INCOMPLETE"))), 1)
            save_frame(session, first)
            self.assertEqual(len(list_frames(session)), 1)

    def test_wrong_session_and_bad_id_rejected_before_writes(self):
        with tempfile.TemporaryDirectory() as folder:
            session = create_session(config(), folder)
            first = frame()
            first.config["board_model"] = "BDB-7"
            with self.assertRaises(ValueError): save_frame(session, first)
            first = frame()
            first.frame_id = "../escape"
            with self.assertRaises(ValueError): save_frame(session, first)
            self.assertEqual(len(list(session.iterdir())), 1)
