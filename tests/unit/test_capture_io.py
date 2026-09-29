"""Offline regression checks for saved data consumed by future pipelines."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from camera.capture import Capture, save_capture, reserve_folder


class FakeFrame:
    def frame_3d(self):
        return self

    def save_untextured_point_cloud(self, fmt, path):
        Path(path).write_text("test placeholder", encoding="utf-8")
        return SimpleNamespace(is_ok=lambda: True)

    save_textured_point_cloud = save_untextured_point_cloud


def sample():
    xyz = np.array([[[1, 2, 3], [np.nan, np.nan, np.nan]],
                    [[0, 0, 0], [4, 5, 6]]], dtype=np.float32)
    image = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    return Capture(FakeFrame(), image, xyz[..., 2], xyz, image.copy(), xyz.copy(),
                   {"schema_version": 1, "captured_at": "2026-09-22T18:00:01+08:00"}, {}, {})


class SaveTests(unittest.TestCase):
    def test_roundtrip_and_mask_indices(self):
        with TemporaryDirectory() as temp:
            shot = sample()
            folder = save_capture(shot, Path(temp) / "中文路径")
            self.assertEqual(folder.name, "20260922_180001")
            self.assertFalse((folder / "INCOMPLETE").exists())
            with np.load(folder / "geometry.npz", allow_pickle=False) as data:
                np.testing.assert_equal(data["xyz_aligned_mm"], shot.xyz_aligned)
                np.testing.assert_array_equal(data["valid_aligned"], [[True, False], [False, True]])
                mask = np.array([[False, True], [False, True]])
                np.testing.assert_array_equal(data["xyz_aligned_mm"][mask & data["valid_aligned"]], [[4, 5, 6]])
            image = cv2.imdecode(np.fromfile(folder / "aligned_bgr.png", np.uint8), cv2.IMREAD_COLOR)
            np.testing.assert_array_equal(image, shot.aligned_bgr)
            meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
            self.assertIn("saved_at", meta)

    def test_same_second_never_overwrites(self):
        with TemporaryDirectory() as temp:
            timestamp = sample().metadata["captured_at"]
            a, b = reserve_folder(temp, timestamp), reserve_folder(temp, timestamp)
            self.assertEqual(a.name, "20260922_180001")
            self.assertEqual(b.name, "20260922_180001_01")

    def test_failed_save_stays_marked_incomplete(self):
        with TemporaryDirectory() as temp:
            shot = sample()
            def fail(*args):
                raise OSError("disk full")
            shot.frame.save_textured_point_cloud = fail
            with self.assertRaises(OSError):
                save_capture(shot, temp)
            folder = next(Path(temp).iterdir())
            self.assertTrue((folder / "INCOMPLETE").exists())
            self.assertFalse((folder / "metadata.json").exists())


if __name__ == "__main__":
    unittest.main()
