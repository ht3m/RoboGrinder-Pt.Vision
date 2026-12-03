import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from camera.measurement import capture_once
from pipelines.point_distance import point_distance


class PointDistanceTests(unittest.TestCase):
    def test_original_indices_and_3d_distance(self):
        xyz = np.array([[[np.nan, 0, 0], [1, 2, 100]],
                        [[4, 6, 112], [0, 0, 0]]], dtype=np.float32)
        pair, distance = point_distance(xyz, 1, 2)
        np.testing.assert_array_equal(pair, [[1, 2, 100], [4, 6, 112]])
        self.assertEqual(distance, 13)
        for ids in ((-1, 2), (1, 4), (0, 1), (1, 3)):
            with self.assertRaises(ValueError):
                point_distance(xyz, *ids)

    def test_rigid_transform_preserves_length(self):
        xyz = np.array([[[0., 0., 100.], [100., 0., 100.]]])
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        moved = xyz @ rotation.T + [51, -24, 300]
        self.assertAlmostEqual(point_distance(moved, 0, 1)[1], 100)

    def test_capture_disconnects_and_does_not_set_parameters(self):
        api, shared = ModuleType("mecheye.area_scan_3d_camera"), ModuleType("mecheye.shared")
        ok = SimpleNamespace(is_ok=lambda: True)
        camera = MagicMock()
        camera.connect.return_value = camera.set_point_cloud_unit.return_value = ok
        camera.capture_2d_and_3d.return_value = ok
        api.Camera = MagicMock(return_value=camera)
        api.Camera.discover_cameras.return_value = [object()]
        api.ColorTypeOf2DCamera_Monochrome = 0
        shared.CoordinateUnit_Millimeter = 1
        frame = MagicMock()
        api.Frame2DAnd3D = lambda: frame
        frame.frame_2d().color_type.return_value = 1
        rgb = np.zeros((2, 3, 3), np.uint8)
        xyz = np.ones((2, 3, 3), np.float32)
        frame.frame_2d().get_color_image().data.return_value = rgb
        frame.frame_3d().get_depth_map().data.return_value = xyz[..., 2]
        frame.get_textured_point_cloud().colors.return_value = rgb
        frame.get_textured_point_cloud().vertices.return_value = xyz
        with patch.dict(sys.modules, {api.__name__: api, shared.__name__: shared}):
            shot = capture_once()
            self.assertFalse(np.shares_memory(shot.xyz_mm, xyz))
            camera.disconnect.assert_called_once()
            self.assertEqual([c[0] for c in camera.method_calls],
                             ["connect", "set_point_cloud_unit", "capture_2d_and_3d", "disconnect"])
            camera.reset_mock()
            camera.capture_2d_and_3d.side_effect = RuntimeError("capture failed")
            with self.assertRaisesRegex(RuntimeError, "capture failed"):
                capture_once()
            camera.disconnect.assert_called_once()


if __name__ == "__main__":
    unittest.main()
