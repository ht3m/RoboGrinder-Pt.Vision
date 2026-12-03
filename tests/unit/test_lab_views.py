"""Preview transforms run without Qt, GPU, camera, or saved captures."""
from types import SimpleNamespace
import unittest

import numpy as np

from ui.views import (blend_mask_rgb, depth_jet_rgb, display_cloud,
                       display_rgb, display_to_pixel, masked_cloud_colors)


class LabViewTests(unittest.TestCase):
    def test_normal_map_directions_invalid_and_no_mutation(self):
        from ui.views import normals_rgb
        normals = np.array([[[2, 0, 0], [0, -3, 0], [0, 0, 0], [np.nan, 0, 1]]], np.float32)
        original = normals.copy()
        rgb = normals_rgb(normals, np.ones((1, 4), bool))
        np.testing.assert_array_equal(rgb, [[[255, 127, 127], [127, 0, 127], [0, 0, 0], [0, 0, 0]]])
        np.testing.assert_array_equal(normals, original)

    def test_bgr_and_gray_become_rgb(self):
        bgr = np.array([[[3, 2, 1]]], dtype=np.uint8)
        np.testing.assert_array_equal(display_rgb(bgr), [[[1, 2, 3]]])
        np.testing.assert_array_equal(display_rgb(np.array([[7]], dtype=np.uint8)),
                                      [[[7, 7, 7]]])

    def test_depth_jet_ignores_invalid_pixels(self):
        depth = np.array([[100, 200], [np.nan, 0]], dtype=np.float32)
        valid = np.array([[True, True], [True, False]])
        rgb = depth_jet_rgb(depth, valid)
        self.assertEqual(rgb.shape, (2, 2, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        np.testing.assert_array_equal(rgb[1, 0], [0, 0, 0])
        np.testing.assert_array_equal(rgb[1, 1], [0, 0, 0])
        self.assertFalse(np.array_equal(rgb[0, 0], rgb[0, 1]))

    def test_cloud_thinning_retains_original_pixel_ids(self):
        xyz = np.arange(30, dtype=np.float32).reshape(2, 5, 3)
        bgr = np.tile(np.array([1, 2, 3], dtype=np.uint8), (2, 5, 1))
        valid = np.array([[False, True, True, False, True],
                          [True, False, True, True, False]])
        sample = SimpleNamespace(xyz_aligned_mm=xyz, aligned_bgr=bgr,
                                 valid_aligned=valid)
        points, rgb, ids = display_cloud(sample, max_points=3)
        np.testing.assert_array_equal(ids, [1, 4, 8])
        np.testing.assert_array_equal(points, xyz.reshape(-1, 3)[ids])
        np.testing.assert_array_equal(rgb, np.tile([3, 2, 1], (3, 1)))
        all_points, _, all_ids = display_cloud(sample, max_points=20)
        self.assertEqual(len(all_points), int(valid.sum()))
        np.testing.assert_array_equal(all_ids, [1, 2, 4, 5, 7, 8])
        with self.assertRaises(ValueError):
            display_cloud(sample, max_points=0)

    def test_click_maps_through_letterbox_to_original_pixel(self):
        # 400x200 image fitted in a 600x500 widget: shown at 600x300,
        # with 100-pixel black margins at top/bottom.
        self.assertIsNone(display_to_pixel(300, 50, (600, 500), (600, 300), (400, 200)))
        self.assertEqual(display_to_pixel(0, 100, (600, 500), (600, 300), (400, 200)), (0, 0))
        self.assertEqual(display_to_pixel(599, 399, (600, 500), (600, 300), (400, 200)), (399, 199))
        self.assertEqual(display_to_pixel(300, 250, (600, 500), (600, 300), (400, 200)), (200, 100))

    def test_mask_overlay_and_cloud_highlight_use_original_ids(self):
        image = np.zeros((2, 3, 3), dtype=np.uint8)
        mask = np.array([[False, True, False], [False, False, True]])
        overlay = blend_mask_rgb(image, mask, alpha=1.0)
        np.testing.assert_array_equal(overlay[0, 1], [0, 255, 255])
        np.testing.assert_array_equal(overlay[0, 0], [0, 0, 0])
        colors = np.full((3, 3), 100, dtype=np.uint8)
        highlighted = masked_cloud_colors(colors, np.array([0, 2, 5]), mask)
        np.testing.assert_array_equal(highlighted[0], [30, 30, 30])
        np.testing.assert_array_equal(highlighted[2], [255, 60, 20])


if __name__ == "__main__":
    unittest.main()
