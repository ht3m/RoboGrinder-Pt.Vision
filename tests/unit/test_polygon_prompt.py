import unittest

import cv2
import numpy as np

from pipelines.polygon_prompt import polygon_prompt


class PolygonPromptTests(unittest.TestCase):
    def test_rotated_box_background_clearance_and_repeatability(self):
        vertices = [(50, 10), (90, 50), (50, 90), (10, 50)]
        result = polygon_prompt(vertices, (101, 101), negative_count=24, margin_px=6)
        self.assertEqual(result.box, (10, 10, 90, 90))
        self.assertEqual(len(set(result.negative)), 24)
        contour = np.array(vertices, np.int32)
        for u, v in result.negative:
            self.assertTrue(10 <= u <= 90 and 10 <= v <= 90)
            self.assertLessEqual(cv2.pointPolygonTest(contour, (u, v), True), -6)
        self.assertEqual(result, polygon_prompt(vertices, (101, 101), negative_count=24, margin_px=6))
        # All four corner regions should be represented.
        self.assertEqual({(u < 50, v < 50) for u, v in result.negative},
                         {(False, False), (False, True), (True, False), (True, True)})

    def test_concave_polygon_and_manual_foreground_clearance(self):
        vertices = [(0, 0), (60, 0), (60, 20), (20, 20), (20, 60), (0, 60)]
        result = polygon_prompt(vertices, (61, 61), negative_count=16, margin_px=3,
                                positive_points=[(45, 45)])
        for u, v in result.negative:
            self.assertGreater(u, 20)
            self.assertGreater(v, 20)
            self.assertGreater((u-45)**2+(v-45)**2, 9)

    def test_disabled_full_rectangle_and_no_available_background(self):
        triangle = [(0, 0), (20, 0), (0, 20)]
        self.assertEqual(polygon_prompt(triangle, (21, 21), negative_count=0).negative, [])
        self.assertEqual(polygon_prompt(triangle, (21, 21), margin_px=100).negative, [])
        self.assertEqual(polygon_prompt([(0, 0), (20, 0), (20, 20), (0, 20)],
                                        (21, 21), margin_px=0).negative, [])

    def test_invalid_polygons(self):
        for vertices in ([(0, 0), (10, 10)], [(0, 0), (10, 10), (20, 20)],
                         [(0, 0), (20, 20), (0, 20), (20, 0)],
                         [(0, 0), (20, 0), (10, 0), (20, 20), (0, 20)],
                         [(0, 0), (20, 0), (20, 20), (0, 0)],
                         [(-1, 0), (20, 0), (20, 20)]):
            with self.subTest(vertices=vertices), self.assertRaises(ValueError):
                polygon_prompt(vertices, (30, 30))

    def test_small_regions_never_duplicate_points_or_use_boundary(self):
        result = polygon_prompt([(0, 0), (2, 0), (0, 2)], (3, 3), negative_count=128, margin_px=0)
        self.assertGreater(len(result.negative), 0)
        self.assertLess(len(result.negative), 128)
        self.assertEqual(len(set(result.negative)), len(result.negative))


if __name__ == "__main__":
    unittest.main()
