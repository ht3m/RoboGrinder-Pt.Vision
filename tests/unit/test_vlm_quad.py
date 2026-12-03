"""Four-corner parsing on the original image grid; no API calls."""
import unittest

from pipelines.vlm import PROMPT_TEMPLATES, build_prompt, parse_targets


class VlmQuadTests(unittest.TestCase):
    def test_template_and_normalized_coordinates_preserve_order(self):
        self.assertIn('"quad"', build_prompt(PROMPT_TEMPLATES["quad"], "右侧坡口"))
        vertices = [[500, 100], [900, 500], [500, 900], [100, 500]]
        targets = parse_targets({"coordinate_system": "normalized_1000", "objects": [
            {"label": "坡口", "quad": vertices}]}, 321, 241)
        self.assertEqual(targets, [{"label": "坡口", "kind": "quad",
                                   "coordinates": ((160, 24), (288, 120), (160, 216), (32, 120))}])

    def test_multiple_targets_and_coordinate_conventions(self):
        targets = parse_targets({"coordinate_system": "pixel", "objects": [
            {"label": "a", "quad": [[5, 0], [10, 5], [5, 10], [0, 5]]},
            {"label": "b", "coordinate_system": "normalized", "quad": [[0.5, 0], [1, 0.5], [0.5, 1], [0, 0.5]]}]}, 11, 11)
        self.assertEqual(targets[0]["coordinates"], targets[1]["coordinates"])
        self.assertEqual(len(targets), 2)
        self.assertEqual(parse_targets('{"objects":[]}', 11, 11), [])

    def test_invalid_geometry_or_coordinate_values(self):
        cases = [
            [[0, 0], [10, 0], [10, 10]],
            [0, 0, 10, 0, 10, 10, 0, 10],
            [[0, 0], [10, 10], [0, 10], [10, 0]],
            [[0, 0], [10, 0], [10, 10], [0, 0]],
            [[0, 0], [3, 3], [6, 6], [9, 9]],
            [[-1, 0], [10, 0], [10, 10], [0, 10]],
            [[0, 0], [11, 0], [10, 10], [0, 10]],
            [[False, 0], [10, 0], [10, 10], [0, 10]],
            [[float('nan'), 0], [10, 0], [10, 10], [0, 10]],
        ]
        for vertices in cases:
            with self.subTest(vertices=vertices), self.assertRaises(ValueError):
                parse_targets({"coordinate_system": "pixel", "quad": vertices}, 11, 11)

    def test_conflicting_fields_and_normalized_out_of_range(self):
        quad = [[0, 0], [1, 0], [1, 1], [0, 1]]
        with self.assertRaises(ValueError):
            parse_targets({"quad": quad, "point": [0, 0]}, 101, 101)
        with self.assertRaises(ValueError):
            parse_targets({"coordinate_system": "normalized", "quad": [[0, 0], [1.1, 0], [1, 1], [0, 1]]}, 101, 101)

    def test_rounding_collapse_rejected(self):
        with self.assertRaises(ValueError):
            parse_targets({"coordinate_system": "normalized_1000",
                           "quad": [[0, 0], [1, 0], [1, 1], [0, 1]]}, 11, 11)


if __name__ == "__main__":
    unittest.main()
