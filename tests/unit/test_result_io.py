import json
from datetime import datetime
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from data_io.results import compare_results, load_result, save_result, save_vlm_result


class ResultIoTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.sample = SimpleNamespace(
            sample_id="sample_a",
            valid_aligned=np.array([[True, True, False], [True, True, True]], dtype=bool),
        )
        self.now = datetime(2026, 9, 23, 12, 34, 56)

    def tearDown(self):
        self.temp.cleanup()

    def test_saves_mask_metadata_overlay_and_strips_credentials(self):
        mask = np.array([[True, False, True], [False, True, False]], dtype=bool)
        image = np.zeros((2, 3, 3), dtype=np.uint8)
        out = save_result(self.root, self.sample, "vlm_sam2", mask,
                          parameters={"box": [0, 0, 2, 1], "api_key": "DO_NOT_WRITE"},
                          prompt="the object", models={"vlm": {
                              "endpoint": "https://user:pass@example.test/v1?api_key=DO_NOT_WRITE",
                              "model": "vision"}}, aligned_bgr=image, now=self.now)
        meta, decoded = load_result(out)
        self.assertTrue(np.array_equal(mask, decoded))
        self.assertEqual(meta["metrics"]["mask_pixels"], 3)
        self.assertEqual(meta["metrics"]["valid_3d_points"], 2)
        self.assertEqual(meta["metrics"]["valid_depth_coverage"], 2 / 3)
        self.assertTrue((out / "overlay.png").is_file())
        self.assertEqual(set(p.name for p in out.iterdir()), {"mask.png", "overlay.png", "metadata.json"})
        serialized = (out / "metadata.json").read_text(encoding="utf-8")
        self.assertNotIn("DO_NOT_WRITE", serialized)
        self.assertNotIn("user:pass", serialized)
        self.assertNotIn("api_key", serialized)
        self.assertEqual(meta["models"]["vlm"]["endpoint"], "https://example.test/v1")

    def test_vlm_only_save_preserves_text_prompt_and_no_key(self):
        report = {"request": {"prompt": "描述图片", "api_key": "DO_NOT_WRITE",
                              "endpoint": "https://host/v1?key=DO_NOT_WRITE"},
                  "response": {"text": "一个纸箱"}, "targets_pixel": []}
        out = save_vlm_result(self.root, self.sample, report, now=self.now)
        second = save_vlm_result(self.root, self.sample, report, now=self.now)
        self.assertNotEqual(out, second)
        self.assertEqual((out / "reply.txt").read_text(encoding="utf-8"), "一个纸箱")
        text = (out / "vlm.json").read_text(encoding="utf-8")
        self.assertNotIn("DO_NOT_WRITE", text)
        self.assertIn("描述图片", text)
        self.assertFalse((out / "mask.png").exists())

    def test_collision_suffix_and_iou_point_delta(self):
        first_mask = np.array([[True, True, False], [False, False, False]], dtype=bool)
        second_mask = np.array([[True, False, False], [False, True, False]], dtype=bool)
        a = save_result(self.root, self.sample, "manual_sam2", first_mask, now=self.now)
        b = save_result(self.root, self.sample, "manual_sam2", second_mask, now=self.now)
        self.assertEqual(b.name, "20260923_123456_manual_sam2_01")
        # The point count is derived from the sample's aligned validity mask.
        comparison = compare_results(a, b)
        self.assertEqual(comparison["iou"], 1 / 3)
        self.assertEqual(comparison["valid_3d_points"], [2, 2])
        self.assertEqual(comparison["valid_3d_points_difference"], 0)
        metadata = json.loads((a / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["coordinate_unit"], "mm")
        self.assertIn("aligned_bgr pixel grid", metadata["coordinate_system"])

    def test_rejects_non_bool_or_wrong_resolution_masks(self):
        with self.assertRaises(ValueError):
            save_result(self.root, self.sample, "plane", np.ones((2, 3), dtype=np.uint8))
        with self.assertRaises(ValueError):
            save_result(self.root, self.sample, "plane", np.ones((3, 3), dtype=bool))

    def test_compare_requires_same_sample(self):
        one = save_result(self.root, self.sample, "a", np.zeros((2, 3), dtype=bool), now=self.now)
        other_sample = SimpleNamespace(sample_id="sample_b", valid_aligned=self.sample.valid_aligned)
        two = save_result(self.root, other_sample, "b", np.zeros((2, 3), dtype=bool), now=self.now)
        with self.assertRaisesRegex(ValueError, "different samples"):
            compare_results(one, two)


if __name__ == "__main__":
    unittest.main()
