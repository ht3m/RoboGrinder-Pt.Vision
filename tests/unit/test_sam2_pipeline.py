"""SAM2 adapter tests using a fake predictor; no model or camera needed."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from pipelines.sam2 import run_sam2, scan_sam2_models


class FakePredictor:
    def set_image(self, rgb):
        self.rgb = rgb.copy()

    def predict(self, **kwargs):
        self.kwargs = kwargs
        masks = np.zeros((2, *self.rgb.shape[:2]), dtype=bool)
        masks[0, 1, 2] = True
        masks[1, 0, 0] = True
        return masks, np.array([0.3, 0.9]), None


class Sam2PipelineTests(unittest.TestCase):
    def test_rgb_prompts_box_and_candidates(self):
        predictor = FakePredictor()
        bgr = np.zeros((3, 4, 3), dtype=np.uint8)
        bgr[0, 0] = [1, 2, 3]
        result = run_sam2(bgr, foreground=[(2, 1)], background=[(0, 2)],
                          box=(0, 0, 3, 2), predictor=predictor)
        np.testing.assert_array_equal(predictor.rgb[0, 0], [3, 2, 1])
        np.testing.assert_array_equal(predictor.kwargs["point_coords"], [[2, 1], [0, 2]])
        np.testing.assert_array_equal(predictor.kwargs["point_labels"], [1, 0])
        np.testing.assert_array_equal(predictor.kwargs["box"], [0, 0, 3, 2])
        self.assertEqual(result.masks.shape, (2, 3, 4))
        self.assertEqual(result.masks.dtype, np.bool_)
        self.assertAlmostEqual(float(result.scores[1]), 0.9, places=5)

    def test_prompt_validation(self):
        bgr = np.zeros((3, 4, 3), dtype=np.uint8)
        for kwargs in ({}, {"foreground": [(4, 1)]}, {"box": (1, 1, 1, 2)}):
            with self.assertRaises(ValueError):
                run_sam2(bgr, predictor=FakePredictor(), **kwargs)

    def test_scan_local_small_tiny_pairs(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoints = root / "checkpoints"
            configs = root / "sam2" / "configs" / "sam2.1"
            checkpoints.mkdir()
            configs.mkdir(parents=True)
            for name, short in (("tiny", "t"), ("small", "s")):
                (checkpoints / f"sam2.1_hiera_{name}.pt").touch()
                (configs / f"sam2.1_hiera_{short}.yaml").touch()
            models = scan_sam2_models(root)
            self.assertEqual([model.name for model in models],
                             ["sam2.1_hiera_small", "sam2.1_hiera_tiny"])
            self.assertEqual(models[0].config, "configs/sam2.1/sam2.1_hiera_s.yaml")


if __name__ == "__main__":
    unittest.main()
