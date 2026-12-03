"""Phone-photo import, orientation and 2D-only result contracts; no devices/models."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from data_io.images import import_images, list_images, load_image
from data_io.results import compare_results, load_result, save_result, save_vlm_result
from data_io.samples import masked_aligned_points


class ImageIoTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.photo = self.root / "手机照片.png"
        self.rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
                             [[1, 2, 3], [4, 5, 6], [7, 8, 9]]], dtype=np.uint8)
        Image.fromarray(self.rgb).save(self.photo)

    def test_exif_rotation_matches_pixel_grid_without_modifying_source(self):
        exif = Image.Exif()
        exif[274] = 6  # rotate 90 degrees clockwise for display
        Image.fromarray(self.rgb).save(self.photo, exif=exif)
        original = self.photo.read_bytes()
        sample = load_image(self.photo)
        np.testing.assert_array_equal(sample.aligned_bgr, np.rot90(self.rgb, -1)[..., ::-1])
        self.assertFalse(sample.has_depth)
        self.assertEqual(sample.sample_id, "image2d_手机照片.png")
        self.assertEqual(self.photo.read_bytes(), original)
        with self.assertRaisesRegex(ValueError, "没有三维点"):
            masked_aligned_points(sample, np.ones((3, 2), dtype=bool))

    def test_import_collision_partial_failure_and_self_import(self):
        library = self.root / "library"
        bad = self.root / "broken.jpg"
        bad.write_bytes(b"not an image")
        imported, errors = import_images([self.photo, self.photo, bad], library)
        self.assertEqual(len(imported), 1)
        self.assertEqual(len(errors), 1)
        second, errors = import_images([self.photo], library)
        self.assertEqual(second[0].name, "手机照片_01.png")
        self.assertEqual(imported[0].read_bytes(), self.photo.read_bytes())
        same, errors = import_images(imported, library)
        self.assertEqual(same, imported)
        self.assertEqual(len(list_images(library)), 2)
        self.assertFalse((library / bad.name).exists())
        self.assertTrue(self.photo.exists())

    def test_listing_filters_formats_and_subfolders(self):
        (self.root / "subfolder").mkdir()
        Image.fromarray(self.rgb).save(self.root / "subfolder" / "nested.png")
        (self.root / "notes.txt").write_text("ignore")
        (self.root / "unsupported.heic").write_bytes(b"unsupported")
        self.assertEqual(list_images(self.root), [self.photo])
        with self.assertRaisesRegex(ValueError, "HEIC"):
            load_image(self.root / "unsupported.heic")

    def test_gray_and_alpha_convert_to_three_channel_bgr(self):
        Image.fromarray(np.zeros((2, 3), np.uint8)).save(self.photo)
        self.assertEqual(load_image(self.photo).aligned_bgr.shape, (2, 3, 3))
        Image.fromarray(np.full((2, 3, 4), 127, np.uint8)).save(self.photo)
        self.assertEqual(load_image(self.photo).aligned_bgr.dtype, np.uint8)
        self.assertEqual(load_image(self.photo).aligned_bgr.shape, (2, 3, 3))

    def test_results_have_pixels_and_explicitly_absent_3d_metrics(self):
        sample = load_image(self.photo)
        mask = np.array([[True, False, False], [True, False, True]])
        folder = save_result(self.root / "results", sample, "manual_sam2", mask,
                             aligned_bgr=sample.aligned_bgr)
        meta, decoded = load_result(folder)
        np.testing.assert_array_equal(decoded, mask)
        self.assertEqual(meta["schema_version"], 2)
        self.assertEqual(meta["coordinate_unit"], "pixel")
        self.assertEqual(meta["source"]["sha256"], sample.metadata["sha256"])
        self.assertIsNone(meta["metrics"]["valid_3d_points"])
        self.assertIsNone(meta["metrics"]["valid_depth_coverage"])
        self.assertEqual(meta["metrics"]["mask_pixels"], 3)
        comparison = compare_results(folder, folder)
        self.assertEqual(comparison["iou"], 1.0)
        self.assertIsNone(comparison["valid_3d_points_difference"])
        with self.assertRaises(ValueError):
            save_result(self.root, sample, "sam", np.ones((3, 2), bool))
        vlm = save_vlm_result(self.root / "results", sample, {"response": {"text": "hello"}})
        payload = json.loads((vlm / "vlm.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["schema_version"], 2)
        self.assertEqual(payload["source"], meta["source"])

    def test_comparison_rejects_replaced_photo_with_same_name_and_shape(self):
        sample = load_image(self.photo)
        mask = np.ones((2, 3), bool)
        first = save_result(self.root / "results", sample, "sam", mask)
        Image.fromarray(self.rgb // 2).save(self.photo)
        second = save_result(self.root / "results", load_image(self.photo), "sam", mask)
        with self.assertRaisesRegex(ValueError, "different source"):
            compare_results(first, second)


if __name__ == "__main__":
    unittest.main()
