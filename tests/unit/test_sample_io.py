"""Offline checks for the v1 capture reader and aligned mask mapping."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from data_io.samples import SampleError, list_samples, load_sample, masked_aligned_points


def make_sample(root: Path, name: str = "20260922_180001") -> Path:
    path = root / name
    path.mkdir()
    image = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    depth = np.array([[10, 20, 30], [40, 50, 60]], dtype=np.float32)
    xyz = np.array([[[1, 2, 3], [np.nan, 0, 1], [4, 5, 6]],
                    [[0, 0, 0], [7, 8, 9], [10, 11, 12]]], dtype=np.float32)
    valid = np.array([[True, False, True], [False, True, True]])
    for filename, data in (("2d.png", image), ("aligned_bgr.png", image),
                           ("depth_mm.tiff", depth)):
        ok, encoded = cv2.imencode(Path(filename).suffix, data)
        assert ok
        encoded.tofile(path / filename)
    np.savez_compressed(path / "geometry.npz", xyz_depth_mm=xyz,
                        valid_depth=valid, xyz_aligned_mm=xyz,
                        valid_aligned=valid)
    for filename, value in (("metadata.json", {
        "schema_version": 1, "sample_id": name, "coordinate_unit": "mm",
        "image2d_shape": [2, 3, 3], "depth_shape": [2, 3],
        "aligned_shape": [2, 3, 3],
    }), ("calibration.json", {}), ("parameters.json", {})):
        (path / filename).write_text(json.dumps(value), encoding="utf-8")
    for filename in ("cloud.ply", "cloud_textured.ply"):
        (path / filename).write_text("placeholder", encoding="utf-8")
    return path


class SampleIOTests(unittest.TestCase):
    def test_load_and_mask_mapping(self):
        with TemporaryDirectory() as temp:
            path = make_sample(Path(temp))
            sample = load_sample(path)
            self.assertEqual(sample.sample_id, path.name)
            self.assertEqual(sample.aligned_bgr.shape, (2, 3, 3))
            self.assertEqual(sample.depth_mm.dtype, np.float32)
            mask = np.array([[False, True, True], [True, True, False]])
            points, ids = masked_aligned_points(sample, mask)
            np.testing.assert_array_equal(ids, [2, 4])
            np.testing.assert_array_equal(points, [[4, 5, 6], [7, 8, 9]])
            with self.assertRaises(ValueError):
                masked_aligned_points(sample, np.ones((2, 3), dtype=np.uint8))
            with self.assertRaises(ValueError):
                masked_aligned_points(sample, np.ones((3, 2), dtype=bool))

    def test_incomplete_and_missing_file(self):
        with TemporaryDirectory() as temp:
            path = make_sample(Path(temp))
            marker = path / "INCOMPLETE"
            marker.touch()
            with self.assertRaisesRegex(SampleError, "INCOMPLETE"):
                load_sample(path)
            self.assertEqual(list_samples(temp), [])
            marker.unlink()
            (path / "geometry.npz").unlink()
            with self.assertRaisesRegex(SampleError, "geometry.npz"):
                load_sample(path)

    def test_reject_schema_and_mismatched_shapes(self):
        with TemporaryDirectory() as temp:
            path = make_sample(Path(temp))
            metadata_path = path / "metadata.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["schema_version"] = 2
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(SampleError, "schema_version"):
                load_sample(path)
            metadata["schema_version"] = 1
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            with np.load(path / "geometry.npz", allow_pickle=False) as original:
                data = {key: original[key] for key in original.files}
            data["valid_aligned"] = np.ones((1, 3), dtype=bool)
            np.savez_compressed(path / "geometry.npz", **data)
            with self.assertRaisesRegex(SampleError, "Aligned valid-mask shape"):
                load_sample(path)

    def test_sorted_valid_samples_only(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            later = make_sample(root, "20260922_180002")
            earlier = make_sample(root, "20260922_180001")
            bad = make_sample(root, "20260922_180003")
            (bad / "INCOMPLETE").touch()
            self.assertEqual(list_samples(root), [earlier, later])
            self.assertEqual(list_samples(later), [later])
            self.assertEqual(list_samples(bad), [])
            self.assertEqual(list_samples(root / "absent"), [])


if __name__ == "__main__":
    unittest.main()
