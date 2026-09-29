import unittest
import numpy as np
from pipelines.plane import grow_plane


def grid(h=60, w=80):
    y, x = np.mgrid[:h, :w].astype(np.float32)
    return np.stack((x, y, 500 + .2*x + .1*y), axis=2)


class PlaneTests(unittest.TestCase):
    def test_tilted_plane_and_no_mutation(self):
        xyz = grid()
        before = xyz.copy()
        result = grow_plane(xyz, np.ones(xyz.shape[:2], bool), (20, 30))
        self.assertTrue(result.mask.all())
        self.assertLess(result.rms_mm, .001)
        np.testing.assert_array_equal(xyz, before)

    def test_parallel_step_rejected(self):
        xyz = grid()
        xyz[:, 40:, 2] += 20
        result = grow_plane(xyz, np.ones(xyz.shape[:2], bool), (20, 30))
        self.assertFalse(result.mask[:, 40:].any())
        self.assertGreater(result.mask[:, :38].mean(), .95)

    def test_normal_rejects_adjacent_slope(self):
        xyz = grid()
        xyz[:, 40:, 2] += np.arange(40) * 2
        result = grow_plane(xyz, np.ones(xyz.shape[:2], bool), (20, 30), distance_mm=100)
        self.assertFalse(result.mask[:, 42:].any())

    def test_holes_and_disconnected_same_plane(self):
        xyz = grid()
        valid = np.ones(xyz.shape[:2], bool)
        valid[:, 40] = False
        valid[25:28, 20:23] = False
        xyz[~valid] = np.nan
        result = grow_plane(xyz, valid, (10, 30))
        self.assertFalse(result.mask[~valid].any())
        self.assertFalse(result.mask[:, 41:].any())
        self.assertTrue(result.mask[35, 30])

    def test_3d_edge_gate_even_with_permissive_plane(self):
        xyz = grid()
        xyz[:, 40:, 0] += 30
        result = grow_plane(xyz, np.ones(xyz.shape[:2], bool), (20, 30), distance_mm=100)
        self.assertFalse(result.mask[:, 40:].any())

    def test_invalid_seed(self):
        xyz = grid()
        valid = np.ones(xyz.shape[:2], bool)
        valid[30, 20] = False
        with self.assertRaisesRegex(ValueError, "有效深度"):
            grow_plane(xyz, valid, (20, 30))


if __name__ == '__main__':
    unittest.main()
