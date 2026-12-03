from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from camera.hand_eye import capture_pair
from data_io.hand_eye import create_session, save_frame
from data_io.hand_eye_calibration import load_dataset, make_report, save_report
from pipelines.hand_eye_calibration import calibrate_and_validate, fit_fixed_point, split_indices
from tests.unit.test_hand_eye import config, tcp


def synthetic(count=30, noise=0.):
    rng = np.random.default_rng(7)
    rotation = Rotation.from_euler("xyz", [35, -20, 165], degrees=True).as_matrix()
    translation = np.array([100., -70., 160.])
    target = np.array([800., 300., 1400.])
    a = Rotation.random(count, random_state=rng)
    b = rng.uniform(-500, 500, (count, 3))
    p = (np.einsum("nji,nj->ni", a.as_matrix(), target - b) - translation) @ rotation
    p += rng.normal(0, noise, p.shape)
    poses = np.column_stack((b, a.as_euler("ZYX", degrees=True)))
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation, translation
    return p, poses, transform, target


def synthetic_session(root):
    p, poses, _, _ = synthetic(noise=.15)
    settings = config()
    settings["mounting_mode"] = "eye_in_hand"
    session = create_session(settings, root)
    for point, pose in zip(p, poses):
        robot = tcp()
        robot["tcp"] = dict(zip("xyzabc", pose))
        frame = capture_pair(lambda: (np.zeros((8, 12, 3), np.uint8), point), lambda: robot, settings)
        save_frame(session, frame)
    return session


class CalibrationTests(unittest.TestCase):
    def test_split_reproducible_disjoint_complete(self):
        a, b = split_indices(30, .8, 42)
        self.assertEqual((len(a), len(b)), (24, 6))
        np.testing.assert_array_equal(a, split_indices(30, .8, 42)[0])
        np.testing.assert_array_equal(np.sort(np.r_[a, b]), np.arange(30))
        self.assertFalse(np.array_equal(a, split_indices(30, .8, 43)[0]))
        for count, fraction in [(8, .7), (30, 1), (30, .99), (30, .1)]:
            with self.assertRaises(ValueError): split_indices(count, fraction)

    def test_known_transform_and_inverse(self):
        p, poses, expected, target = synthetic()
        result = calibrate_and_validate(p, poses, *split_indices(30))
        np.testing.assert_allclose(result["T_tcp_from_camera"], expected, atol=1e-7)
        np.testing.assert_allclose(result["fixed_point_base_mm"], target, atol=1e-7)
        np.testing.assert_allclose(np.array(result["T_camera_from_tcp"]) @ expected, np.eye(4), atol=1e-7)
        self.assertLess(result["validation_metrics"]["rmse_mm"], 1e-7)

    def test_validation_never_changes_fit_or_recenters(self):
        p, poses, _, _ = synthetic(noise=.1)
        train, validation = split_indices(30)
        first = calibrate_and_validate(p, poses, train, validation)
        p[validation] += [30, -20, 40]
        second = calibrate_and_validate(p, poses, train, validation)
        np.testing.assert_array_equal(first["T_tcp_from_camera"], second["T_tcp_from_camera"])
        np.testing.assert_array_equal(first["fixed_point_base_mm"], second["fixed_point_base_mm"])
        self.assertLess(first["validation_metrics"]["rmse_mm"], 1)
        self.assertGreater(second["validation_metrics"]["rmse_mm"], 50)

    def test_unit_conversion_and_bad_splits(self):
        p, poses, expected, _ = synthetic()
        train, val = split_indices(30)
        result = calibrate_and_validate(p / 1000, poses, train, val, camera_unit="m")
        np.testing.assert_allclose(result["T_tcp_from_camera"], expected, atol=1e-7)
        with self.assertRaises(ValueError): calibrate_and_validate(p, poses, train, train)
        with self.assertRaises(ValueError): calibrate_and_validate(p, poses, train.astype(float), val)
        p[0, 0] = np.nan
        with self.assertRaises(ValueError): calibrate_and_validate(p, poses, train, val)

    def test_degenerate_robot_rotations_rejected(self):
        p, poses, _, _ = synthetic()
        for rotations in [np.tile(np.eye(3), (30, 1, 1)), Rotation.from_euler("z", np.linspace(0, 3, 30)[:, None]).as_matrix()]:
            with self.assertRaisesRegex(ValueError, "姿态退化"):
                fit_fixed_point(p, rotations, poses[:, :3])
        with self.assertRaises(ValueError):
            fit_fixed_point(np.ones((30, 3)), Rotation.random(30).as_matrix(), poses[:, :3])

    def test_io_report_and_raw_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            session = synthetic_session(Path(temp) / "captures")
            (session / ".pending_failed").mkdir()
            dataset = load_dataset(session)
            self.assertEqual(dataset.ignored_pending, 1)
            self.assertEqual([f["index"] for f in dataset.frames], list(range(1, 31)))
            fit = calibrate_and_validate(dataset.points, dataset.tcp, *split_indices(30))
            report = make_report(dataset, fit, .8, 42)
            saved = save_report(report, b"test", Path(temp) / "results")
            restored = json.loads((saved / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(len(restored["split"]["validation_frame_ids"]), 6)
            self.assertEqual(len((saved / "frame_errors.csv").read_text(encoding="utf-8-sig").splitlines()), 31)
            self.assertFalse((saved / "INCOMPLETE").exists())
            self.assertEqual(dataset.source_files, load_dataset(session).source_files)
            with self.assertRaises(ValueError): save_report(report, root=session / "results")

    def test_bad_capture_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            session = synthetic_session(temp)
            path = next(session.glob("frame_*/metadata.json"))
            original = json.loads(path.read_text(encoding="utf-8"))
            for issue in ("unit", "tool", "config", "duplicate_index"):
                row = deepcopy(original)
                if issue == "unit": row["board"]["unit"] = "inch"
                if issue == "tool":
                    row["robot"]["tool_name"] = row["robot_after"]["tool_name"] = "different"
                if issue == "config": row["config"]["board_model"] = "BDB-7"
                if issue == "duplicate_index": row["index"] = 2 if row["index"] != 2 else 1
                path.write_text(json.dumps(row), encoding="utf-8")
                with self.assertRaises(ValueError): load_dataset(session)
            path.write_text(json.dumps(original), encoding="utf-8")
            (path.parent / "INCOMPLETE").touch()
            with self.assertRaisesRegex(ValueError, "不完整"): load_dataset(session)


if __name__ == "__main__":
    unittest.main()
