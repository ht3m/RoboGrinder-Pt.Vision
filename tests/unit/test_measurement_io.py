import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from camera.measurement import MeasurementFrame
from data_io.measurement import create_session, save_frame, load_frame, list_frames


class MeasurementIOTests(unittest.TestCase):
    def test_roundtrip_numbering_and_incomplete(self):
        with tempfile.TemporaryDirectory() as temp:
            session = create_session(temp)
            other = create_session(temp)
            self.assertNotEqual(session, other)
            xyz = np.array([[[1., 2., 500.], [np.nan, 0, 0]]], np.float32)
            rgb = np.zeros((1, 2, 3), np.uint8)
            frame = MeasurementFrame(rgb, xyz[..., 2], rgb, xyz)
            first = save_frame(session, '近距离', frame)
            second = save_frame(session, '近距离', frame)
            self.assertEqual(second.name, '近距离_2')
            loaded = load_frame(first)
            np.testing.assert_array_equal(loaded.xyz_mm, xyz)
            np.testing.assert_array_equal(loaded.depth_mm, frame.depth_mm)
            self.assertTrue((first / 'cloud.ply').is_file())
            with patch('data_io.measurement.cv2.imencode', side_effect=OSError('disk full')):
                with self.assertRaises(OSError):
                    save_frame(session, '近距离', frame)
            self.assertEqual(len(list_frames(session)), 2)
            with self.assertRaises(ValueError):
                load_frame(session / '近距离_3')
            for label in ('../escape', '', 'a/b', 'a\\b'):
                with self.assertRaises(ValueError):
                    save_frame(session, label, frame)
