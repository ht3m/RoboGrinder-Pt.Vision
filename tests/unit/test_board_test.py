import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from camera.board_test import recognize


class BoardRecognitionTest(unittest.TestCase):
    def setUp(self):
        self.sdk = Mock()
        ok = SimpleNamespace(is_ok=lambda: True)
        self.sdk.test_recognition.return_value = ok
        self.sdk.extract_current_image_first_corner.return_value = ok
        self.array = np.zeros((4, 5, 3), dtype=np.uint8)
        self.image = lambda: SimpleNamespace(is_empty=lambda: False, data=lambda: self.array)
        self.point = lambda: SimpleNamespace(x=10, y=20, z=700)

    def test_owned_image_and_raw_coordinates(self):
        image, xyz = recognize(None, self.sdk, self.image, self.point)
        self.assertEqual(xyz, (10, 20, 700))
        image[:] = 1
        self.assertFalse(self.array.any())

    def test_failure_does_not_extract(self):
        self.sdk.test_recognition.return_value = SimpleNamespace(
            is_ok=lambda: False, error_code=1, error_description="not found")
        with self.assertRaisesRegex(RuntimeError, "not found"):
            recognize(None, self.sdk, self.image, self.point)
        self.sdk.extract_current_image_first_corner.assert_not_called()

    def test_invalid_point_rejected(self):
        for value in (float("nan"), float("inf")):
            with self.assertRaisesRegex(RuntimeError, "无效"):
                recognize(None, self.sdk, self.image,
                          lambda: SimpleNamespace(x=value, y=0, z=700))
