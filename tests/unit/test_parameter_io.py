"""No camera connection: exercise protection, validation and SDK write ordering."""
import unittest
from unittest.mock import Mock, patch

from camera.parameters import ParameterSession, parse_value, protected_group, read_specs


def status(ok=True):
    return Mock(is_ok=lambda: ok, error_code=42, error_description="device rejected")


def spec(kind, **extra):
    return dict(name="Test", kind=kind, writable=True, options={"Off": 0, "Strong": 3},
                limits={}, **extra)


class ParameterTests(unittest.TestCase):
    def test_default_and_calib_cannot_be_deleted_or_written(self):
        camera = Mock()
        session = ParameterSession(camera)
        for name in ("default", "DEFAULT", "calib", " Calib "):
            self.assertTrue(protected_group(name))
            with self.assertRaises(ValueError):
                session.delete(name)
        camera.user_set_manager.assert_not_called()
        group = camera.user_set_manager.return_value.current_user_set.return_value
        group.get_name.return_value = (status(), "default")
        with self.assertRaises(ValueError):
            session.write("default", spec("int"), "3")
        group.get_parameter.assert_not_called()

    def test_validate_ranges_numbers_arrays_and_roi(self):
        numeric = spec("float")
        numeric["limits"] = {"min": 1, "max": 20}
        self.assertEqual(parse_value(numeric, "5.5"), 5.5)
        for value in ("NaN", "Infinity", "true", "21"):
            with self.assertRaises(ValueError):
                parse_value(numeric, value)
        with self.assertRaises(ValueError):
            parse_value(spec("int"), "1.2")
        self.assertEqual(parse_value(spec("float_array"), "[1, 2.5]"), [1, 2.5])
        with self.assertRaises(ValueError):
            parse_value(spec("range"), '{"min":10,"max":2}')
        with self.assertRaises(ValueError):
            parse_value(spec("roi"), '{"upper_left_x":-1,"upper_left_y":0,"width":2,"height":2}')
        with self.assertRaises(ValueError):
            parse_value(spec("enum"), "99")

    def test_write_checks_group_then_sets_reads_and_saves(self):
        camera = Mock()
        group = camera.user_set_manager.return_value.current_user_set.return_value
        group.get_name.return_value = (status(), "experiment")
        group.get_parameter.return_value.is_writable.return_value = True
        group.set_int_value.return_value = status()
        group.get_int_value.return_value = (status(), 5)
        group.save_all_parameters_to_device.return_value = status()
        session = ParameterSession(camera)
        with self.assertRaises(ValueError):
            session.write("old-group", spec("int"), "5")
        group.set_int_value.assert_not_called()
        self.assertEqual(session.write("experiment", spec("int"), "5"), 5)
        calls = [c[0] for c in group.mock_calls]
        self.assertLess(calls.index("set_int_value"), calls.index("get_int_value"))
        self.assertLess(calls.index("get_int_value"), calls.index("save_all_parameters_to_device"))
        group.save_all_parameters_to_device.return_value = status(False)
        with self.assertRaisesRegex(RuntimeError, "实时值已写入"):
            session.write("experiment", spec("int"), "5")

    def test_delete_active_custom_group_selects_protected_fallback(self):
        camera = Mock()
        manager = camera.user_set_manager.return_value
        manager.current_user_set.return_value.get_name.return_value = (status(), "experiment")
        manager.get_all_user_set_names.return_value = (status(), ["experiment", "default"])
        manager.select_user_set.return_value = status()
        manager.delete_user_set.return_value = status()
        ParameterSession(camera).delete("experiment")
        manager.select_user_set.assert_called_once_with("default")
        manager.delete_user_set.assert_called_once_with("experiment")

    def test_enum_metadata_and_unreadable_parameters_are_listed(self):
        group = Mock()
        group.get_available_parameter_names.return_value = (status(), ["Mode", "Hidden"])
        p = Mock(type=lambda: 3, description=lambda: "enum description", is_readable=lambda: True,
                 is_writable=lambda: True)
        hidden = Mock(type=lambda: 1, description=lambda: "dependent", is_readable=lambda: False,
                      is_writable=lambda: False)
        group.get_parameter.side_effect = lambda name: p if name == "Mode" else hidden
        group.get_enum_value.return_value = (status(), 3)
        typed = Mock(spec=["get_values"])
        typed.get_values.return_value = (status(), {"Off": 0, "Strong": 3})
        with patch("mecheye.shared.EnumParameter.convert_from_parameter", return_value=typed):
            rows = read_specs(group)
        self.assertEqual(len(rows), 2)
        self.assertTrue(rows[0]["error"])
        self.assertEqual(rows[1]["options"], {"Off": 0, "Strong": 3})
        self.assertTrue(rows[1]["writable"])


if __name__ == "__main__":
    unittest.main()
