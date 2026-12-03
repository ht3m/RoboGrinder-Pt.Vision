"""Offline checks only: never import or connect to the vendor SDK."""
from types import SimpleNamespace
import unittest

from tools.efort_tcp import read_tcp
from robot.efort import EfortConnection


class FakeAPI:
    def __init__(self, error=0, fill=True, change_tool=False):
        self.error = error
        self.fill = fill
        self.change_tool = change_tool
        self.tool_reads = 0
        self.disconnected = False

    def connect_robot(self, ip, device, params):
        assert params["verCheck"] and not params["reCntFlag"]
        assert params["reCntMaxNum"] > 0
        device._obj.value = 1
        return 0

    def is_connected(self, device):
        return True

    def get_current_tool_name(self, name, device):
        self.tool_reads += 1
        name._obj.value = b"tool1" if self.change_tool and self.tool_reads > 1 else b"tool0"
        return 0

    def get_current_uframe_name(self, name, device):
        name._obj.value = b"wobj0"
        return 0

    def block_get_base_coord_pos(self, pose, device):
        if self.fill:
            for key, value in zip("xyzabc", [100, 200, 300, 10, 20, 30]):
                setattr(pose, key, value)
        return self.error

    def dis_connect_robot(self, device):
        self.disconnected = True
        device._obj.value = 0


class EfortTCPTests(unittest.TestCase):
    def test_persistent_read_and_idempotent_close(self):
        connection = EfortConnection()
        api = FakeAPI()
        connection.api = api
        connection.types = SimpleNamespace(RobotPos=SimpleNamespace)
        connection.ip = "192.168.6.12"
        connection.dev_id.value = 1
        for _ in range(2):
            self.assertEqual(connection.read()["tcp"]["x"], 100)
            self.assertFalse(api.disconnected)
        connection.close()
        connection.close()
        self.assertTrue(api.disconnected)
        with self.assertRaises(RuntimeError):
            connection.read()

    def test_read_only_snapshot(self):
        api = FakeAPI()
        result = read_tcp(api, SimpleNamespace(RobotPos=SimpleNamespace), "192.168.6.12")
        self.assertEqual(result["tcp"]["z"], 300)
        self.assertEqual(result["coordinate_frame"], "robot_base")
        self.assertEqual(result["tool_name"], "tool0")
        self.assertTrue(api.disconnected)

    def test_bad_read_never_returns_pose_and_disconnects(self):
        for kwargs in [{"error": 17}, {"fill": False}, {"change_tool": True}]:
            with self.subTest(kwargs=kwargs):
                api = FakeAPI(**kwargs)
                with self.assertRaises(RuntimeError):
                    read_tcp(api, SimpleNamespace(RobotPos=SimpleNamespace), "192.168.6.12")
                self.assertTrue(api.disconnected)
