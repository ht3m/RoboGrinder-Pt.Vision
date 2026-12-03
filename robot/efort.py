"""Read EFORT TCP once, without enabling API control or moving the robot.

Requires the vendor V2.8 SDK outside this repository. No device access on import.
"""
import ctypes
from datetime import datetime, timezone
import ipaddress
import math
import os
from pathlib import Path
import socket
import sys


class EfortConnection:
    """Explicit lifetime; open/read/close on the same worker thread."""
    def __init__(self):
        self.api = None
        self.types = None
        self.dev_id = ctypes.c_uint(0)
        self.dll_directory = None

    def open(self, ip, sdk_dir):
        self.ip = str(ipaddress.IPv4Address(ip))
        sdk = Path(sdk_dir).resolve()
        if (sdk / "V2.8.0").is_dir():
            sdk /= "V2.8.0"
        if os.name != "nt" or ctypes.sizeof(ctypes.c_void_p) != 8:
            raise RuntimeError("EFORT requires Windows and 64-bit Python")
        lib_dir, samples = sdk / "libs/x64", sdk / "test/PySamples"
        if not (lib_dir / "EftSdk.dll").is_file() or not (samples / "efort_api.py").is_file():
            raise ValueError("SDK DLL/Python modules not found")
        with socket.create_connection((self.ip, 8100), timeout=3):
            pass
        try:
            self.dll_directory = os.add_dll_directory(str(lib_dir))
            sys.path.insert(0, str(samples))
            old_bytecode = sys.dont_write_bytecode
            sys.dont_write_bytecode = True
            try:
                import efort_types
                from efort_api import RobotAPI
            finally:
                sys.path.remove(str(samples))
                sys.dont_write_bytecode = old_bytecode
            self.types = efort_types
            self.api = RobotAPI(str(lib_dir / "EftSdk.dll"))
            check_result(self.api.connect_robot(self.ip.encode("ascii"), ctypes.byref(self.dev_id), {
                "reCntFlag": False, "debugFlag": False,
                "reCntMaxNum": 5, "verCheck": True,
            }), "connect_robot")
        except Exception:
            self.close()
            raise

    def read(self):
        if self.api is None or not self.dev_id.value:
            raise RuntimeError("机器人未连接")
        return read_connected_tcp(self.api, self.types, self.ip, self.dev_id.value)

    def close(self):
        try:
            if self.api is not None and self.dev_id.value:
                self.api.dis_connect_robot(ctypes.byref(self.dev_id))
        finally:
            self.api = None
            self.dev_id.value = 0
            if self.dll_directory is not None:
                self.dll_directory.close()
                self.dll_directory = None


def check_result(code, operation):
    if code != 0:
        raise RuntimeError(f"{operation} failed: SDK error {code}")


def pose_values(pose):
    values = {key: getattr(pose, key) for key in "xyzabc"}
    if not all(math.isfinite(v) and abs(v) < 1e99 for v in values.values()):
        raise RuntimeError("SDK returned incomplete/invalid TCP data")
    return values


def read_name(getter, dev_id):
    name = ctypes.c_char_p()
    check_result(getter(ctypes.byref(name), dev_id), getter.__name__)
    if name.value is None:
        raise RuntimeError("SDK returned no coordinate name")
    return name.value.decode("gbk", errors="replace")


def read_connected_tcp(api, types, ip, dev_id):
    if not api.is_connected(dev_id):
        raise RuntimeError("SDK connection is not active")

    tool_before = read_name(api.get_current_tool_name, dev_id)
    pose = types.RobotPos()
    for key in "xyzabc":
        setattr(pose, key, math.nan)
    check_result(api.block_get_base_coord_pos(pose, dev_id), "block_get_base_coord_pos")
    values = pose_values(pose)
    tool_after = read_name(api.get_current_tool_name, dev_id)
    user_frame = read_name(api.get_current_uframe_name, dev_id)
    if tool_before != tool_after:
        raise RuntimeError("Active tool changed during reading; retry")
    if not api.is_connected(dev_id):
        raise RuntimeError("Connection lost during reading")

    return {
        "read_at_utc": datetime.now(timezone.utc).isoformat(),
        "controller_ip": ip,
        "coordinate_frame": "robot_base",
        "position_unit": "mm",
        "orientation_unit": "degree",
        "orientation_convention": "EFORT native A/B/C (no RPY conversion)",
        "tool_name": tool_after,
        "user_frame_name": user_frame,
        "tcp": values,
    }


def read_tcp(api, types, ip):
    """Connect, query current base-frame TCP/tool, and always disconnect."""
    ip = str(ipaddress.IPv4Address(ip))
    dev_id = ctypes.c_uint(0)
    try:
        check_result(api.connect_robot(ip.encode("ascii"), ctypes.byref(dev_id), {
            "reCntFlag": False, "debugFlag": False,
            "reCntMaxNum": 5, "verCheck": True,
        }), "connect_robot")
        return read_connected_tcp(api, types, ip, dev_id.value)
    finally:
        if dev_id.value:
            api.dis_connect_robot(ctypes.byref(dev_id))


