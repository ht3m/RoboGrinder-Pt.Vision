"""Paired board/TCP acquisition. Device access is explicit, no GUI imports."""
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import ipaddress
import math
import time
from uuid import uuid4, UUID

import numpy as np

from camera.board_test import BOARDS, recognize
from camera.capture import check


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def validate_config(config):
    if config.get("board_model") not in BOARDS:
        raise ValueError("请选择标定板上标注的实际型号")
    if config.get("mounting_mode") not in ("eye_in_hand", "eye_to_hand"):
        raise ValueError("请选择相机安装方式")
    ipaddress.IPv4Address(config["robot_ip"])
    if config.get("camera_ip"):
        ipaddress.IPv4Address(config["camera_ip"])
    if not config.get("sdk_dir"):
        raise ValueError("请选择 EFORT SDK 目录")
    for key in ("max_translation_mm", "max_angle_deg"):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError("前后位姿变化阈值必须大于零")


def validate_tcp(snapshot):
    if (snapshot.get("coordinate_frame"), snapshot.get("position_unit"),
            snapshot.get("orientation_unit")) != ("robot_base", "mm", "degree"):
        raise ValueError("机器人 TCP 坐标系或单位不匹配")
    if not snapshot.get("tool_name") or not snapshot.get("read_at_utc"):
        raise ValueError("机器人 TCP 缺少工具名称或读取时间")
    if not all(math.isfinite(snapshot["tcp"][axis]) and abs(snapshot["tcp"][axis]) < 1e99
               for axis in "xyzabc"):
        raise ValueError("机器人 TCP 无效")


def check_pair(before, after, config):
    for pose in (before, after):
        validate_tcp(pose)
    if any(before[key] != after[key] for key in ("tool_name", "controller_ip", "user_frame_name")):
        raise ValueError("拍摄期间机器人工具、用户坐标系或控制器发生变化，请重新拍摄")
    distance = math.sqrt(sum((after["tcp"][k] - before["tcp"][k]) ** 2 for k in "xyz"))
    angle = max(abs((after["tcp"][k] - before["tcp"][k] + 180) % 360 - 180) for k in "abc")
    if distance > config["max_translation_mm"] or angle > config["max_angle_deg"]:
        raise ValueError(f"拍摄前后 TCP 变化过大（{distance:.3f} mm / {angle:.3f}°），请停稳后重新拍摄")
    return {"translation_mm": distance, "max_native_abc_delta_deg": angle}


@dataclass
class HandEyeFrame:
    frame_id: str
    image_bgr: np.ndarray
    board_xyz: tuple
    tcp_before: dict
    tcp_after: dict
    config: dict
    started_at_utc: str
    completed_at_utc: str
    duration_s: float

    def validate(self):
        if str(UUID(self.frame_id)) != self.frame_id:
            raise ValueError("无效帧 ID")
        if (self.image_bgr.dtype != np.uint8 or self.image_bgr.ndim != 3
                or self.image_bgr.shape[-1] != 3 or self.image_bgr.size == 0):
            raise ValueError("识别图像必须为非空 uint8 BGR")
        if (len(self.board_xyz) != 3 or not all(math.isfinite(v) for v in self.board_xyz)
                or all(v == 0 for v in self.board_xyz)):
            raise ValueError("标定板特征点无效")
        validate_config(self.config)
        check_pair(self.tcp_before, self.tcp_after, self.config)
        if self.tcp_before["controller_ip"] != self.config["robot_ip"]:
            raise ValueError("TCP 来源与采集配置不一致")
        return self


def capture_pair(recognize_board, read_tcp, config):
    """Sequential calls, not hardware synchronization; operator must stay still."""
    config = deepcopy(config)
    validate_config(config)
    start, tick = utc_now(), time.monotonic()
    before = deepcopy(read_tcp())
    validate_tcp(before)
    image, xyz = recognize_board()
    after = deepcopy(read_tcp())
    return HandEyeFrame(str(uuid4()), np.array(image, copy=True), tuple(xyz),
                        before, after, config, start, utc_now(), time.monotonic() - tick).validate()


class HandEyeDevices:
    """Keep both connections for one collection session, owned by one thread."""
    def __init__(self):
        self.camera = None
        self.robot = None

    def open(self, config):
        validate_config(config)
        self.config = deepcopy(config)
        from mecheye.area_scan_3d_camera import Camera, HandEyeCalibration, Color2DImage
        from mecheye.shared import PointXYZ
        from robot.efort import EfortConnection
        self.image_factory, self.point_factory = Color2DImage, PointXYZ
        self.camera = Camera()
        self.robot = EfortConnection()
        try:
            target = config["camera_ip"]
            if not target:
                cameras = Camera.discover_cameras()
                if len(cameras) != 1:
                    raise RuntimeError(f"发现 {len(cameras)} 台相机，请填写相机 IP")
                target = cameras[0]
            check(self.camera.connect(target), "连接相机失败，请断开 Viewer")
            self.calibration = HandEyeCalibration()
            mode = (HandEyeCalibration.CameraMountingMode_EyeInHand if config["mounting_mode"] == "eye_in_hand"
                    else HandEyeCalibration.CameraMountingMode_EyeToHand)
            board = getattr(HandEyeCalibration, "CalibrationBoardModel_" + config["board_model"].replace("-", "_"))
            check(self.calibration.initialize_calibration(self.camera, mode, board), "初始化板识别失败")
            self.robot.open(config["robot_ip"], config["sdk_dir"])
            self.initial_tool = self.robot.read()["tool_name"]
        except Exception:
            self.close()
            raise

    def capture(self):
        if self.camera is None or self.robot is None:
            raise RuntimeError("请先开始连续采集")
        def read():
            pose = self.robot.read()
            if pose["tool_name"] != self.initial_tool:
                raise ValueError("工具与本批次开始时不一致，请恢复工具或开始新批次")
            return pose
        return capture_pair(
            lambda: recognize(self.camera, self.calibration, self.image_factory, self.point_factory),
            read, self.config)

    def close(self):
        # Try both disconnects even when one of the SDKs raises.
        try:
            if self.robot is not None:
                self.robot.close()
        finally:
            self.robot = None
            try:
                if self.camera is not None:
                    self.camera.disconnect()
            finally:
                self.camera = None
