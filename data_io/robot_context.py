"""Versioned robot/hand-eye snapshots attached to camera captures (mm)."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np

from camera.hand_eye import check_pair
from pipelines.hand_eye_calibration import EULER_ORDERS, robot_rotations


def rigid_matrix(value):
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8)
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-7)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-7)):
        raise ValueError("手眼/机器人变换不是有效刚体矩阵")
    return matrix


def validate_hand_eye(report):
    if (report.get("format"), report.get("schema_version")) != ("hand_eye_fixed_point_calibration", 1):
        raise ValueError("请选择手眼计算程序输出的 result.json")
    fit = report["fit"]
    if fit["model"] != "eye_in_hand_single_fixed_point" or fit["position_unit"] != "mm":
        raise ValueError("只支持眼在手上、平移为 mm 的标定结果")
    if fit["robot_euler_order"] not in EULER_ORDERS or fit["camera_unit_assumption"] not in ("mm", "m"):
        raise ValueError("标定结果缺少有效单位或 ABC 约定")
    rigid_matrix(fit["T_tcp_from_camera"])
    if not report["capture_config"]["robot_ip"] or not report.get("assumptions"):
        raise ValueError("标定结果缺少来源或假设记录")
    # The fitting report currently stores tool names in source metadata only.
    # New reports include the tool explicitly; older reports must resolve their
    # hashed source files rather than assume tool0.
    return report


def load_hand_eye(path):
    path = Path(path).resolve()
    if (path.parent / "INCOMPLETE").exists():
        raise ValueError("标定结果尚未完整保存")
    raw = path.read_bytes()
    report = validate_hand_eye(json.loads(raw.decode("utf-8-sig")))
    tool = report.get("tool_name")
    if not tool:
        tools = set()
        source = Path(report["source_folder"]).resolve()
        for entry in report["source_files"]:
            relative = Path(entry["path"])
            if relative.name != "metadata.json": continue
            file = (source / relative).resolve()
            if not file.is_relative_to(source): raise ValueError("标定来源路径无效")
            data = file.read_bytes()
            if hashlib.sha256(data).hexdigest() != entry["sha256"]:
                raise ValueError("标定来源帧已改变，无法核对工具")
            tools.add(json.loads(data.decode("utf-8-sig"))["robot"]["tool_name"])
        if len(tools) != 1: raise ValueError("无法确认标定使用的唯一工具名称，请重新导出计算结果")
        tool = tools.pop()
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(),
            "tool_name": tool, "report": report}


def make_robot_context(calibration, before, after, limits):
    report = validate_hand_eye(calibration["report"])
    if any(not np.isfinite(limits[k]) or limits[k] <= 0 for k in ("max_translation_mm", "max_angle_deg")):
        raise ValueError("前后位姿变化容差必须为有限正数")
    if not isinstance(calibration["tool_name"], str) or not calibration["tool_name"]:
        raise ValueError("标定工具名称无效")
    delta = check_pair(before, after, limits)
    if before["tool_name"] != calibration["tool_name"]:
        raise ValueError("当前工具与手眼标定工具不同，请切回标定时的工具")
    if before["controller_ip"] != report["capture_config"]["robot_ip"]:
        raise ValueError("当前机器人与标定结果来源不一致")
    fit = report["fit"]
    tcp = before["tcp"]
    base_tcp = np.eye(4)
    base_tcp[:3, :3] = robot_rotations([tcp[k] for k in "abc"], fit["robot_euler_order"])
    base_tcp[:3, 3] = [tcp[k] for k in "xyz"]
    base_camera = base_tcp @ rigid_matrix(fit["T_tcp_from_camera"])
    return deepcopy({"format": "camera_robot_context", "schema_version": 1,
        "position_unit": "mm", "robot_before": before, "robot_after": after,
        "pair_limits": limits, "pair_delta": delta, "calibration": calibration,
        "T_tcp_from_camera": fit["T_tcp_from_camera"], "T_base_from_tcp": base_tcp.tolist(),
        "T_base_from_camera": base_camera.tolist(),
        "transform_definition": "p_base_mm = T_base_from_camera @ [p_camera_mm, 1]",
        "synchronization": "TCP before -> SDK capture_2d_and_3d -> TCP after; not hardware synchronized",
        "camera_frame_assumption": "SDK XYZ reference equals the hand-eye feature camera frame; not independently verified",
        "assumptions": report["assumptions"]})


def validate_robot_context(context):
    if (context.get("format"), context.get("schema_version"), context.get("position_unit")) != ("camera_robot_context", 1, "mm"):
        raise ValueError("机器人采集快照格式无效")
    rebuilt = make_robot_context(context["calibration"], context["robot_before"], context["robot_after"], context["pair_limits"])
    for key in ("T_tcp_from_camera", "T_base_from_tcp", "T_base_from_camera"):
        if not np.allclose(rigid_matrix(context[key]), rebuilt[key], atol=1e-7, rtol=1e-9):
            raise ValueError(f"机器人快照与 {key} 不一致")
    return context
