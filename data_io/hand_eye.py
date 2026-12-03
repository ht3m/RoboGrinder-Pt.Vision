"""Append-only hand_eye_capture v1 sessions, distinct from RGB-D samples."""
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
from uuid import uuid4

import cv2

from camera.hand_eye import check_pair, utc_now, validate_config
from project_paths import HAND_EYE_CAPTURES


def create_session(config, root=None):
    validate_config(config)
    root = Path(root) if root is not None else HAND_EYE_CAPTURES
    root.mkdir(parents=True, exist_ok=True)
    folder = root / (datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:8])
    folder.mkdir()
    (folder / "session.json").write_text(json.dumps({
        "format": "hand_eye_session", "schema_version": 1,
        "created_at_utc": utc_now(), "config": deepcopy(config),
    }, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return folder


def list_frames(session):
    return sorted((p for p in Path(session).glob("frame_*") if p.is_dir()
                   and (p / "metadata.json").is_file() and (p / "recognition.png").is_file()
                   and not (p / "INCOMPLETE").exists()),
                  key=lambda p: p.name)


def save_frame(session, frame):
    """UUID prevents a second save of a capture, including direct caller retries.

    Failed staging folders remain for diagnosis; only renamed folders count.
    """
    frame.validate()
    session = Path(session)
    config = json.loads((session / "session.json").read_text(encoding="utf-8"))
    if (config.get("format"), config.get("schema_version")) != ("hand_eye_session", 1):
        raise ValueError("不是受支持的手眼采集批次")
    if config["config"] != frame.config:
        raise ValueError("帧配置与批次不同，禁止保存")
    final = session / ("frame_" + frame.frame_id)
    if final.exists():
        raise FileExistsError("此帧已保存，不能重复保存")
    staging = session / (".pending_" + frame.frame_id + "_" + uuid4().hex[:8])
    staging.mkdir()
    marker = staging / "INCOMPLETE"
    marker.touch()
    ok, encoded = cv2.imencode(".png", frame.image_bgr)
    if not ok:
        raise OSError("识别结果图编码失败")
    encoded.tofile(staging / "recognition.png")
    metadata = {
        "format": "hand_eye_capture", "schema_version": 1,
        "frame_id": frame.frame_id, "index": len(list_frames(session)) + 1,
        "started_at_utc": frame.started_at_utc, "completed_at_utc": frame.completed_at_utc,
        "saved_at_utc": utc_now(), "duration_s": frame.duration_s,
        "config": deepcopy(frame.config),
        "board": {"feature": "first_detected_corner", "xyz": list(frame.board_xyz),
                  "coordinate_frame": "sdk_raw_unverified", "unit": None,
                  "source": "MechEye HandEyeCalibration.extract_current_image_first_corner"},
        "robot": deepcopy(frame.tcp_before), "robot_after": deepcopy(frame.tcp_after),
        "pair_delta": check_pair(frame.tcp_before, frame.tcp_after, frame.config),
        "synchronization": "sequential_tcp_before_recognition_corner_tcp_after",
        "files": {"recognition": "recognition.png", "image_color_order": "BGR"},
    }
    (staging / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False,
                                                     indent=2, allow_nan=False), encoding="utf-8")
    marker.unlink()
    # On Windows rename refuses existing destinations, including concurrent duplicate saves.
    staging.rename(final)
    return final
