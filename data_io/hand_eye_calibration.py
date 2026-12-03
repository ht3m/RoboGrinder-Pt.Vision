"""Read paired captures strictly; save calibration reports outside raw captures."""
from dataclasses import dataclass
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np

from camera.hand_eye import check_pair, validate_config
from project_paths import CAPTURES, RESULTS


@dataclass
class CalibrationDataset:
    folder: Path
    config: dict
    frames: list
    points: np.ndarray
    tcp: np.ndarray
    source_files: list
    ignored_pending: int


def load_dataset(folder):
    folder = Path(folder).resolve()
    sources = []
    def read(path):
        raw = path.read_bytes()
        sources.append({"path": str(path.relative_to(folder)), "sha256": hashlib.sha256(raw).hexdigest()})
        return json.loads(raw.decode("utf-8-sig"))
    session = read(folder / "session.json")
    if (session.get("format"), session.get("schema_version")) != ("hand_eye_session", 1):
        raise ValueError("请选择含 session.json 的手眼采集批次文件夹")
    config = session["config"]
    validate_config(config)
    if config["mounting_mode"] != "eye_in_hand":
        raise ValueError("当前求解器仅支持眼在手上、相机随 TCP 运动且标定板固定的采集")
    frames, identities, indices, tools, board_definitions = [], set(), set(), set(), set()
    for path in sorted(folder.glob("frame_*")):
        if not path.is_dir() or (path / "INCOMPLETE").exists() or not (path / "recognition.png").is_file():
            raise ValueError(f"存在不完整帧：{path.name}，请检查原始采集")
        row = read(path / "metadata.json")
        if (row.get("format"), row.get("schema_version")) != ("hand_eye_capture", 1):
            raise ValueError(f"帧格式不支持：{path.name}")
        fid, index = row["frame_id"], row["index"]
        if str(UUID(fid)) != fid or path.name != "frame_" + fid or fid in identities:
            raise ValueError("帧 UUID 不合法或重复")
        if not isinstance(index, int) or isinstance(index, bool) or index < 1 or index in indices:
            raise ValueError("帧序号无效或重复")
        if row["config"] != config or row["robot"]["controller_ip"] != config["robot_ip"]:
            raise ValueError("批次与帧配置不一致")
        board = row["board"]
        if board.get("feature") != "first_detected_corner":
            raise ValueError("需要同一首个特征点数据")
        if board.get("unit") not in (None, "mm", "m"):
            raise ValueError("不支持的板坐标单位")
        board_definitions.add((board.get("unit"), board.get("coordinate_frame")))
        point = np.asarray(board["xyz"], float)
        if point.shape != (3,) or not np.isfinite(point).all() or not point.any():
            raise ValueError("板坐标无效")
        check_pair(row["robot"], row["robot_after"], config)
        tools.add(row["robot"]["tool_name"])
        identities.add(fid)
        indices.add(index)
        frames.append(row)
    if len(tools) > 1:
        raise ValueError("批次内工具名称不一致")
    if len(board_definitions) > 1:
        raise ValueError("批次内板坐标单位或坐标系不一致")
    if len(frames) < 9:
        raise ValueError(f"只有 {len(frames)} 帧，至少需要 9 帧（6 计算 + 3 验证）")
    frames.sort(key=lambda x: x["index"])
    points = np.array([r["board"]["xyz"] for r in frames], float)
    tcp = np.array([[r["robot"]["tcp"][axis] for axis in "xyzabc"] for r in frames], float)
    points.setflags(write=False)
    tcp.setflags(write=False)
    return CalibrationDataset(folder, config, frames, points, tcp, sources, len(list(folder.glob(".pending_*"))))


def make_report(dataset, fit, train_fraction, seed):
    return {"format": "hand_eye_fixed_point_calibration", "schema_version": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "source_folder": str(dataset.folder),
            "source_files": dataset.source_files, "capture_config": dataset.config,
            "tool_name": dataset.frames[0]["robot"]["tool_name"],
            "frame_ids": [r["frame_id"] for r in dataset.frames],
            "capture_indices": [r["index"] for r in dataset.frames],
            "split": {"train_fraction": train_fraction, "seed": seed,
                      "algorithm": "numpy.default_rng(seed).permutation, floor(N*fraction)",
                      "train_frame_ids": [dataset.frames[i]["frame_id"] for i in fit["train_indices"]],
                      "validation_frame_ids": [dataset.frames[i]["frame_id"] for i in fit["validation_indices"]]},
            "assumptions": {"fixed_target_and_camera_rigid_to_tcp": True,
                            "same_physical_feature_all_frames": True,
                            "camera_coordinates_and_unit_verified": False,
                            "euler_mapping_verified_on_controller": False},
            "fit": fit}


def save_report(report, plot_png=None, root=None):
    root = Path(root) if root is not None else RESULTS / "hand_eye_calibration"
    source = Path(report["source_folder"]).resolve()
    if root.resolve().is_relative_to(source) or root.resolve().is_relative_to(CAPTURES.resolve()):
        raise ValueError("计算结果不能写入原始采集批次")
    folder = root / (datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:8])
    folder.mkdir(parents=True)
    marker = folder / "INCOMPLETE"
    marker.touch()
    (folder / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    fit = report["fit"]
    train = set(fit["train_indices"])
    with (folder / "frame_errors.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["capture_index", "frame_id", "set", "dx_mm", "dy_mm", "dz_mm", "distance_mm"])
        for i, (fid, index) in enumerate(zip(report["frame_ids"], report["capture_indices"])):
            writer.writerow([index, fid, "train" if i in train else "validation", *fit["errors_base_mm"][i], fit["error_norms_mm"][i]])
    if plot_png is not None:
        (folder / "errors.png").write_bytes(plot_png)
    marker.unlink()
    return folder
