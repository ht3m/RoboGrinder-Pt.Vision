"""Full camera captures with optional read-only EFORT snapshots; worker-owned."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from camera.capture import capture, check, save_capture, valid_xyz
from data_io.robot_context import load_hand_eye, make_robot_context
from ui.views import depth_jet_rgb, display_rgb, normals_rgb


def preview_data(shot):
    """Only arrays/plain data cross to the GUI; no SDK object or temp owner."""
    valid = valid_xyz(shot.xyz_aligned)
    depth_rgb = depth_jet_rgb(shot.depth, np.isfinite(shot.depth) & (shot.depth > 0))
    normal_rgb = normals_rgb(shot.normals_aligned, valid) if shot.normals_aligned is not None else None
    ids = np.flatnonzero(valid)
    total = len(ids)
    if total > 200_000:
        ids = ids[np.linspace(0, total - 1, 200_000, dtype=np.int64)]
    mraw = Path(shot.mraw_cache.name) / "capture.mraw" if shot.mraw_cache else None
    return {"images": [display_rgb(shot.image2d), depth_rgb, display_rgb(shot.aligned_bgr), normal_rgb],
            "cloud_xyz": shot.xyz_aligned.reshape(-1, 3)[ids].copy(),
            "cloud_rgb": shot.aligned_bgr.reshape(-1, 3)[ids, ::-1].copy(),
            "valid_points": total, "display_points": len(ids),
            "mraw_bytes": mraw.stat().st_size if mraw and mraw.is_file() else None,
            "metadata": deepcopy(shot.metadata), "robot_context": deepcopy(shot.robot_context)}


def load_preview(path):
    from data_io.samples import load_sample
    sample = load_sample(path)
    shot = SimpleNamespace(image2d=sample.raw_2d, depth=sample.depth_mm,
                           aligned_bgr=sample.aligned_bgr, xyz_aligned=sample.xyz_aligned_mm,
                           normals_aligned=sample.normals_aligned, metadata=sample.metadata,
                           robot_context=sample.robot_context, mraw_cache=SimpleNamespace(name=str(sample.path)))
    result = preview_data(shot)
    result["folder"] = str(sample.path)
    return result


class CollectionDevices:
    def __init__(self):
        self.camera = self.robot = self.shot = None
        self.saved = False

    def open(self, config):
        self.config = deepcopy(config)
        self.calibration = load_hand_eye(config["hand_eye_path"]) if config["robot_enabled"] else None
        if self.calibration and self.calibration["report"]["capture_config"]["robot_ip"] != config["robot_ip"]:
            raise ValueError("所选标定结果的机器人 IP 与当前设置不同")
        from mecheye.area_scan_3d_camera import Camera
        self.camera = Camera()
        try:
            if config["camera_ip"]:
                target = config["camera_ip"]
            else:
                infos = Camera.discover_cameras()
                if not 0 <= config["camera_index"] < len(infos):
                    raise RuntimeError("未发现指定相机，请检查网络并断开 Viewer")
                target = infos[config["camera_index"]]
            check(self.camera.connect(target), "连接相机")
            if self.calibration:
                from robot.efort import EfortConnection
                self.robot = EfortConnection()
                self.robot.open(config["robot_ip"], config["sdk_dir"])
                initial = self.robot.read()
                make_robot_context(self.calibration, initial, initial, self.config)
        except Exception:
            self.close()
            raise

    def discard(self):
        if self.shot is not None:
            if self.shot.mraw_cache is not None:
                self.shot.mraw_cache.cleanup()
            self.shot = None
        self.saved = False

    def capture(self):
        if self.camera is None: raise RuntimeError("尚未开始采集")
        self.discard()
        readings = {}
        def before():
            readings["before"] = deepcopy(self.robot.read())
        def after():
            readings["context"] = make_robot_context(
                self.calibration, readings["before"], deepcopy(self.robot.read()),
                {k: self.config[k] for k in ("max_translation_mm", "max_angle_deg")})
        try:
            self.shot = capture(self.camera, before_capture=before if self.robot else None,
                                after_capture=after if self.robot else None,
                                export_mraw=self.config.get("export_mraw", True))
            if self.robot:
                self.shot.robot_context = readings["context"]
                self.shot.metadata.setdefault("capture_extras", []).append("robot_context")
            return preview_data(self.shot)
        except Exception:
            self.discard()
            raise

    def save(self, output):
        if self.shot is None: raise ValueError("没有可保存的拍摄结果")
        if self.saved: raise ValueError("本帧已经保存，请重新拍摄")
        previews = {"depth_jet.png": depth_jet_rgb(self.shot.depth, np.isfinite(self.shot.depth) & (self.shot.depth > 0))[..., ::-1]}
        if self.shot.normals_aligned is not None:
            previews["normals_rgb.png"] = normals_rgb(self.shot.normals_aligned, valid_xyz(self.shot.xyz_aligned))[..., ::-1]
        folder = save_capture(self.shot, output, previews)
        self.saved = True
        return folder

    def close(self):
        try:
            self.discard()
        finally:
            try:
                if self.robot is not None: self.robot.close()
            finally:
                self.robot = None
                try:
                    if self.camera is not None: self.camera.disconnect()
                finally:
                    self.camera = None
