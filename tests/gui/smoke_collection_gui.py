"""Offline full camera collection UI flow using mock captures and real IO."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import QApplication

from camera.collection import CollectionDevices, preview_data
from tests.unit.test_capture_io import sample
from tests.unit.test_collection import context
from ui.collection import create_window

app = QApplication.instance() or QApplication([])
QFontDatabase.addApplicationFont("C:/Windows/Fonts/msyh.ttc")
events = []
backends = []


class FakeDevices(CollectionDevices):
    fail_capture = False
    fail_save = False

    def record(self, op): events.append((op, threading.get_ident()))

    def open(self, settings):
        self.config = settings.copy()
        backends.append(self)
        self.record("open")

    def capture(self):
        self.record("capture")
        self.discard()
        time.sleep(.04)
        if self.fail_capture: raise RuntimeError("mock capture failure")
        shot = self.shot = sample()
        h, w = 200, 300
        v, u = np.mgrid[:h, :w]
        shot.image2d = np.stack([u % 256, v % 256, (u + v) % 256], axis=-1).astype(np.uint8)
        shot.aligned_bgr = shot.image2d.copy()
        shot.depth = (800 + u / 5 + v / 4).astype(np.float32)
        shot.xyz_aligned = np.stack([u - w/2, v - h/2, shot.depth], axis=-1).astype(np.float32)
        shot.xyz_depth = shot.xyz_aligned.copy()
        shot.normals_aligned = np.stack([u / w, v / h, np.ones_like(u)], axis=-1).astype(np.float32)
        shot.curvature_aligned = np.zeros((h, w), np.float32)
        if self.config["export_mraw"]:
            shot.mraw_cache = TemporaryDirectory()
            (Path(shot.mraw_cache.name) / "capture.mraw").write_bytes(b"mock MRAW")
        shot.robot_context = context()
        shot.metadata["capture_options"] = {"export_mraw": self.config["export_mraw"]}
        shot.metadata["capture_extras"] = ["normals_aligned", "robot_context"] + (["mraw"] if self.config["export_mraw"] else [])
        return preview_data(shot)

    def save(self, path):
        self.record("save")
        if self.fail_save: raise OSError("mock disk full")
        return super().save(path)

    def close(self):
        self.record("close")
        super().close()


def wait(window, closed=False):
    deadline = time.monotonic() + 30
    while (window.worker.isRunning() if closed else window.busy):
        app.processEvents()
        time.sleep(.01)
        assert time.monotonic() < deadline
    app.processEvents()


with TemporaryDirectory() as root:
    w = create_window(output_root=root, backend_factory=FakeDevices)
    w.show()
    app.processEvents()
    assert events == []
    w.start_button.click(); wait(w)
    assert not w.save_mraw.isEnabled()
    assert backends[-1].config["export_mraw"]
    w.capture_button.click(); wait(w)
    assert w.current is not None and w.unsaved, w.status.text()
    assert w.current["images"][3] is not None
    assert "T_base_from_camera" in w.details.toPlainText()
    w.tabs.setCurrentIndex(4)
    app.processEvents()
    assert w.plotter is not None
    w.tabs.setCurrentIndex(3)
    app.processEvents()
    if os.environ.get("COLLECTION_SCREENSHOT"):
        w.grab().save(os.environ["COLLECTION_SCREENSHOT"])
    backends[-1].fail_save = True
    w.save_button.click(); wait(w)
    assert w.count == 0 and w.save_button.isEnabled()
    backends[-1].fail_save = False
    w.save_button.click(); wait(w)
    saved = w.saved_folder
    assert saved and (saved / "robot_context.json").exists()
    assert w.count == 1 and not w.save_button.isEnabled()
    backends[-1].fail_capture = True
    w.capture_button.click(); wait(w)
    assert w.current is None and not w.save_button.isEnabled()
    backends[-1].fail_capture = False
    w.capture_button.click(); wait(w)
    w.save_button.click(); wait(w)
    assert w.count == 2
    w.stop_button.click(); wait(w)
    assert not w.connected
    assert w.save_mraw.isEnabled()
    w.load_sample(saved); wait(w)
    assert w.current["robot_context"] and not w.save_button.isEnabled()
    w.load_sample(Path(root) / "missing"); wait(w)
    assert w.current is None and "失败" in w.status.text()
    w.save_mraw.setChecked(False)
    w.start_button.click(); wait(w)
    w.capture_button.click(); wait(w)
    assert w.current["mraw_bytes"] is None
    assert "MRAW 已关闭" in w.summary.text()
    w.save_button.click(); wait(w)
    without_raw = w.saved_folder
    assert not (without_raw / "capture.mraw").exists()
    assert (without_raw / "robot_context.json").exists()
    w.stop_button.click(); wait(w)
    w.load_sample(without_raw); wait(w)
    assert w.current["images"][3] is not None
    assert "MRAW 已关闭" in w.summary.text()
    w.start_button.click(); wait(w)
    w.capture_button.click()
    w.close(); wait(w, closed=True)
    assert not w.isVisible()
    assert len({tid for _, tid in events}) == 1
    assert events[-1][0] == "close"
print("full collection GUI smoke: PASS")
