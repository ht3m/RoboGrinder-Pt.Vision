"""Synthetic paired collection, storage, worker affinity, failure and close tests."""
import os
from pathlib import Path
import sys
import tempfile
import threading
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QFontDatabase, QFont
from camera.hand_eye import capture_pair
from data_io.hand_eye import save_frame, list_frames
from tests.unit.test_hand_eye import tcp
from ui.hand_eye import create_window

app = QApplication.instance() or QApplication([])
if Path("C:/Windows/Fonts/msyh.ttc").exists():
    QFontDatabase.addApplicationFont("C:/Windows/Fonts/msyh.ttc")
    QFontDatabase.addApplicationFont("C:/Windows/Fonts/consola.ttf")
    app.setFont(QFont("Microsoft YaHei", 10))
instances = []
release = threading.Event()
entered = threading.Event()


class FakeDevices:
    def __init__(self):
        self.owner = threading.get_ident()
        self.closed = False
        self.calls = 0
        self.delay = False
        self.fail = False
        instances.append(self)

    def open(self, config):
        assert self.owner == threading.get_ident()
        self.config = config

    def capture(self):
        assert self.owner == threading.get_ident()
        self.calls += 1
        if self.delay:
            entered.set()
            assert release.wait(10)
        if self.fail:
            raise RuntimeError("simulated recognition failure")
        image = np.full((600, 900, 3), (65, 70, 75), np.uint8)
        cv2.rectangle(image, (170, 70), (750, 530), (225, 225, 225), -1)
        for y in range(125, 500, 65):
            for x in range(230, 730, 70):
                cv2.circle(image, (x, y), 16, (35, 35, 35), -1)
                cv2.drawMarker(image, (x, y), (0, 220, 0), cv2.MARKER_CROSS, 15, 2)
        cv2.putText(image, "SYNTHETIC TEST", (35, 570), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 240, 240), 2)
        return capture_pair(lambda: (image, (120.25, -45.4, 725.6)), tcp, self.config)

    def close(self):
        assert self.owner == threading.get_ident()
        self.closed = True


def wait_until(predicate, timeout=10):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert predicate(), "GUI timed out"
    app.processEvents()


save_attempts = []


def save_with_failure(*args):
    save_attempts.append(1)
    if len(save_attempts) == 2:
        raise OSError("simulated disk failure")
    return save_frame(*args)


with tempfile.TemporaryDirectory() as folder:
    window = create_window(FakeDevices, folder, save_with_failure)
    window.show()
    app.processEvents()
    assert not instances and not window.capture_button.isEnabled()
    window.begin_button.click()
    assert not instances and "型号" in window.status.text()
    window.board.setCurrentIndex(window.board.findData("BDB-5"))
    window.mounting.setCurrentIndex(window.mounting.findData("eye_to_hand"))
    window.begin_button.click()
    window.begin_session()
    wait_until(lambda: window.busy is None)
    assert window.active and len(instances) == 1
    device = instances[0]
    assert device.owner != threading.get_ident()
    assert not window.settings.isEnabled()
    window.capture_button.click()
    window.capture_current()
    wait_until(lambda: window.busy is None)
    assert device.calls == 1 and window.save_button.isEnabled()
    assert "120.250000" in window.board_coords.text()
    window.save_button.click()
    window.save_current()
    wait_until(lambda: window.busy is None)
    assert window.saved_count == 1 and len(save_attempts) == 1
    window.save_current()
    assert len(save_attempts) == 1
    device.fail = True
    window.capture_button.click()
    assert window.frame is None and "—" in window.tcp_coords.text()
    wait_until(lambda: window.busy is None)
    assert window.frame is None and not window.save_button.isEnabled()
    assert window.saved_count == 1
    device.fail = False
    window.capture_button.click()
    wait_until(lambda: window.busy is None)
    second_id = window.frame.frame_id
    window.save_button.click()
    wait_until(lambda: window.busy is None)
    assert window.saved_count == 1 and window.save_button.isEnabled()
    assert window.frame.frame_id == second_id
    window.save_button.click()
    wait_until(lambda: window.busy is None)
    assert window.saved_count == 2 and len(list_frames(window.session)) == 2
    if os.environ.get("HAND_EYE_SCREENSHOT"):
        window.grab().save(os.environ["HAND_EYE_SCREENSHOT"])
    window.stop_button.click()
    wait_until(lambda: window.busy is None)
    assert device.closed and not window.active and window.saved_count == 2
    window.begin_button.click()
    wait_until(lambda: window.busy is None)
    assert window.saved_count == 0 and len(instances) == 2
    instances[-1].delay = True
    window.capture_button.click()
    wait_until(entered.is_set)
    window.close()
    assert window.closing and window.isVisible()
    release.set()
    wait_until(lambda: not window.worker.isRunning())
    wait_until(lambda: not window.isVisible())
    assert instances[-1].closed

print("PASS: explicit start, paired capture, no duplicate saves, retry, frame count, thread affinity, stop and close")


class FailedOpen(FakeDevices):
    def open(self, config):
        super().open(config)
        raise RuntimeError("simulated connect failure")


with tempfile.TemporaryDirectory() as folder:
    failed = create_window(FailedOpen, folder)
    failed.board.setCurrentIndex(1)
    failed.mounting.setCurrentIndex(1)
    failed.show()
    failed.begin_button.click()
    wait_until(lambda: failed.busy is None)
    assert instances[-1].closed and not failed.active
    assert not list(Path(folder).iterdir())
    assert failed.begin_button.isEnabled() and not failed.capture_button.isEnabled()
    failed.close()
    wait_until(lambda: not failed.worker.isRunning())
    wait_until(lambda: not failed.isVisible())
print("PASS: failed start disconnects and creates no batch")
