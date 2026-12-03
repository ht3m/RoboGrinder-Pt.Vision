"""Synthetic GUI flow; no SDK, camera, robot or network access."""
import os
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication

from tests.unit.test_hand_eye_calibration import synthetic_session
from ui.hand_eye_calibration import CalibrationWindow


app = QApplication.instance() or QApplication([])
for name in ("msyh.ttc", "consola.ttf"):
    QFontDatabase.addApplicationFont(str(Path("C:/Windows/Fonts") / name))
app.setFont(QFont("Microsoft YaHei", 10))


def wait(window):
    deadline = time.monotonic() + 30
    while window.worker is not None:
        app.processEvents()
        time.sleep(.01)
        assert time.monotonic() < deadline, "worker timeout"
    app.processEvents()


with tempfile.TemporaryDirectory() as temp:
    session = synthetic_session(Path(temp) / "captures")
    window = CalibrationWindow(output_root=Path(temp) / "results")
    window.show()
    app.processEvents()
    window.folder.setText(str(session))
    window.load_button.click()
    wait(window)
    assert window.dataset is not None, window.status.text()
    assert window.table.rowCount() == 30
    window.split_button.click()
    assert tuple(map(len, window.split)) == (24, 6)
    window.solve_button.click()
    assert not window.folder.isEnabled()
    assert not window.save_button.isEnabled()
    wait(window)
    assert window.report is not None, window.status.text()
    assert window.report["fit"]["validation_metrics"]["rmse_mm"] < 1
    assert "T_tcp_from_camera" in window.details.toPlainText()
    app.processEvents()
    if os.environ.get("HAND_EYE_CALIBRATION_SCREENSHOT"):
        window.grab().save(os.environ["HAND_EYE_CALIBRATION_SCREENSHOT"])
    window.save_button.click()
    wait(window)
    assert window.saved_folder is not None, window.status.text()
    assert (window.saved_folder / "errors.png").stat().st_size > 1000
    assert not window.save_button.isEnabled()
    window.seed.setValue(99)
    assert window.report is None and window.split is None
    assert not window.solve_button.isEnabled()
    window.ratio.setValue(99)
    window.split_button.click()
    assert window.split is None and "至少" in window.status.text()
    window.ratio.setValue(70)
    window.split_button.click()
    assert tuple(map(len, window.split)) == (21, 9)
    window.unit.setCurrentIndex(1)
    assert window.split is None
    window.unit.setCurrentIndex(0)
    window.euler.setCurrentIndex(1)
    assert window.split is None
    window.euler.setCurrentIndex(0)
    window.folder.setText(str(Path(temp) / "missing"))
    assert window.dataset is None and window.table.rowCount() == 0
    window.load_button.click()
    wait(window)
    assert window.dataset is None and "失败" in window.status.text()
    window.folder.setText(str(session))
    window.load_button.click()
    wait(window)
    window.split_button.click()
    window.solve_button.click()
    window.close()
    assert window._closing
    wait(window)
    assert not window.isVisible()
    assert "mecheye" not in sys.modules and "efort_api" not in sys.modules
print("hand-eye calibration GUI smoke: PASS")
