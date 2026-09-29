"""QT_QPA_PLATFORM=offscreen python tests/gui/smoke_parameter_gui.py (fake camera)."""
import copy
from pathlib import Path
import sys
import tempfile
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from PySide6.QtCore import QTimer
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import QApplication
from ui.parameters import ParameterWindow


rows = [dict(name="PointCloudSurfaceSmoothing", kind="enum", value=0, writable=True,
             description="表面平滑：减小点云表面的深度波动。", error="", limits={},
             options={"Off": 0, "Weak": 1, "Normal": 2, "Strong": 3}),
        dict(name="Scan2DExposureTime", kind="float", value=10.0, writable=True,
             description="2D 曝光时间；切换曝光模式后可写状态可能变化。", error="",
             limits={"min": 0.1, "max": 999.0, "unit": "ms"}, options={}),
        dict(name="DepthRange", kind="range", value={"min": 500, "max": 3000}, writable=True,
             description="深度范围，单位 mm。", error="", limits={}, options={}),
        dict(name="Unavailable", kind="int", value=None, writable=False,
             description="依赖模式的参数。", error="当前模式不可读", limits={}, options={})]


class FakeSession:
    def __init__(self):
        self.camera = Mock()
        self.writes = []

    def snapshot(self):
        return dict(groups=["default", "calib", "experiment"], current="experiment", specs=copy.deepcopy(rows))

    def write(self, group, spec, text):
        self.writes.append((group, spec["name"], text))
        rows[0]["value"] = 3


app = QApplication([])
font_path = Path("C:/Windows/Fonts/msyh.ttc")
if font_path.exists():
    QFontDatabase.addApplicationFont(str(font_path))
window = ParameterWindow()
fake = FakeSession()
window.session = fake
snapshot = fake.snapshot()
snapshot["current"] = "default"
window.apply_snapshot(snapshot)
assert not window.delete_button.isEnabled()
assert not window.apply_button.isEnabled()
window.apply_snapshot(fake.snapshot())
window.show()
window.update_controls()
assert window.apply_button.isEnabled()
window.choice.setCurrentIndex(window.choice.findData(3))
window.chinese.setChecked(True)
assert window.table.item(0, 0).text() == "表面平滑"
assert "Weak" in window.description.toPlainText() and "Normal" in window.description.toPlainText()
assert window.choice.currentData() == 3
window.chinese.setChecked(False)
assert window.table.item(0, 0).text() == "PointCloudSurfaceSmoothing"
assert window.choice.currentData() == 3
window.table.selectRow(1)
window.value.setPlainText("12.5")
window.chinese.setChecked(True)
assert window.value.toPlainText() == "12.5"
window.table.selectRow(0)
window.choice.setCurrentIndex(window.choice.findData(3))
window.apply_parameter()


def done():
    if window.worker:
        QTimer.singleShot(50, done)
        return
    try:
        assert fake.writes == [("experiment", "PointCloudSurfaceSmoothing", "3")]
        assert window.choice.currentData() == 3
        window.search.setText("Exposure")
        assert window.table.isRowHidden(0) and not window.table.isRowHidden(1)
        window.search.clear()
        window.search.setText("表面平滑")
        assert not window.table.isRowHidden(0) and window.table.isRowHidden(1)
        window.search.clear()
        path = Path(tempfile.gettempdir()) / "camera_parameter_gui_smoke.png"
        window.grab().save(str(path))
        print("Fake-camera GUI smoke passed; screenshot:", path, flush=True)
        window.close()
        fake.camera.disconnect.assert_called_once()
        app.exit(0)
    except Exception as exc:
        print(repr(exc), flush=True)
        app.exit(1)


QTimer.singleShot(50, done)
QTimer.singleShot(10000, lambda: app.exit(2))
sys.exit(app.exec())
