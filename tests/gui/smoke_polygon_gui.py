"""Offscreen polygon clicks -> generated negatives -> fake SAM -> saved metadata."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ui import lab
from data_io.samples import Sample
from data_io.images import ImageSample

temporary = tempfile.TemporaryDirectory()
root = Path(temporary.name)
lab.LAB_SETTINGS = root / "settings.ini"
image = np.full((120, 160, 3), 60, np.uint8)
v, u = np.mgrid[:120, :160]
xyz = np.stack((u, v, np.full_like(u, 800)), axis=-1).astype(np.float32)
valid = np.ones((120, 160), bool)
capture = Sample(Path("synthetic"), image, image, xyz[..., 2], xyz, valid, xyz, valid, {}, {}, {})
photo = ImageSample(Path("phone.png"), image, {"sha256": "synthetic"})
lab.list_samples = lambda _root: [capture.path]
lab.load_sample = lambda _path: capture
lab.create_predictor = lambda *_args: object()
calls = []


def fake_sam(bgr, positive, negative, box, **kwargs):
    calls.append((list(positive), list(negative), box))
    mask = np.zeros((1, *bgr.shape[:2]), bool)
    mask[:, 35:85, 55:105] = True
    return SimpleNamespace(masks=mask, scores=np.array([0.9]))


lab.run_sam2 = fake_sam
QMessageBox.information = lambda *_args: QMessageBox.Ok
original_exec = QApplication.exec
sys.argv = [sys.argv[0], "--images-2d", str(root / "images"), "--results", str(root / "results")]
vertices = [(80, 10), (140, 60), (80, 110), (20, 60)]


def inspected_exec(app):
    stage = 0

    def check():
        nonlocal stage
        window = next(w for w in app.topLevelWidgets() if w.windowTitle() == "Mech-Eye 离线测试平台")
        try:
            if window.reader is not None:
                QTimer.singleShot(50, check)
                return
            if stage == 0:
                assert window.sample is capture
                window.models.addItem("fake", SimpleNamespace(checkpoint=Path("fake"), config="fake"))
                window.prompt_tool.setCurrentIndex(3)
                for u, v in vertices:
                    view = window.aligned_view
                    pix = view.pixmap()
                    position = QPoint(round((view.width()-pix.width())/2 + (u+0.5)*pix.width()/160),
                                      round((view.height()-pix.height())/2 + (v+0.5)*pix.height()/120))
                    QTest.mouseClick(view, Qt.LeftButton, pos=position)
                assert window._polygon_vertices() == vertices
                window._run_sam2()
                assert not calls and "闭合" in window.sam_info.text()
                window.close_polygon_button.click()
                assert window.polygon_box == (20, 10, 140, 110)
                assert len(window.auto_negative) == 16
                window.auto_negative_enabled.setChecked(False)
                assert window._prompt_parts() == ([], [], (20, 10, 140, 110))
                window.auto_negative_enabled.setChecked(True)
                window.negative_count.setValue(8)
                window.negative_margin.setValue(8)
                window.prompt_tool.setCurrentIndex(0)
                window._add_prompt(("positive", (80, 60)))
                window._add_prompt(("negative", (0, 0)))
                assert len(window._prompt_parts()[1]) == 9
                window._run_sam2()
                assert not window.sam_panel.isEnabled()
            elif stage == 1:
                assert calls[-1][0] == [(80, 60)] and len(calls[-1][1]) == 9
                assert window.aligned_view.polygon_closed and window.aligned_view.mask is not None
                window._save_current_result()
                meta = json.loads(next((root / "results").rglob("metadata.json")).read_text(encoding="utf-8"))
                assert meta["parameters"]["polygon"]["vertices_uv"] == [list(p) for p in vertices]
                assert meta["parameters"]["polygon"]["negative_count_limit"] == 8
                assert len(meta["parameters"]["negative_points_uv"]) == 9
                window.grab().save(str(Path(tempfile.gettempdir()) / "camera_polygon_smoke.png"))
                window.negative_count.setValue(4)
                assert window.sam_result is None and not window.save_button.isEnabled()
                window._undo_prompt()  # Manual negative
                window._undo_prompt()  # Manual positive
                window._undo_prompt()  # Closing operation
                assert not window._polygon_closed() and not window.auto_negative and window.polygon_box is None
                window._clear_prompts()
                for point in [(20, 20), (100, 100), (20, 100), (100, 20)]:
                    window._add_prompt(("vertex", point))
                window._close_polygon()
                assert not window._polygon_closed() and "自交" in window.polygon_info.text()
                window._clear_sample()
                window._sample_ready(photo)
                assert not window._polygon_vertices()
                for point in vertices:
                    window._add_prompt(("vertex", point))
                window._close_polygon()
                window.auto_negative_enabled.setChecked(False)
                window._run_sam2()
            else:
                assert calls[-1] == ([], [], (20, 10, 140, 110))
                assert "纯 2D" in window.sam_info.text()
                window._save_current_result()
                window._add_prompt(("box", (10, 10, 30, 30)))
                assert not window._polygon_vertices() and not window.auto_negative
                assert window._prompt_parts()[2] == (10, 10, 30, 30)
                print("Polygon GUI passed: mouse vertices, closing, auto toggle/parameters, manual points, save, stale mask reset, undo, self-intersection, 2D/RGB-D", flush=True)
                window.close()
                app.exit(0)
                return
            stage += 1
            QTimer.singleShot(50, check)
        except Exception:
            import traceback
            traceback.print_exc()
            window.close()
            app.exit(1)

    QTimer.singleShot(50, check)
    QTimer.singleShot(30_000, lambda: app.exit(2))
    return original_exec()


QApplication.exec = inspected_exec
lab.main()
