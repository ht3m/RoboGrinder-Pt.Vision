"""Offscreen import/switch/SAM/VLM smoke test with synthetic inputs and fake models."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from PIL import Image
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ui import lab
from data_io.samples import Sample


temporary = tempfile.TemporaryDirectory()
root = Path(temporary.name)
lab.LAB_SETTINGS = root / "settings.ini"
photos = root / "手机相册"
photos.mkdir()
image = np.full((60, 80, 3), 80, np.uint8)
for name in ("a.jpg", "b.png"):
    Image.fromarray(image).save(photos / name)
xyz = np.zeros((60, 80, 3), np.float32)
xyz[..., 2] = 800
valid = np.ones((60, 80), bool)
capture = Sample(Path("camera_sample"), image, image, xyz[..., 2], xyz, valid, xyz, valid, {}, {}, {})
lab.list_samples = lambda _root: [capture.path]
lab.load_sample = lambda _path: capture
lab.create_predictor = lambda *_args: object()


def fake_sam(bgr, positive, negative, box, **kwargs):
    assert bgr.shape == image.shape and (positive or box)
    mask = np.zeros((1, *bgr.shape[:2]), bool)
    mask[:, 10:40, 10:50] = True
    return SimpleNamespace(masks=mask, scores=np.array([0.9]))


def fake_vlm(bgr, *_args, **_kwargs):
    assert bgr.shape == image.shape
    return {"text": '{"coordinate_system":"pixel","objects":[{"label":"box","bbox":[10,10,50,40]}]}',
            "finish_reason": "stop", "usage": {}}


lab.run_sam2 = fake_sam
lab.request_vlm = fake_vlm
QMessageBox.information = lambda *_args: QMessageBox.Ok
warnings = []
QMessageBox.warning = lambda *args: warnings.append(args[-1])
original_exec = QApplication.exec
sys.argv = [sys.argv[0], "--images-2d", str(root / "library"), "--results", str(root / "results")]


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
                assert window.tabs.isTabVisible(1) and window.route.model().item(1).isEnabled()
                window.route.setCurrentIndex(1)
                window.source_kind.setCurrentIndex(1)
            elif stage == 1:
                assert window.sample is None and window.samples.count() == 0
                assert window.aligned_view.base_rgb is None and window.route.currentIndex() == 0
                assert not window.route.model().item(1).isEnabled()
                QFileDialog.getOpenFileNames = lambda *_args: ([], "")
                window.import_button.click()  # Cancel leaves library and UI unchanged.
                assert window.reader is None
                QFileDialog.getOpenFileNames = lambda *_args: ([str(p) for p in photos.iterdir()], "")
                window.import_button.click()
                assert not window.source_kind.isEnabled() and not window.import_button.isEnabled()
            elif stage == 2:
                assert window.samples.count() == 2 and not window.sample.has_depth
                assert [window.tabs.isTabVisible(i) for i in range(4)] == [True, False, False, False]
                assert not window.plane_button.isEnabled()
                window._run_plane()
                assert window.reader is None
                window.models.addItem("fake", SimpleNamespace(checkpoint=Path("fake"), config="fake"))
                window._add_prompt(("positive", (20, 20)))
                window._run_sam2()
            elif stage == 3:
                assert window.aligned_view.mask.sum() == 1200
                assert "纯 2D" in window.sam_info.text()
                window._save_current_result()
                meta = json.loads(next((root / "results").rglob("metadata.json")).read_text(encoding="utf-8"))
                assert meta["schema_version"] == 2 and meta["metrics"]["valid_3d_points"] is None
                window.route.setCurrentIndex(2)
                assert window.tabs.isTabVisible(window.tabs.indexOf(window.vlm_panel.response_view))
                assert not window.tabs.isTabVisible(window.tabs.indexOf(window.depth_view))
                window.vlm_panel.mode.setCurrentIndex(1)
                window.vlm_panel.url.setText("https://example.test/v1")
                window.vlm_panel.key.setText("fake")
                window.vlm_panel.prompt.setPlainText("box")
                window._run_vlm()
            elif stage == 4:
                assert window.vlm_panel.selected_prompt is not None
                window._save_vlm()
                window._run_sam2()
            elif stage == 5:
                assert window.sam_result is not None
                window._save_current_result()
                window.samples.setCurrentRow(1)
            elif stage == 6:
                assert window.sam_result is None and window.vlm_panel.reply is None
                assert window.aligned_view.mask is None and window.aligned_view.box is None
                window.source_kind.setCurrentIndex(0)
            elif stage == 7:
                assert window.sample is capture and window.tabs.isTabVisible(1) and window.tabs.isTabVisible(2)
                assert window.route.model().item(1).isEnabled() and window.plane_button.isEnabled()
                QFileDialog.getExistingDirectory = lambda *_args: str(photos)
                window.import_folder_button.click()
            elif stage == 8:
                assert window.source_kind.currentIndex() == 1 and window.samples.count() == 4
                assert not window.sample.has_depth
                assert (root / "library" / "a_01.jpg").exists()
                broken = root / "library" / "z_broken.jpg"
                broken.write_bytes(b"invalid")
                window.refresh_samples()
            elif stage == 9:
                window.samples.setCurrentRow(4)
            else:
                assert window.sample is None and window.aligned_view.base_rgb is None
                assert window.sam_result is None and window.vlm_panel.reply is None
                assert not window.save_button.isEnabled()
                assert "失败" in window.statusBar().currentMessage()
                assert len(list((root / "results").rglob("metadata.json"))) == 2
                assert not warnings
                print("Image GUI passed: file/folder import, cancel, collision, camera/2D switching, manual SAM, VLM->SAM, save, failed load reset", flush=True)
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
