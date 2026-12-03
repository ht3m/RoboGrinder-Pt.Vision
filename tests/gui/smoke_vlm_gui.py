"""QT_QPA_PLATFORM=offscreen python tests/gui/smoke_vlm_gui.py.

Synthetic image/XYZ and injected VLM/SAM: no credentials, network or camera.
"""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication, QLineEdit, QMessageBox

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ui import lab as lab_app
from data_io.samples import Sample

height, width = 241, 321
image = np.full((height, width, 3), 50, np.uint8)
image[40:181, 30:151] = [40, 100, 220]
image[60:201, 200:291] = [180, 150, 30]
v, u = np.mgrid[:height, :width]
xyz = np.stack((u, v, np.full_like(u, 800)), axis=-1).astype(np.float32)
valid = np.ones((height, width), bool)
sample = Sample(Path("synthetic_sample"), image, image, xyz[..., 2], xyz, valid, xyz, valid, {}, {}, {})
calls = []
predictions = []


def fake_vlm(_image, prompt, url, model, key, **kwargs):
    calls.append(prompt)
    assert _image is image and key == "fake-secret"
    if "触发失败" in prompt:
        raise RuntimeError("模拟服务不可用")
    if '"quad"' in prompt:
        text = '{"coordinate_system":"normalized_1000","objects":[{"label":"坡口","quad":[[500,100],[900,500],[500,900],[100,500]]}]}'
    elif '"bbox"' in prompt:
        content = {"coordinate_system": "normalized_1000", "objects": [
            {"label": "红色盒子", "bbox": [100, 200, 450, 750]},
            {"label": "蓝色盒子", "bbox": [650, 250, 900, 800]}]}
        text = json.dumps(content, ensure_ascii=False)
    elif '"point"' in prompt:
        text = '{"coordinate_system":"normalized_1000","objects":[{"label":"红色盒子","point":[250,500]}]}'
    else:
        text = "桌面上有两个颜色不同的盒子。"
    return {"text": text, "finish_reason": "stop", "usage": {"total_tokens": 100}}


class FakePredictor:
    def set_image(self, rgb):
        self.shape = rgb.shape[:2]

    def predict(self, **kwargs):
        predictions.append(kwargs)
        mask = np.zeros((1, *self.shape), dtype=bool)
        if kwargs["box"] is not None:
            x0, y0, x1, y1 = kwargs["box"].astype(int)
        else:
            x, y = kwargs["point_coords"][0].astype(int)
            assert kwargs["point_labels"].tolist() == [1]
            x0, y0, x1, y1 = x - 15, y - 15, x + 15, y + 15
        mask[0, y0:y1 + 1, x0:x1 + 1] = True
        return mask, np.array([0.9]), None


lab_app.request_vlm = fake_vlm
lab_app.create_predictor = lambda *_args: FakePredictor()
lab_app.list_samples = lambda _root: [sample.path]
lab_app.load_sample = lambda _path: sample
QMessageBox.information = lambda *_args: QMessageBox.Ok
original_exec = QApplication.exec
original_init = QApplication.__init__
results = tempfile.TemporaryDirectory()
lab_app.LAB_SETTINGS = Path(results.name) / "settings.ini"
sys.argv = [sys.argv[0], "--results", results.name, "--max-points", "5000"]


def initialized_app(app, *args, **kwargs):
    original_init(app, *args, **kwargs)
    QFontDatabase.addApplicationFont("C:/Windows/Fonts/msyh.ttc")
    app.setFont(QFont("Microsoft YaHei UI", 10))


def inspected_exec(app):
    stage = 0

    def check():
        nonlocal stage
        window = next(w for w in app.topLevelWidgets() if w.windowTitle() == "Mech-Eye 离线测试平台")
        try:
            if window.reader is not None or window.sample is None:
                QTimer.singleShot(50, check)
                return
            panel = window.vlm_panel
            if stage == 0:
                window.route.setCurrentIndex(2)
                panel.prompt.setPlainText("描述场景")
                panel.url.setText("https://example.test/v1")
                panel.key.setText("fake-secret")
                assert panel.key.echoMode() == QLineEdit.Password
                window._run_vlm()
                assert not panel.isEnabled()
            elif stage == 1:
                assert calls == ["描述场景"]
                assert "两个" in panel.response.toPlainText()
                assert panel.selected_prompt is None and window.sam_predictor is None
                window._save_vlm()
                files = list(Path(results.name).rglob("vlm.json"))
                assert len(files) == 1
                assert "fake-secret" not in files[0].read_text(encoding="utf-8")
                panel.mode.setCurrentIndex(1)
                panel.prompt.setPlainText("盒子")
                window._run_vlm()
            elif stage == 2:
                assert len(panel.targets) == 2, panel.info.text()
                assert window.aligned_view.box == (32, 48, 144, 180)
                panel.target_list.setCurrentIndex(1)
                assert window.aligned_view.box == (208, 60, 288, 192)
                panel.coords[0].setValue(210)
                assert window.aligned_view.box == (210, 60, 288, 192)
                window.models.addItem("fake", SimpleNamespace(checkpoint=Path("fake"), config="fake"))
                window._run_sam2()
            elif stage == 3:
                assert window.sam_result is not None, window.sam_info.text()
                assert window.aligned_view.mask.sum() > 100
                assert predictions[-1]["box"].tolist() == [210, 60, 288, 192]
                window._save_current_result()
                meta = json.loads(next(Path(results.name).rglob("metadata.json")).read_text(encoding="utf-8"))
                assert meta["prompt"]["selected_target"]["label"] == "蓝色盒子"
                panel.mode.setCurrentIndex(2)
                assert window.aligned_view.mask is None and panel.selected_prompt is None
                window._run_vlm()
            elif stage == 4:
                assert window.aligned_view.foreground == ((80, 120),), panel.info.text()
                assert window.aligned_view.box is None and window.aligned_view.tool == "positive"
                window._add_prompt(("positive", (85, 125)))
                assert window.aligned_view.foreground == ((85, 125),)
                window._run_sam2()
            elif stage == 5:
                assert predictions[-1]["box"] is None
                assert predictions[-1]["point_coords"].tolist() == [[85, 125]]
                assert window.aligned_view.mask.sum() > 100
                assert "有效 3D 点" in window.sam_info.text()
                window.grab().save(str(Path(tempfile.gettempdir()) / "camera_vlm_gui_smoke.png"))
                panel.coords[0].setValue(999)
                assert panel.selected_prompt is None and window.aligned_view.mask is None
                panel.parse_editor.setPlainText("invalid json")
                panel.parse_reply()
                assert "解析失败" in panel.info.text()
                assert "point" in panel.response.toPlainText()
                window._run_sam2()
                assert window.reader is None
                panel.parse_editor.setPlainText('{"objects":[]}')
                panel.parse_reply()
                assert "没有目标" in panel.info.text()
                panel.prompt.setPlainText("触发失败")
                window._run_vlm()
            elif stage == 6:
                assert "模拟服务不可用" in panel.info.text()
                assert panel.selected_prompt is None and window.sam_result is None
                assert panel.request_button.isEnabled()
                panel.mode.setCurrentIndex(0)
                panel.prompt.setPlainText("再次描述场景")
                window._run_vlm()
            elif stage == 7:
                assert "两个" in panel.response.toPlainText()
                panel.mode.setCurrentIndex(3)
                panel.prompt.setPlainText("右侧坡口面")
                window._run_vlm()
            elif stage == 8:
                assert panel.selected_prompt["kind"] == "quad"
                assert window.aligned_view.polygon == ((160, 24), (288, 120), (160, 216), (32, 120))
                assert window.aligned_view.polygon_closed and window.aligned_view.tool is None
                assert len(window.aligned_view.auto_background) == 16
                assert len(panel.coords) == 8 and all(control.isEnabled() for control in panel.coords)
                panel.quad_negatives.setChecked(False)
                assert panel.prompt_parts() == ([], [], (32, 24, 288, 216))
                panel.quad_negatives.setChecked(True)
                panel.quad_count.setValue(8)
                panel.quad_margin.setValue(3)
                panel.coords[0].setValue(165)
                assert window.aligned_view.polygon[0] == (165, 24)
                window._run_sam2()
            elif stage == 9:
                assert predictions[-1]["point_labels"].tolist() == [0] * 8
                assert predictions[-1]["box"].tolist() == [32, 24, 288, 216]
                assert window.aligned_view.mask is not None
                window._save_vlm()
                window._save_current_result()
                reports = [json.loads(p.read_text(encoding="utf-8")) for p in Path(results.name).rglob("metadata.json")]
                meta = next(m for m in reports if (m.get("prompt") or {}).get("selected_target", {}).get("kind") == "quad")
                assert meta["prompt"]["selected_target"]["coordinates"][0] == [165, 24]
                assert len(meta["prompt"]["quad_sam_prompt"]["generated_negative_points_uv"]) == 8
                window.grab().save(str(Path(tempfile.gettempdir()) / "camera_vlm_quad_gui_smoke.png"))
                panel.quad_margin.setValue(5)
                assert window.sam_result is None
                panel.coords[0].setValue(999)
                assert panel.selected_prompt is None and not window.aligned_view.polygon
                assert panel.quad_hint is None and window.aligned_view.box is None
                panel._restore_coordinates()
                assert window.aligned_view.polygon[0] == (160, 24)
                panel.parse_editor.setPlainText('{"coordinate_system":"pixel","objects":[{"quad":[[0,0],[10,10],[0,10],[10,0]]}]}')
                panel.parse_reply()
                assert "解析失败" in panel.info.text() and not window.aligned_view.polygon
                panel.parse_editor.setPlainText('{"objects":[]}')
                panel.parse_reply()
                assert panel.selected_prompt is None and not window.aligned_view.auto_background
                panel._restore_coordinates()
                panel.mode.setCurrentIndex(0)
                assert not window.aligned_view.polygon and panel.selected_prompt is None
                panel.set_sample(101, 51)
                assert panel.reply is None and panel.response.toPlainText() == ""
                assert panel.selected_prompt is None
                print("VLM GUI smoke passed: text/box/point/quad -> SAM, polygon overlay, negative settings, coordinate edit/restore, save, invalid/empty/reset", flush=True)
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


QApplication.__init__ = initialized_app
QApplication.exec = inspected_exec
lab_app.main()
