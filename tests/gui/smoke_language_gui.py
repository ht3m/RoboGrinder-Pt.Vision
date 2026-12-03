"""Offline bilingual lab regression; synthetic images, no models or API calls."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication, QScrollArea

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ui import lab
from ui.language import language
from ui.lab_strings import EN_PROMPT_TEMPLATES
from pipelines.vlm import PROMPT_TEMPLATES
from data_io.images import ImageSample

reopen = len(sys.argv) == 3 and sys.argv[1] == "--reopen"
temporary = None if reopen else tempfile.TemporaryDirectory()
root = Path(sys.argv[2] if reopen else temporary.name)
lab.LAB_SETTINGS = root / "settings.ini"
lab.list_samples = lambda _root: []
image = np.full((120, 160, 3), 80, np.uint8)
sample = ImageSample(Path("手机.png"), image, {"sha256": "synthetic"})
original_exec = QApplication.exec
original_init = QApplication.__init__
failure = []
sys.argv = [sys.argv[0], "--images-2d", str(root / "images"), "--results", str(root / "results")]


def initialized_app(app, *args, **kwargs):
    original_init(app, *args, **kwargs)
    QFontDatabase.addApplicationFont("C:/Windows/Fonts/msyh.ttc")
    app.setFont(QFont("Microsoft YaHei", 10))


def inspected_exec(app):
    def check():
        try:
            window = next(w for w in app.topLevelWidgets() if hasattr(w, "language_choice"))
            if reopen:
                assert language.code == "en"
                assert window.windowTitle() == "Mech-Eye Offline Lab"
                assert window.language_choice.currentData() == "en"
                window.vlm_panel.mode.setCurrentIndex(3)
                assert window.vlm_panel.template.toPlainText() == EN_PROMPT_TEMPLATES["quad"]
            else:
                assert language.code == "zh"
                window._sample_ready(sample)
                window.prompt_tool.setCurrentIndex(3)
                for vertex in ((20, 10), (140, 20), (130, 110), (30, 100)):
                    window._add_prompt(("vertex", vertex))
                window._close_polygon()
                prompts = list(window.prompts)
                negatives = list(window.auto_negative)
                window.language_choice.setCurrentIndex(1)
                assert window.prompts == prompts and window.auto_negative == negatives
                assert window.aligned_view.polygon_closed
                assert "Closed polygon" in window.polygon_info.text()
                window.route.setCurrentIndex(2)
                panel = window.vlm_panel
                panel.mode.setCurrentIndex(3)
                assert panel.template.toPlainText() == EN_PROMPT_TEMPLATES["quad"]
                panel.prompt.setPlainText("右边的坡口 / right bevel")
                panel.template.setPlainText("Custom 用户模板 {target}")
                panel.key.setText("fake-secret")
                panel.parse_editor.setPlainText(json.dumps({"coordinate_system": "pixel", "objects": [
                    {"label": "坡口", "quad": [[20, 10], [140, 20], [130, 110], [30, 100]]}]}))
                panel.parse_reply()
                panel.response.setPlainText("原始回复 / original response")
                report = panel.report()
                selected = panel.selected_prompt
                mask = np.zeros((120, 160), bool)
                mask[30:80, 40:100] = True
                window.sam_result = SimpleNamespace(masks=mask[None], scores=np.array([0.9]))
                window.candidates.addItem("候选 1 · SAM 评分 0.900", 0)
                window._candidate_changed(0)
                result = window.sam_result
                picture = window.aligned_view.pixmap().toImage()
                window.language_choice.setCurrentIndex(0)
                assert window.windowTitle() == "Mech-Eye 离线测试平台"
                assert panel.template.toPlainText() == "Custom 用户模板 {target}"
                assert panel.templates["box"] == PROMPT_TEMPLATES["box"]
                window.language_choice.setCurrentIndex(1)
                assert window.tabs.tabText(0) == "Aligned texture 2D"
                assert window.run_button.text() == "Run SAM2"
                assert window.sam_result is result
                assert np.array_equal(window._selected_mask(), mask)
                assert window.aligned_view.pixmap().toImage() == picture
                assert panel.selected_prompt is selected
                assert panel.report() == report
                assert panel.response.toPlainText() == "原始回复 / original response"
                assert panel.prompt.toPlainText() == "右边的坡口 / right bevel"
                assert panel.key.text() == "fake-secret"
                assert panel.target_list.currentText() == "坡口 · Bevel quad"
                assert panel.templates["box"] == EN_PROMPT_TEMPLATES["box"]
                assert window.route.currentIndex() == 2 and panel.mode.currentData() == "quad"
                assert "Image: 手机.png" in window.info.text()
                assert not window.tabs.isTabVisible(1) and not window.tabs.isTabVisible(2)
                panel.info.setText("解析失败：多边形面积太小或顶点共线；原始回复已保留。")
                assert panel.info.text().startswith("Parsing failed: Polygon area")
                app.processEvents()
                for scroll in window.findChildren(QScrollArea):
                    assert scroll.horizontalScrollBar().maximum() == 0
                window.grab().save(str(Path(tempfile.gettempdir()) / "camera_language_en_smoke.png"))
            window.close()
            app.quit()
        except BaseException as exc:
            failure.append(exc)
            app.exit(1)
    QTimer.singleShot(100, check)
    return original_exec()


QApplication.exec = inspected_exec
QApplication.__init__ = initialized_app
try:
    lab.main()
except SystemExit as exc:
    if failure:
        raise failure[0]
    if exc.code:
        raise
if not reopen:
    subprocess.run([sys.executable, __file__, "--reopen", str(root)], check=True)
    print("Bilingual GUI: state preservation, prompts, errors and restart preference passed")
