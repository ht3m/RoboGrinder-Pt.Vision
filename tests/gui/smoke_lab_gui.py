"""Manual GUI initialization check: QT_QPA_PLATFORM=offscreen python tests/gui/smoke_lab_gui.py.

Loads one real sample and closes automatically. Not part of unittest discovery.
"""
import sys
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ui import lab as lab_app


original_exec = QApplication.exec


def inspected_exec(app):
    def inspect_and_quit():
        windows = [w for w in app.topLevelWidgets() if w.windowTitle() == "Mech-Eye 离线测试平台"]
        assert len(windows) == 1, f"Expected one lab window, got {len(windows)}"
        window = windows[0]
        print("status:", window.statusBar().currentMessage(), flush=True)
        print("sample:", window.sample.sample_id if window.sample else None, flush=True)
        print("tabs:", window.tabs.count(), flush=True)
        if window.sample is None or window.tabs.count() != 4:
            app.exit(1)
        else:
            app.quit()

    QTimer.singleShot(20_000, inspect_and_quit)
    return original_exec()


QApplication.exec = inspected_exec
lab_app.main()
