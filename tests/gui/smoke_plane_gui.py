"""Real-sample Qt smoke: QT_QPA_PLATFORM=offscreen python tests/gui/smoke_plane_gui.py."""
import sys
from pathlib import Path
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ui import lab as lab_app

original_exec = QApplication.exec


def inspected_exec(app):
    stage = [0]

    def check():
        try:
            window = next(w for w in app.topLevelWidgets()
                          if w.windowTitle() == 'Mech-Eye 离线测试平台')
            if window.reader is not None or window.sample is None:
                QTimer.singleShot(250, check)
                return
            if stage[0] == 0:
                window.route.setCurrentIndex(1)
                window._add_prompt(('seed', (1000, 600)))
                window._run_plane()
                stage[0] = 1
                QTimer.singleShot(250, check)
                return
            assert window.plane_result is not None, window.plane_info.text()
            assert window.plane_result.mask.sum() > 100
            assert window.aligned_view.mask is not None
            print(window.plane_info.text(), flush=True)
            window.route.setCurrentIndex(0)
            assert window.aligned_view.mask is None
            window.route.setCurrentIndex(1)
            assert window.aligned_view.mask is not None
            window.close()
            app.exit(0)
        except Exception as exc:
            print(repr(exc), flush=True)
            app.exit(1)

    QTimer.singleShot(250, check)
    QTimer.singleShot(60_000, lambda: app.exit(2))
    return original_exec()


QApplication.exec = inspected_exec
lab_app.main()
