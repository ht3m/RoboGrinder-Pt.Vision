"""Offline check using a capture directory and a matching saved SAM mask PNG."""
import argparse
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import traceback

import cv2
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ui import lab


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("capture",type=Path)
    parser.add_argument("mask",type=Path)
    parser.add_argument("--screenshot",type=Path)
    args = parser.parse_args()
    image = cv2.imdecode(np.fromfile(args.mask,dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
    mask = image>0
    sys.argv = [sys.argv[0],"--captures",str(args.capture),"--max-points","30000"]
    original = QApplication.exec
    def inspect(app):
        state = 0
        def poll():
            nonlocal state
            window = next(w for w in app.topLevelWidgets() if hasattr(w,"cad_panel"))
            try:
                if window.reader is None:
                    panel = window.cad_panel
                    if state==0:
                        # Qt's offscreen platform may start with no system fonts.
                        if args.screenshot and os.name == "nt":
                            font = Path(os.environ["WINDIR"]) / "Fonts" / "msyh.ttc"
                            font_id = QFontDatabase.addApplicationFont(str(font))
                            families = QFontDatabase.applicationFontFamilies(font_id)
                            if families:
                                window.setFont(QFont(families[0],10))
                        result = SimpleNamespace(masks=mask[None],scores=np.array([1.]))
                        window._sam_ready((window.sample.sample_id,("",""),None,result,{}))
                        window.cad_button.click()
                        state = 1
                    elif state==1:
                        assert panel.trace.stage==7 and panel.chart.isVisible()
                        for stage in range(8):
                            panel.selector.setCurrentIndex(stage)
                            assert panel.image.source is not None
                        print(panel.status.text(),panel.section_uv,flush=True)
                        if args.screenshot:
                            assert window.grab().save(str(args.screenshot))
                        window.tabs.setCurrentWidget(window.cloud_view.interactor)
                        assert panel.cloud_rgb.shape==window.cloud_rgb.shape
                        panel.choice.setCurrentIndex(1)
                        assert panel.trace.stage==4 and panel.trace.refined is None
                        panel.selector.setCurrentIndex(6)
                        panel.start()
                        state = 2
                    else:
                        assert panel.trace.stage==6
                        window._clear_result()
                        assert panel.trace is None and not panel.isVisible()
                        print("CAD GUI passed",flush=True)
                        window.close()
                        return
            except Exception:
                traceback.print_exc()
                app.exit(1)
                return
            QTimer.singleShot(100,poll)
        QTimer.singleShot(200,poll)
        return original()
    QApplication.exec = inspect
    lab.main()


if __name__=="__main__":
    main()
