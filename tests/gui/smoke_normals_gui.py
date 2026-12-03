"""Synthetic lab normal map / cloud color check; no camera or network."""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from ui import lab
from ui.language import language
from data_io.images import ImageSample

with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    lab.LAB_SETTINGS = root / "settings.ini"
    lab.list_samples = lambda _: []
    sys.argv = [sys.argv[0], "--results", str(root / "results")]
    failure = []
    original_exec = QApplication.exec

    def inspected_exec(app):
        def check():
            try:
                w = next(w for w in app.topLevelWidgets() if hasattr(w, "normal_view"))
                xyz = np.ones((6, 8, 3), np.float32)
                xyz[..., 2] = np.arange(48).reshape(6, 8) + 100
                normals = np.zeros_like(xyz)
                normals[..., 2] = 1
                sample = SimpleNamespace(has_depth=True, aligned_bgr=np.full((6, 8, 3), 90, np.uint8),
                    xyz_aligned_mm=xyz, valid_aligned=np.ones((6, 8), bool),
                    depth_mm=xyz[..., 2], valid_depth=np.ones((6, 8), bool),
                    normals_aligned=normals, valid_normals_aligned=np.ones((6, 8), bool),
                    metadata={}, parameters={}, sample_id="synthetic")
                w._sample_ready(sample)
                assert w.normal_view.base_rgb.shape == (6, 8, 3)
                ids = w.cloud_ids.copy()
                camera = np.array(list(w.cloud_view.camera_position))
                w.cloud_color.setCurrentIndex(1)
                np.testing.assert_array_equal(w.cloud_ids, ids)
                np.testing.assert_allclose(list(w.cloud_view.camera_position), camera)
                assert not np.array_equal(w.cloud_rgb, w.cloud_jet_rgb)
                language.set("en")
                assert w.tabs.tabText(w.tabs.indexOf(w.normal_view)) == "Normal map"
                w.cloud_color.setCurrentIndex(0)
                sample.normals_aligned = None
                w._sample_ready(sample)
                assert w.normal_view.base_rgb is None and "No saved normals" in w.normal_view.text()
                w._clear_sample()
                w._sample_ready(ImageSample(root / "photo.png", sample.aligned_bgr, {}))
                assert not w.tabs.isTabVisible(w.tabs.indexOf(w.normal_view))
                assert not w.cloud_color.isEnabled()
                w.close()
            except BaseException as exc:
                failure.append(exc)
            finally:
                app.quit()
        QTimer.singleShot(200, check)
        return original_exec()

    QApplication.exec = inspected_exec
    try:
        lab.main()
    except SystemExit as exc:
        if exc.code not in (None, 0):
            raise
    if failure:
        raise failure[0]
    print("Normal map / cloud colors GUI smoke passed")
