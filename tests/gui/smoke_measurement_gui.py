"""Synthetic acquisition and actual VTK point picker; never connects hardware."""
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from PySide6.QtWidgets import QApplication
from camera.measurement import MeasurementFrame
from ui.measurement import create_window


app = QApplication.instance() or QApplication([])
xyz = np.array([[[np.nan, 0, 0], [0, 0, 500], [100, 0, 500]],
                [[0, 50, 500], [50, 50, 500], [100, 50, 500]]], np.float32)
rgb = np.full((2, 3, 3), 180, np.uint8)
frame = MeasurementFrame(rgb, xyz[..., 2], rgb, xyz)
calls = []


def acquire():
    calls.append(1)
    if len(calls) == 2:
        raise RuntimeError("simulated failure")
    return frame


window = create_window(acquire=acquire)
window.show()
app.processEvents()
# Qt offscreen does not deliver the native render-window resize on Windows.
window.plotter.render_window.SetSize(967, 776)
assert not calls


def wait_finished():
    deadline = time.monotonic() + 10
    while window.worker is not None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert window.worker is None


def pick(point):
    renderer = window.plotter.renderer
    renderer.SetWorldPoint(*point, 1)
    renderer.WorldToDisplay()
    x, y, _ = renderer.GetDisplayPoint()
    picker = window.plotter.iren.picker
    picker.Pick(x, y, 0, renderer)
    app.processEvents()


window.capture_button.click()
window.start_capture()  # duplicate request must not spawn another capture
wait_finished()
assert len(calls) == 1 and window.frame is frame
assert window.cloud_ids.tolist() == [1, 2, 3, 4, 5]
window.plotter.render()
pick([0, 0, 500])
assert window.selected == [1], window.selected
pick([0, 0, 500])  # repeated point is rejected, including when marker is visible
assert window.selected == [1]
window.plotter.camera.zoom(1.2)
window.plotter.render()
pick([100, 0, 500])
assert window.selected == [1, 2], window.selected
assert "100.0000 mm" in window.distance.text()
pick([50, 50, 500])
assert window.selected == [1, 2]
window.clear_button.click()
assert not window.selected and "—" in window.distance.text()
window.plotter.iren.picker.Pick(0, 0, 0, window.plotter.renderer)
assert not window.selected
pick([0, 0, 500])
pick([100, 0, 500])
if os.environ.get("MEASUREMENT_SCREENSHOT"):
    window.grab().save(os.environ["MEASUREMENT_SCREENSHOT"])
window.capture_button.click()
assert window.frame is None and not window.selected
wait_finished()
assert window.frame is None and "simulated failure" in window.status.text()
assert window.capture_button.isEnabled()
window.capture_button.click()
wait_finished()
assert len(calls) == 3 and window.frame is frame and not window.selected
import tempfile
from unittest.mock import patch
from data_io.measurement import create_session
with tempfile.TemporaryDirectory() as temp:
    with patch('data_io.measurement.CAPTURES', Path(temp)):
        window.begin_button.click()
        session = window.session
        assert session.parent == Path(temp)
    window.label_input.setText('近距离')
    window.save_current()
    wait_finished()
    assert (session / '近距离_1' / 'cloud.ply').is_file()
    window.save_current()
    assert window.worker is None and len(list(session.iterdir())) == 1
    window.start_capture()
    wait_finished()
    window.save_current()
    wait_finished()
    assert (session / '近距离_2').is_dir()
    window.open_folder(session)
    assert window.samples.count() == 2 and window.frame is None
    window.samples.setCurrentRow(0)
    wait_finished()
    np.testing.assert_array_equal(window.frame.xyz_mm, xyz)
    pick([0, 0, 500])
    pick([100, 0, 500])
    assert '100.0000 mm' in window.distance.text()
    assert not window.save_button.isEnabled()
    window.samples.setCurrentRow(1)
    wait_finished()
    assert not window.selected
window.close()
app.processEvents()
from threading import Event
release = Event()


def delayed_acquire():
    if not release.wait(5):
        raise RuntimeError("test timeout")
    return frame


window = create_window(acquire=delayed_acquire)
window.show()
window.start_capture()
window.close()
assert window.closing and window.worker is not None
release.set()
wait_finished()
app.processEvents()
assert not window.isVisible()
print("PASS: synthetic capture, original pixel IDs, real VTK picking after zoom, distance, clear, failure and retry")
