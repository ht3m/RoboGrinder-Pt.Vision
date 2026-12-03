"""Standalone point measurement GUI. SDK imports occur only on Capture."""
import argparse
import sys

import numpy as np


def create_window(camera_index=0, acquire=None):
    import pyvista as pv
    from pyvistaqt import QtInteractor
    from PySide6 import QtCore, QtGui, QtWidgets as W
    from camera.capture import valid_xyz
    from camera.measurement import capture_once
    from data_io.measurement import create_session, save_frame, load_frame, list_frames
    from project_paths import CAPTURES
    from pipelines.point_distance import point_distance
    from ui.views import display_rgb, depth_jet_rgb

    acquire = acquire or (lambda: capture_once(camera_index))

    class CaptureWorker(QtCore.QThread):
        ready = QtCore.Signal(object)
        failed = QtCore.Signal(str)

        def run(self):
            try:
                self.ready.emit(self.operation())
            except Exception as exc:
                self.failed.emit(str(exc))

    class ImageView(W.QGraphicsView):
        def __init__(self):
            super().__init__()
            self.setScene(W.QGraphicsScene(self))
            self.setDragMode(W.QGraphicsView.DragMode.ScrollHandDrag)
            self.setTransformationAnchor(W.QGraphicsView.ViewportAnchor.AnchorUnderMouse)

        def show_rgb(self, rgb):
            rgb = np.ascontiguousarray(rgb)
            h, w = rgb.shape[:2]
            image = QtGui.QImage(rgb.data, w, h, rgb.strides[0], QtGui.QImage.Format.Format_RGB888).copy()
            self.scene().clear()
            self.scene().addPixmap(QtGui.QPixmap.fromImage(image))
            self.setSceneRect(0, 0, w, h)
            self.fitInView(self.sceneRect(), QtCore.Qt.AspectRatioMode.KeepAspectRatio)

        def wheelEvent(self, event):
            factor = 1.2 if event.angleDelta().y() > 0 else 1 / 1.2
            self.scale(factor, factor)
            event.accept()

    class MeasurementWindow(W.QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("量块两点测量 · Mech-Eye")
            self.setFont(QtGui.QFont("Microsoft YaHei UI", 10))
            self.resize(1280, 820)
            self.frame = None
            self.selected = []
            self.cloud_actor = None
            self.worker = None
            self.closing = False
            self.session = None
            self.browse_session = None
            self.unsaved = False
            root = W.QWidget()
            self.setCentralWidget(root)
            layout = W.QHBoxLayout(root)
            left = W.QVBoxLayout()
            layout.addLayout(left)
            self.begin_button = W.QPushButton("开始采集数据")
            self.begin_button.clicked.connect(self.begin_session)
            left.addWidget(self.begin_button)
            self.open_button = W.QPushButton("读取采集文件夹")
            self.open_button.clicked.connect(self.open_session)
            left.addWidget(self.open_button)
            self.folder_label = W.QLabel("尚未打开实验文件夹")
            self.folder_label.setWordWrap(True)
            self.folder_label.setMaximumWidth(220)
            left.addWidget(self.folder_label)
            self.samples = W.QListWidget()
            self.samples.setMaximumWidth(220)
            self.samples.currentItemChanged.connect(self.load_item)
            left.addWidget(self.samples)
            self.tabs = W.QTabWidget()
            layout.addWidget(self.tabs, 1)
            self.image_view, self.depth_view = ImageView(), ImageView()
            self.tabs.addTab(self.image_view, "2D 原图")
            self.tabs.addTab(self.depth_view, "深度 Jet")
            self.plotter = QtInteractor(self.tabs)
            # Fine wheel steps (~4% per notch instead of VTK's ~21%).
            self.plotter.iren.style.SetMouseWheelMotionFactor(0.2)
            self.plotter.set_background("#202833")
            self.tabs.addTab(self.plotter, "点云 / 两点测量")
            self.tabs.setCurrentIndex(2)
            side = W.QVBoxLayout()
            layout.addLayout(side)
            self.capture_button = W.QPushButton("拍摄一次")
            self.capture_button.clicked.connect(self.start_capture)
            side.addWidget(self.capture_button)
            self.save_row = W.QWidget()
            row = W.QHBoxLayout(self.save_row)
            row.setContentsMargins(0, 0, 0, 0)
            self.label_input = W.QLineEdit("近距离")
            self.label_input.setPlaceholderText("采集名称，例如近距离")
            self.label_input.setMaximumWidth(135)
            row.addWidget(self.label_input)
            self.save_button = W.QPushButton("保存采集结果")
            self.save_button.clicked.connect(self.save_current)
            row.addWidget(self.save_button)
            side.addWidget(self.save_row)
            self.save_row.hide()
            self.save_button.setEnabled(False)
            self.clear_button = W.QPushButton("清除两点 / 重新测量")
            self.clear_button.clicked.connect(self.clear_points)
            side.addWidget(self.clear_button)
            reset = W.QPushButton("重置点云视角")
            reset.clicked.connect(self.reset_view)
            side.addWidget(reset)
            self.coords = W.QLabel()
            self.coords.setMinimumWidth(285)
            self.coords.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
            side.addWidget(self.coords)
            self.distance = W.QLabel()
            self.distance.setStyleSheet("font-size: 24px; font-weight: bold; color: #188bb8")
            side.addWidget(self.distance)
            hint = W.QLabel("点云操作：\n滚轮：放大 / 缩小\n左键拖动：旋转\n中键或 Shift+左键拖动：平移\n右键单击：依次选 P1、P2\n\n选满两点后，先清除再重新选择。\n彩色标记和连线不参与拾取。\n\n坐标：SDK 相机坐标系，单位 mm\n全分辨率有效点，不拟合、不平滑。\n深度 Jet 每帧自动色阶，仅供查看。\n\n先在 Viewer 设置并保存参数，\n断开 Viewer 后再拍摄。\n开始采集数据后可保存每次拍摄。\n读取实验文件夹可离线选点测量。")
            hint.setWordWrap(True)
            side.addWidget(hint)
            side.addStretch()
            self.status = W.QLabel("点击“拍摄一次”连接相机并采集。")
            self.status.setWordWrap(True)
            self.status.setMaximumWidth(310)
            side.addWidget(self.status)
            self.plotter.enable_point_picking(
                callback=self.on_pick, picker="point", use_picker=True,
                tolerance=0.003, show_point=False, show_message=False,
                pickable_window=False, clear_on_no_selection=False,
            )
            self.clear_points()

        def clear_points(self):
            self.selected = []
            for name in ("p1", "p2", "segment"):
                self.plotter.remove_actor(name, reset_camera=False, render=False)
            self.coords.setText("P1 (mm)：—\n\nP2 (mm)：—")
            self.distance.setText("距离：— mm")
            self.plotter.render()

        def clear_frame(self):
            self.clear_points()
            self.frame = None
            self.unsaved = False
            self.save_button.setEnabled(False)
            self.cloud_actor = None
            self.plotter.clear()
            self.image_view.scene().clear()
            self.depth_view.scene().clear()

        def update_controls(self):
            idle = self.worker is None
            for widget in (self.capture_button, self.begin_button, self.open_button, self.samples, self.label_input):
                widget.setEnabled(idle)
            self.save_row.setVisible(self.session is not None)
            self.save_button.setEnabled(idle and self.session is not None and self.unsaved and self.frame is not None)

        def run_job(self, operation, callback):
            self.worker = CaptureWorker(self)
            self.worker.operation = operation
            self.worker.ready.connect(callback)
            self.worker.failed.connect(self.operation_failed)
            self.worker.finished.connect(self.capture_finished)
            self.update_controls()
            self.worker.start()

        def operation_failed(self, message):
            self.status.setText("操作失败：" + message)

        def refresh_samples(self):
            self.samples.blockSignals(True)
            self.samples.clear()
            if self.browse_session:
                for path in list_frames(self.browse_session):
                    item = W.QListWidgetItem(path.name)
                    item.setData(QtCore.Qt.ItemDataRole.UserRole, str(path))
                    self.samples.addItem(item)
            self.samples.blockSignals(False)

        def begin_session(self):
            if self.worker is not None:
                return
            try:
                self.session = create_session()
                self.browse_session = self.session
                self.folder_label.setText(str(self.session))
                self.refresh_samples()
                self.update_controls()
                self.status.setText("已创建实验文件夹；拍摄后输入名称并保存。")
            except Exception as exc:
                self.operation_failed(str(exc))

        def open_session(self):
            folder = W.QFileDialog.getExistingDirectory(self, "选择精度测试文件夹", str(CAPTURES))
            if folder:
                self.open_folder(folder)

        def open_folder(self, folder):
            from pathlib import Path
            if self.worker is not None:
                return
            self.clear_frame()
            self.session = None
            self.browse_session = Path(folder)
            self.folder_label.setText(str(folder))
            try:
                self.refresh_samples()
                self.status.setText(f"找到 {self.samples.count()} 帧；点击左侧名称查看。")
            except Exception as exc:
                self.operation_failed(str(exc))
            self.update_controls()

        def load_item(self, item, previous=None):
            if item is None or self.worker is not None:
                return
            path = item.data(QtCore.Qt.ItemDataRole.UserRole)
            self.clear_frame()
            self.status.setText("正在读取：" + item.text())
            self.run_job(lambda: load_frame(path), self.show_frame)

        def save_current(self):
            if self.worker is not None or not self.unsaved or self.session is None or self.frame is None:
                return
            session, label, frame = self.session, self.label_input.text(), self.frame
            self.status.setText("正在保存采集结果……")
            self.run_job(lambda: save_frame(session, label, frame), self.saved_frame)

        def saved_frame(self, path):
            self.unsaved = False
            self.browse_session = self.session
            self.folder_label.setText(str(self.session))
            self.refresh_samples()
            self.status.setText("已保存：" + str(path))

        def captured_frame(self, frame):
            self.show_frame(frame)
            self.unsaved = self.frame is not None

        def start_capture(self):
            if self.worker is not None:
                return
            self.clear_frame()
            self.status.setText("正在连接并拍摄，请稍候……")
            self.run_job(lambda: acquire().validate(), self.captured_frame)

        def capture_failed(self, message):
            self.clear_frame()
            self.status.setText("拍摄失败：" + message)

        def capture_finished(self):
            self.worker.deleteLater()
            self.worker = None
            self.update_controls()
            if self.closing:
                self.close()

        def show_frame(self, frame):
            try:
                self.clear_frame()
                frame.validate()
                self.frame = frame
                self.image_view.show_rgb(display_rgb(frame.image_bgr))
                valid_depth = np.isfinite(frame.depth_mm) & (frame.depth_mm > 0)
                self.depth_view.show_rgb(depth_jet_rgb(frame.depth_mm, valid_depth))
                self.cloud_ids = np.flatnonzero(valid_xyz(frame.xyz_mm))
                if not self.cloud_ids.size:
                    self.status.setText("拍摄完成，但没有有效三维点；请检查 Viewer 参数与物体表面。")
                    return
                mesh = pv.PolyData(frame.xyz_mm.reshape(-1, 3)[self.cloud_ids])
                mesh["rgb"] = frame.aligned_bgr.reshape(-1, 3)[self.cloud_ids, ::-1].copy()
                self.cloud_actor = self.plotter.add_mesh(
                    mesh, scalars="rgb", rgb=True, style="points", point_size=3,
                    lighting=False, pickable=True, name="cloud",
                )
                self.reset_view()
                self.status.setText(f"当前帧：{len(self.cloud_ids):,} 个有效点。请放大后右键选择 P1、P2。")
            except Exception as exc:
                self.capture_failed(str(exc))

        def reset_view(self):
            if self.cloud_actor is None:
                return
            # Camera XYZ: +Z into scene, +Y down. Start facing the captured surface.
            self.plotter.view_vector((0, 0, -1), viewup=(0, -1, 0))
            self.plotter.reset_camera()

        def on_pick(self, _position, picker):
            if self.frame is None or len(self.selected) >= 2 or self.cloud_actor is None:
                return
            if picker.GetActor() != self.cloud_actor:
                return
            point_id = picker.GetPointId()
            if not 0 <= point_id < len(self.cloud_ids):
                return
            original_id = int(self.cloud_ids[point_id])
            if original_id in self.selected:
                self.status.setText("已选过此点，请选择另一个点。")
                return
            self.selected.append(original_id)
            points = self.frame.xyz_mm.reshape(-1, 3)[self.selected].astype(np.float64)
            index = len(points)
            self.plotter.add_points(
                points[-1:], color="red" if index == 1 else "yellow", point_size=12,
                render_points_as_spheres=True, pickable=False, name=f"p{index}",
                reset_camera=False,
            )
            labels = []
            width = self.frame.xyz_mm.shape[1]
            for i, (pid, p) in enumerate(zip(self.selected, points), 1):
                v, u = divmod(pid, width)
                labels.append(f"P{i} ({'红' if i == 1 else '黄'}) · mm\nX = {p[0]:.4f}\nY = {p[1]:.4f}\nZ = {p[2]:.4f}\n对齐像素 (u, v) = ({u}, {v})")
            self.coords.setText("\n\n".join(labels))
            if index == 2:
                pair, distance = point_distance(self.frame.xyz_mm, *self.selected)
                self.plotter.add_mesh(pv.Line(*pair), color="cyan", line_width=2,
                                      pickable=False, name="segment", reset_camera=False)
                self.distance.setText(f"距离：{distance:.4f} mm")
                self.status.setText("测量完成。显示小数位数不代表相机精度；清除后可重新选点。")
            else:
                self.status.setText("已选择 P1（红），请右键选择 P2。")

        def closeEvent(self, event):
            if self.worker is not None:
                self.closing = True
                self.status.setText("等待当前采集或读写完成后关闭……")
                event.ignore()
                return
            self.plotter.close()
            event.accept()

    return MeasurementWindow()


def main():
    parser = argparse.ArgumentParser(description="Mech-Eye 单次采集与点云两点测量")
    parser.add_argument("--camera", type=int, default=0, help="发现列表中的相机编号，默认 0")
    args = parser.parse_args()
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv[:1])
    window = create_window(args.camera)
    window.show()
    sys.exit(app.exec())
