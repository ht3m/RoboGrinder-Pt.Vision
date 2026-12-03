"""Manual paired hand-eye collection; all SDK calls stay on one worker thread."""
import argparse
from pathlib import Path
import queue
import sys

import numpy as np

from camera.board_test import BOARDS
from project_paths import EFORT_SDK, HAND_EYE_CAPTURES


def create_window(backend_factory=None, output_root=None, save_func=None):
    from PySide6 import QtCore, QtGui, QtWidgets as W
    from camera.hand_eye import HandEyeDevices, validate_config
    from data_io.hand_eye import create_session, save_frame, list_frames

    factory = backend_factory or HandEyeDevices
    save = save_func or save_frame

    class DeviceWorker(QtCore.QThread):
        done = QtCore.Signal(str, object)
        failed = QtCore.Signal(str, str)

        def __init__(self, parent):
            super().__init__(parent)
            self.jobs = queue.Queue()

        def run(self):
            backend = None
            try:
                while True:
                    op, payload = self.jobs.get()
                    try:
                        if op == "start":
                            config, root = payload
                            backend = factory()
                            backend.open(config)
                            result = create_session(config, root)
                        elif op == "capture":
                            result = backend.capture()
                        elif op == "save":
                            result = save(*payload)
                        elif op in ("stop", "shutdown"):
                            try:
                                if backend is not None:
                                    backend.close()
                            finally:
                                backend = None
                            if op == "shutdown":
                                break
                            result = None
                        self.done.emit(op, result)
                    except Exception as exc:
                        message = str(exc)
                        if op == "start" and backend is not None:
                            try:
                                backend.close()
                            except Exception as cleanup:
                                message += f"；断开失败：{cleanup}"
                            backend = None
                        self.failed.emit(op, message)
                        if op == "shutdown":
                            break
            finally:
                if backend is not None:
                    try:
                        backend.close()
                    except Exception as exc:
                        self.failed.emit("shutdown", str(exc))

    class ImageView(W.QGraphicsView):
        def __init__(self):
            super().__init__()
            self.setScene(W.QGraphicsScene(self))
            self.setBackgroundBrush(QtGui.QColor("#18232f"))
            self.setDragMode(W.QGraphicsView.DragMode.ScrollHandDrag)
            self.setTransformationAnchor(W.QGraphicsView.ViewportAnchor.AnchorUnderMouse)

        def show_bgr(self, bgr):
            rgb = np.ascontiguousarray(bgr[..., ::-1])
            h, w = rgb.shape[:2]
            image = QtGui.QImage(rgb.data, w, h, rgb.strides[0], QtGui.QImage.Format.Format_RGB888).copy()
            self.scene().clear()
            self.scene().addPixmap(QtGui.QPixmap.fromImage(image))
            self.setSceneRect(0, 0, w, h)
            self.fit_image()

        def fit_image(self):
            self.fitInView(self.sceneRect(), QtCore.Qt.AspectRatioMode.KeepAspectRatio)

        def wheelEvent(self, event):
            self.scale(1.15 if event.angleDelta().y() > 0 else 1 / 1.15,
                       1.15 if event.angleDelta().y() > 0 else 1 / 1.15)
            event.accept()

    class HandEyeWindow(W.QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("手眼标定 · 配对采集")
            self.setFont(QtGui.QFont("Microsoft YaHei UI", 10))
            self.resize(1280, 880)
            self.active = False
            self.busy = None
            self.closing = False
            self.session = None
            self.frame = None
            self.saved = False
            self.saved_count = 0
            root = W.QWidget()
            self.setCentralWidget(root)
            outer = W.QVBoxLayout(root)
            title = W.QLabel("手眼标定  /  图像与 TCP 配对采集")
            title.setStyleSheet("font-size:22px; font-weight:600; padding:8px; color:#183e55")
            outer.addWidget(title)
            row = W.QHBoxLayout()
            outer.addLayout(row, 1)
            side = W.QVBoxLayout()
            row.addLayout(side)
            self.settings = W.QGroupBox("采集设置")
            self.settings.setFixedWidth(310)
            form = W.QFormLayout(self.settings)
            self.camera_ip = W.QLineEdit()
            self.camera_ip.setPlaceholderText("留空：自动连接唯一相机")
            self.robot_ip = W.QLineEdit("192.168.6.12")
            self.sdk_dir = W.QLineEdit(str(EFORT_SDK))
            self.sdk_dir.setToolTip(str(EFORT_SDK))
            sdk_row = W.QWidget()
            sr = W.QHBoxLayout(sdk_row)
            sr.setContentsMargins(0, 0, 0, 0)
            sr.addWidget(self.sdk_dir)
            browse = W.QPushButton("…")
            browse.setFixedWidth(30)
            browse.clicked.connect(self.browse_sdk)
            sr.addWidget(browse)
            self.board = W.QComboBox()
            self.board.addItem("请选择板上实际型号", None)
            for model in BOARDS:
                self.board.addItem(model, model)
            self.mounting = W.QComboBox()
            self.mounting.addItem("请选择相机安装方式", None)
            self.mounting.addItem("眼在手上（随机器人运动）", "eye_in_hand")
            self.mounting.addItem("眼在手外（固定相机）", "eye_to_hand")
            self.translation = W.QDoubleSpinBox()
            self.translation.setRange(0.001, 10)
            self.translation.setDecimals(3)
            self.translation.setValue(0.5)
            self.translation.setSuffix(" mm")
            self.angle = W.QDoubleSpinBox()
            self.angle.setRange(0.001, 10)
            self.angle.setDecimals(3)
            self.angle.setValue(0.2)
            self.angle.setSuffix(" °")
            for label, widget in [("相机 IP", self.camera_ip), ("机器人 IP", self.robot_ip),
                                  ("EFORT SDK", sdk_row), ("标定板", self.board),
                                  ("安装方式", self.mounting), ("前后位置容差", self.translation),
                                  ("前后角度容差", self.angle)]:
                form.addRow(label, widget)
            side.addWidget(self.settings)
            self.begin_button = W.QPushButton("开始连续采集")
            self.begin_button.setMinimumHeight(42)
            self.begin_button.clicked.connect(self.begin_session)
            side.addWidget(self.begin_button)
            self.stop_button = W.QPushButton("停止采集 / 断开设备")
            self.stop_button.clicked.connect(self.stop_session)
            side.addWidget(self.stop_button)
            self.count_label = W.QLabel("已保存 0 帧")
            self.count_label.setStyleSheet("font-size:24px; font-weight:600; padding:12px; color:#127879")
            side.addWidget(self.count_label)
            self.folder_label = W.QLabel("开始后自动建立新的采集批次")
            self.folder_label.setWordWrap(True)
            self.folder_label.setMaximumWidth(310)
            self.folder_label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
            side.addWidget(self.folder_label)
            self.saved_list = W.QListWidget()
            self.saved_list.setMaximumWidth(310)
            side.addWidget(self.saved_list, 1)
            help_label = W.QLabel("操作顺序\n1  开始连续采集\n2  示教器调姿，等待停稳\n3  拍摄，检查识别与坐标\n4  保存一次，再调整下一位姿\n\n拍摄中保持相机和标定板静止。\n程序仅采集，不控制机械臂运动。")
            help_label.setWordWrap(True)
            side.addWidget(help_label)
            content = W.QVBoxLayout()
            row.addLayout(content, 1)
            buttons = W.QHBoxLayout()
            self.capture_button = W.QPushButton("拍摄  ·  F5")
            self.capture_button.setShortcut("F5")
            self.capture_button.setMinimumHeight(42)
            self.capture_button.clicked.connect(self.capture_current)
            self.save_button = W.QPushButton("保存本帧  ·  Ctrl+S")
            self.save_button.setShortcut("Ctrl+S")
            self.save_button.clicked.connect(self.save_current)
            self.fit_button = W.QPushButton("适应图像")
            for button in (self.capture_button, self.save_button, self.fit_button):
                buttons.addWidget(button)
            content.addLayout(buttons)
            self.frame_label = W.QLabel("尚未拍摄")
            content.addWidget(self.frame_label)
            self.image_view = ImageView()
            self.image_view.setMinimumSize(450, 280)
            self.fit_button.clicked.connect(self.image_view.fit_image)
            content.addWidget(self.image_view, 1)
            coords = W.QHBoxLayout()
            self.board_coords = W.QLabel("X = —\nY = —\nZ = —")
            self.tcp_coords = W.QLabel("X / Y / Z = —\nA / B / C = —\n工具：—")
            for name, label in [("板特征点 · 相机侧 SDK 原始 XYZ", self.board_coords),
                                ("机械臂 TCP · 基坐标系", self.tcp_coords)]:
                group = W.QGroupBox(name)
                gl = W.QVBoxLayout(group)
                label.setFont(QtGui.QFont("Consolas", 12))
                label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
                gl.addWidget(label)
                coords.addWidget(group)
            content.addLayout(coords)
            note = W.QLabel("板坐标为首个特征点，非板中心或完整位姿；SDK 未明确该接口单位，保存原值。\nTCP：XYZ 为 mm，ABC 为 EFORT 原生角度（°）。采集为顺序读取，非硬件同步。")
            note.setWordWrap(True)
            content.addWidget(note)
            self.status = W.QLabel("选择标定板与安装方式，然后点击“开始连续采集”。")
            self.status.setWordWrap(True)
            self.status.setStyleSheet("padding:10px; background:#eaf1f5; color:#183e55")
            outer.addWidget(self.status)
            self.output_root = Path(output_root) if output_root is not None else HAND_EYE_CAPTURES
            self.worker = DeviceWorker(self)
            self.worker.done.connect(self.job_done)
            self.worker.failed.connect(self.job_failed)
            self.worker.finished.connect(self.worker_finished)
            self.worker.start()
            self.update_controls()

        def browse_sdk(self):
            path = W.QFileDialog.getExistingDirectory(self, "选择 EFORT SDK 目录", self.sdk_dir.text())
            if path:
                self.sdk_dir.setText(path)
                self.sdk_dir.setToolTip(path)

        def config_snapshot(self):
            return {"camera_ip": self.camera_ip.text().strip(), "robot_ip": self.robot_ip.text().strip(),
                    "sdk_dir": str(Path(self.sdk_dir.text()).resolve()), "board_model": self.board.currentData(),
                    "mounting_mode": self.mounting.currentData(), "max_translation_mm": self.translation.value(),
                    "max_angle_deg": self.angle.value()}

        def update_controls(self):
            idle = not self.busy and not self.closing
            self.settings.setEnabled(idle and not self.active)
            self.begin_button.setEnabled(idle and not self.active)
            self.stop_button.setEnabled(idle and self.active)
            self.capture_button.setEnabled(idle and self.active)
            self.save_button.setEnabled(idle and self.active and self.frame is not None and not self.saved)
            self.count_label.setText(f"已保存 {self.saved_count} 帧")

        def submit(self, op, payload=None):
            if self.busy or self.closing:
                return
            self.busy = op
            self.update_controls()
            self.worker.jobs.put((op, payload))

        def clear_frame(self):
            self.frame = None
            self.saved = False
            self.image_view.scene().clear()
            self.board_coords.setText("X = —\nY = —\nZ = —")
            self.tcp_coords.setText("X / Y / Z = —\nA / B / C = —\n工具：—")
            self.frame_label.setText("尚未拍摄")

        def begin_session(self):
            if self.busy or self.active or self.closing:
                return
            try:
                config = self.config_snapshot()
                validate_config(config)
            except Exception as exc:
                self.status.setText(str(exc))
                return
            self.clear_frame()
            self.status.setText("正在连接相机和机器人，初始化标定板识别……")
            self.submit("start", (config, self.output_root))

        def capture_current(self):
            if self.busy or not self.active or self.closing:
                return
            self.clear_frame()
            self.frame_label.setText("正在拍摄和识别……")
            self.status.setText("正在读取 TCP → 板识别 / 特征点 → TCP；请保持静止。")
            self.submit("capture")

        def save_current(self):
            if self.busy or not self.active or self.frame is None or self.saved or self.closing:
                return
            self.status.setText("正在保存识别结果与配对坐标……")
            self.submit("save", (self.session, self.frame))

        def stop_session(self):
            if self.busy or not self.active or self.closing:
                return
            self.clear_frame()
            self.status.setText("正在断开相机与机器人……")
            self.submit("stop")

        def job_done(self, op, result):
            self.busy = None
            if self.closing:
                return
            if op == "start":
                self.active = True
                self.session = result
                self.saved_count = 0
                self.saved_list.clear()
                self.folder_label.setText("当前批次：\n" + result.name + "\n完整保存路径见悬停提示")
                self.folder_label.setToolTip(str(result))
                self.status.setText("已开始连续采集。用示教器调姿并停稳后，点击“拍摄”。")
            elif op == "capture":
                self.frame = result
                self.image_view.show_bgr(result.image_bgr)
                self.board_coords.setText("\n".join(f"{k} = {v:.6f}" for k, v in zip("XYZ", result.board_xyz)))
                tcp = result.tcp_before
                p = tcp["tcp"]
                self.tcp_coords.setText(f"X {p['x']:.3f}   Y {p['y']:.3f}   Z {p['z']:.3f} mm\n"
                                        f"A {p['a']:.3f}   B {p['b']:.3f}   C {p['c']:.3f} °\n"
                                        f"工具 {tcp['tool_name']}  |  用户系 {tcp['user_frame_name']}")
                self.frame_label.setText(f"识别成功 · 待保存 · 本次耗时 {result.duration_s:.2f} s")
                self.status.setText("检查识别图与配对坐标后点击“保存本帧”。再次拍摄会替换未保存帧。")
            elif op == "save":
                self.saved = True
                self.saved_count = len(list_frames(self.session))
                self.saved_list.addItem(f"{self.saved_count:03d}  ·  {self.frame.completed_at_utc[11:19]} UTC")
                self.saved_list.item(self.saved_list.count() - 1).setToolTip(str(result))
                self.frame_label.setText("本帧已保存 · 不可重复保存")
                self.status.setText(f"已保存 {self.saved_count} 帧。可以用示教器调整下一位姿，然后再次拍摄。")
            elif op == "stop":
                self.active = False
                self.status.setText(f"设备已断开，本批次共保存 {self.saved_count} 帧。再次开始会创建新批次。")
            self.update_controls()

        def job_failed(self, op, message):
            self.busy = None
            if op in ("start", "stop", "shutdown"):
                self.active = False
            if op == "capture":
                self.clear_frame()
                self.frame_label.setText("本次拍摄失败 · 无可保存帧")
            self.status.setText("操作失败：" + message)
            self.update_controls()

        def closeEvent(self, event):
            if self.worker is not None and self.worker.isRunning():
                if not self.closing:
                    self.closing = True
                    self.status.setText("等待当前操作完成，并断开设备后关闭……")
                    self.update_controls()
                    self.worker.jobs.put(("shutdown", None))
                event.ignore()
                return
            event.accept()

        def worker_finished(self):
            if self.closing:
                QtCore.QTimer.singleShot(0, self.close)

    return HandEyeWindow()


def main():
    parser = argparse.ArgumentParser(description="手眼标定配对采集：手动拍摄、只读 TCP、逐帧保存")
    parser.add_argument("--camera-ip", default="")
    parser.add_argument("--robot-ip", default="192.168.6.12")
    parser.add_argument("--sdk-dir", type=Path, default=EFORT_SDK)
    parser.add_argument("--board", choices=BOARDS)
    parser.add_argument("--mounting", choices=("eye_in_hand", "eye_to_hand"))
    parser.add_argument("--output", type=Path, default=HAND_EYE_CAPTURES)
    args = parser.parse_args()
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv[:1])
    window = create_window(output_root=args.output)
    window.camera_ip.setText(args.camera_ip)
    window.robot_ip.setText(args.robot_ip)
    window.sdk_dir.setText(str(args.sdk_dir))
    if args.board:
        window.board.setCurrentIndex(window.board.findData(args.board))
    if args.mounting:
        window.mounting.setCurrentIndex(window.mounting.findData(args.mounting))
    window.show()
    sys.exit(app.exec())
