"""Button-based full-data collection; one thread owns every SDK operation."""
import argparse
import json
from pathlib import Path
import queue
import sys

import numpy as np

from project_paths import CAPTURES, EFORT_SDK


def create_window(camera_index=0, output_root=CAPTURES, hand_eye_path="", robot_ip="192.168.6.12",
                  sdk_dir=EFORT_SDK, backend_factory=None):
    from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
    from camera.collection import CollectionDevices, load_preview
    factory = backend_factory or CollectionDevices

    class Worker(C.QThread):
        done = C.Signal(str, object)
        failed = C.Signal(str, str)

        def __init__(self, parent):
            super().__init__(parent)
            self.jobs = queue.Queue()

        def run(self):
            backend = None
            try:
                while True:
                    op, value = self.jobs.get()
                    try:
                        if op == "start":
                            backend = factory()
                            backend.open(value)
                            result = None
                        elif op == "capture": result = backend.capture()
                        elif op == "save": result = backend.save(value)
                        elif op == "load": result = load_preview(value)
                        elif op in ("stop", "shutdown"):
                            try:
                                if backend is not None: backend.close()
                            finally:
                                backend = None
                            if op == "shutdown": break
                            result = None
                        else: raise ValueError(f"未知操作 {op}")
                        self.done.emit(op, result)
                    except Exception as exc:
                        message = str(exc)
                        if op == "start" and backend is not None:
                            try: backend.close()
                            except Exception as cleanup: message += f"；断开失败：{cleanup}"
                            backend = None
                        self.failed.emit(op, message)
                        if op == "shutdown": break
            finally:
                if backend is not None:
                    try: backend.close()
                    except Exception as exc: self.failed.emit("shutdown", str(exc))

    class ImageView(W.QGraphicsView):
        def __init__(self):
            super().__init__()
            self.setScene(W.QGraphicsScene(self))
            self.setBackgroundBrush(G.QColor("#202833"))
            self.setDragMode(W.QGraphicsView.DragMode.ScrollHandDrag)
            self.setTransformationAnchor(W.QGraphicsView.ViewportAnchor.AnchorUnderMouse)

        def show_rgb(self, rgb):
            self.scene().clear()
            if rgb is None:
                item = self.scene().addText("此样本没有法线数据")
                item.setDefaultTextColor(G.QColor("white"))
            else:
                rgb = np.ascontiguousarray(rgb)
                h, w = rgb.shape[:2]
                img = G.QImage(rgb.data, w, h, rgb.strides[0], G.QImage.Format.Format_RGB888).copy()
                self.scene().addPixmap(G.QPixmap.fromImage(img))
            self.setSceneRect(self.scene().itemsBoundingRect())
            self.fit_image()

        def fit_image(self):
            self.fitInView(self.sceneRect(), C.Qt.AspectRatioMode.KeepAspectRatio)

        def wheelEvent(self, event):
            factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
            self.scale(factor, factor)
            event.accept()

    class CollectionWindow(W.QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("相机数据采集 · RGB-D / 法线 / MRAW / 机器人坐标")
            self.setFont(G.QFont("Microsoft YaHei UI", 10))
            self.resize(1380, 920)
            self.connected = self.busy = self.closing = self.unsaved = False
            self.current = self.saved_folder = self.plotter = None
            self.count = 0
            root = W.QWidget()
            self.setCentralWidget(root)
            layout = W.QVBoxLayout(root)
            controls = W.QGroupBox("采集设置（开始后锁定）")
            form = W.QGridLayout(controls)
            self.camera_ip = W.QLineEdit()
            self.camera_ip.setPlaceholderText(f"留空自动发现，相机编号 {camera_index}")
            self.robot_enabled = W.QCheckBox("保存机械臂 TCP 和手眼矩阵")
            self.robot_enabled.setChecked(bool(hand_eye_path))
            self.robot_ip = W.QLineEdit(robot_ip)
            self.sdk = W.QLineEdit(str(sdk_dir))
            self.hand_eye = W.QLineEdit(str(hand_eye_path))
            self.hand_eye.setPlaceholderText("选择手眼计算程序保存的 result.json")
            self.calibration_browse = W.QPushButton("选择标定结果…")
            self.output = W.QLineEdit(str(output_root))
            self.output_browse = W.QPushButton("保存目录…")
            self.save_mraw = W.QCheckBox("保存 MRAW（取消勾选可跳过导出，加快拍摄）")
            self.save_mraw.setChecked(True)
            self.translation = W.QDoubleSpinBox()
            self.translation.setRange(.001, 100)
            self.translation.setDecimals(3)
            self.translation.setValue(.5)
            self.translation.setSuffix(" mm")
            self.angle = W.QDoubleSpinBox()
            self.angle.setRange(.001, 180)
            self.angle.setDecimals(3)
            self.angle.setValue(.2)
            self.angle.setSuffix(" °")
            form.addWidget(W.QLabel("相机 IP"), 0, 0)
            form.addWidget(self.camera_ip, 0, 1)
            form.addWidget(self.robot_enabled, 0, 2)
            form.addWidget(W.QLabel("机器人 IP"), 0, 3)
            form.addWidget(self.robot_ip, 0, 4)
            form.addWidget(W.QLabel("EFORT SDK"), 1, 0)
            form.addWidget(self.sdk, 1, 1, 1, 2)
            form.addWidget(W.QLabel("前后位置 / 角度容差"), 1, 3)
            tolerances = W.QHBoxLayout()
            tolerances.addWidget(self.translation)
            tolerances.addWidget(self.angle)
            form.addLayout(tolerances, 1, 4)
            form.addWidget(W.QLabel("手眼标定"), 2, 0)
            form.addWidget(self.hand_eye, 2, 1, 1, 3)
            form.addWidget(self.calibration_browse, 2, 4)
            form.addWidget(W.QLabel("输出根目录"), 3, 0)
            form.addWidget(self.output, 3, 1, 1, 3)
            form.addWidget(self.output_browse, 3, 4)
            form.addWidget(self.save_mraw, 4, 1, 1, 4)
            layout.addWidget(controls)
            self.settings = controls
            buttons = W.QHBoxLayout()
            self.start_button, self.capture_button = W.QPushButton("开始采集"), W.QPushButton("拍摄一次（F5）")
            self.save_button, self.stop_button = W.QPushButton("保存本帧（Ctrl+S）"), W.QPushButton("停止采集")
            self.load_button, self.fit_button = W.QPushButton("读取已保存样本…"), W.QPushButton("适应图像 / 重置点云")
            self.counter = W.QLabel("本次已保存：0 帧")
            for widget in (self.start_button, self.capture_button, self.save_button, self.stop_button,
                           self.load_button, self.fit_button, self.counter): buttons.addWidget(widget)
            layout.addLayout(buttons)
            notice = W.QLabel("相机保留当前参数组；每帧保存图像、点云和法线，MRAW 可选。"
                             "启用机器人后请停稳拍摄。MRAW 导出可能较慢。")
            notice.setWordWrap(True)
            layout.addWidget(notice)
            self.tabs = W.QTabWidget()
            self.views = [ImageView() for _ in range(4)]
            for widget, name in zip(self.views, ("2D 原图", "深度 Jet", "对齐纹理", "法线方向图")):
                self.tabs.addTab(widget, name)
            self.cloud_page = W.QWidget()
            self.cloud_layout = W.QVBoxLayout(self.cloud_page)
            self.cloud_hint = W.QLabel("切换到此页查看点云；只抽样显示，保存保持完整分辨率。")
            self.cloud_layout.addWidget(self.cloud_hint)
            self.tabs.addTab(self.cloud_page, "三维点云")
            self.details = W.QPlainTextEdit()
            self.details.setReadOnly(True)
            self.tabs.addTab(self.details, "TCP / 手眼矩阵 / 数据说明")
            layout.addWidget(self.tabs, 1)
            self.summary = W.QLabel("尚未拍摄。打开窗口不会连接设备。")
            self.summary.setWordWrap(True)
            layout.addWidget(self.summary)
            self.status = W.QLabel("就绪。选择标定文件后勾选机器人快照，或仅采集相机数据。")
            self.status.setWordWrap(True)
            layout.addWidget(self.status)
            self.worker = Worker(self)
            self.worker.done.connect(self.done)
            self.worker.failed.connect(self.failed)
            self.worker.finished.connect(self.worker_finished)
            self.worker.start()
            self.start_button.clicked.connect(self.start_capture_session)
            self.capture_button.clicked.connect(self.capture_once)
            self.save_button.clicked.connect(self.save_current)
            self.stop_button.clicked.connect(self.stop)
            self.load_button.clicked.connect(self.browse_sample)
            self.fit_button.clicked.connect(self.fit_view)
            self.calibration_browse.clicked.connect(self.browse_calibration)
            self.output_browse.clicked.connect(self.browse_output)
            self.tabs.currentChanged.connect(self.tab_changed)
            self.capture_button.setShortcut("F5")
            self.save_button.setShortcut("Ctrl+S")
            self.update_buttons()

        def update_buttons(self):
            idle = not self.busy and not self.closing
            self.settings.setEnabled(idle and not self.connected)
            self.start_button.setEnabled(idle and not self.connected)
            self.stop_button.setEnabled(idle and self.connected)
            self.capture_button.setEnabled(idle and self.connected)
            self.save_button.setEnabled(idle and self.connected and self.unsaved and self.current is not None)
            self.load_button.setEnabled(idle and not self.connected)

        def submit(self, operation, value=None):
            self.busy = True
            self.update_buttons()
            self.worker.jobs.put((operation, value))

        def clear_frame(self):
            self.current = self.saved_folder = None
            self.unsaved = False
            for view in self.views: view.scene().clear()
            self.details.clear()
            self.summary.setText("尚无当前帧")
            if self.plotter is not None: self.plotter.clear()

        def start_capture_session(self):
            if self.busy or self.connected: return
            if self.robot_enabled.isChecked() and not self.hand_eye.text().strip():
                self.status.setText("请先选择手眼计算结果 result.json")
                return
            if not self.output.text().strip():
                self.status.setText("请选择输出根目录")
                return
            config = dict(camera_ip=self.camera_ip.text().strip(), camera_index=camera_index,
                          robot_enabled=self.robot_enabled.isChecked(), robot_ip=self.robot_ip.text().strip(),
                          sdk_dir=self.sdk.text().strip(), hand_eye_path=self.hand_eye.text().strip(),
                          export_mraw=self.save_mraw.isChecked(),
                          max_translation_mm=self.translation.value(), max_angle_deg=self.angle.value())
            self.session_output = Path(self.output.text()).resolve()
            self.session_mraw = config["export_mraw"]
            self.clear_frame()
            self.count = 0
            self.counter.setText("本次已保存：0 帧")
            self.status.setText("正在校验标定并连接设备…")
            self.submit("start", config)

        def capture_once(self):
            if self.busy or not self.connected: return
            self.clear_frame()
            self.status.setText("正在拍摄、读取法线并暂存本帧 MRAW，请等待…" if self.session_mraw
                                else "正在拍摄并读取法线（本次不导出 MRAW）…")
            self.submit("capture")

        def save_current(self):
            if self.busy or not self.connected or not self.unsaved: return
            self.status.setText("正在保存完整相机数据和拍摄时的坐标快照…")
            self.submit("save", self.session_output)

        def stop(self):
            if self.busy or not self.connected: return
            self.unsaved = False
            self.status.setText("正在释放当前帧和断开设备…")
            self.submit("stop")

        def browse_calibration(self):
            path, _ = W.QFileDialog.getOpenFileName(self, "选择手眼计算结果", self.hand_eye.text(), "JSON (*.json)")
            if path:
                self.hand_eye.setText(path)
                self.robot_enabled.setChecked(True)

        def browse_output(self):
            path = W.QFileDialog.getExistingDirectory(self, "选择保存根目录", self.output.text())
            if path: self.output.setText(path)

        def browse_sample(self):
            path = W.QFileDialog.getExistingDirectory(self, "选择含 metadata.json 的单帧样本目录", self.output.text())
            if path: self.load_sample(path)

        def load_sample(self, path):
            if self.busy or self.connected: return
            self.clear_frame()
            self.status.setText("正在读取已保存样本…")
            self.submit("load", path)

        def done(self, operation, value):
            self.busy = False
            if operation == "start":
                self.connected = True
                self.status.setText("连接成功。停稳后点击拍摄；用示教器调整机器人位置。")
            elif operation in ("capture", "load"):
                self.current = value
                self.unsaved = operation == "capture"
                try:
                    self.show_frame()
                    self.status.setText("拍摄完成，请检查后保存。" if self.unsaved else f"离线样本：{value['folder']}")
                except Exception as exc:
                    self.clear_frame()
                    self.status.setText(f"显示失败：{exc}，请重新拍摄或读取")
            elif operation == "save":
                self.unsaved = False
                self.saved_folder = Path(value)
                self.count += 1
                self.counter.setText(f"本次已保存：{self.count} 帧")
                self.status.setText(f"已保存：{value}；同帧不可再次保存。")
            elif operation == "stop":
                self.connected = False
                self.status.setText("已断开设备。当前画面仅供预览；可读取历史样本或开始新采集。")
            self.update_buttons()

        def failed(self, operation, message):
            self.busy = False
            if operation in ("capture", "load", "start"): self.clear_frame()
            if operation in ("start", "stop"): self.connected = False
            self.status.setText(f"{operation} 失败：{message}")
            self.update_buttons()

        def show_frame(self):
            value = self.current
            for view, rgb in zip(self.views, value["images"]): view.show_rgb(rgb)
            mraw = ("MRAW 已关闭" if value["metadata"].get("capture_options", {}).get("export_mraw") is False
                    else "无 MRAW（未记录）") if value["mraw_bytes"] is None else f"MRAW {value['mraw_bytes'] / 1024**2:.1f} MiB"
            context = value["robot_context"]
            normal = "有法线" if value["images"][3] is not None else "无法线（旧样本）"
            self.summary.setText(f"{normal}  |  {mraw}  |  有效点 {value['valid_points']:,} / 显示 {value['display_points']:,}"
                                 + ("  |  已记录 TCP 与手眼矩阵" if context else "  |  无机器人快照"))
            description = ("图像：RGB 显示；保存原始 BGR/灰度。坐标：相机系，mm。\n"
                           "法线图：nx/ny/nz 归一化后映射到 RGB；无效点黑色，原始法线保留。\n"
                           "MRAW 是 SDK 虚拟设备文件，本窗口显示保存状态，不解析回放。\n"
                           "点云只为显示最多抽样 200000 点，文件保留完整原始数组。\n\n")
            if context:
                before = context["robot_before"]
                pose = before["tcp"]
                description += (f"TCP 读取时间：{before['read_at_utc']}\n工具：{before['tool_name']}，基坐标系\n"
                                + "  ".join(f"{k.upper()}={pose[k]:.4f}" for k in "xyzabc")
                                + "\nXYZ:mm；ABC:原生度数\n\n")
                for key in ("T_tcp_from_camera", "T_base_from_tcp", "T_base_from_camera"):
                    description += key + " (mm)\n" + np.array2string(np.asarray(context[key]), precision=7) + "\n\n"
                description += ("矩阵继承标定结果的单位/ABC 假设；SDK 点云与标定特征点坐标系的一致性仍需核对。\n"
                                "前后 TCP 顺序读取，不是硬件同步；保存时不重新读取。\n\n"
                                + json.dumps(context, ensure_ascii=False, indent=2))
            else: description += "本帧没有机器人坐标与手眼矩阵。\n"
            self.details.setPlainText(description)
            if self.tabs.currentIndex() == 4: self.show_cloud()

        def show_cloud(self):
            if self.current is None: return
            if self.plotter is None:
                import pyvista as pv
                from pyvistaqt import QtInteractor
                self.plotter = QtInteractor(self.cloud_page)
                self.plotter.set_background("#202833")
                self.plotter.iren.style.SetMouseWheelMotionFactor(.2)
                self.cloud_layout.addWidget(self.plotter)
            import pyvista as pv
            self.plotter.clear()
            if len(self.current["cloud_xyz"]):
                cloud = pv.PolyData(self.current["cloud_xyz"])
                self.plotter.add_points(cloud, scalars=self.current["cloud_rgb"], rgb=True, point_size=2)
                self.plotter.reset_camera()
            self.plotter.add_axes()
            self.plotter.render()

        def tab_changed(self, index):
            try:
                if index < 4: C.QTimer.singleShot(0, self.views[index].fit_image)
                elif index == 4: self.show_cloud()
            except Exception as exc: self.status.setText(f"点云显示失败：{exc}")

        def fit_view(self):
            index = self.tabs.currentIndex()
            if index < 4: self.views[index].fit_image()
            elif index == 4 and self.plotter is not None: self.plotter.reset_camera()

        def closeEvent(self, event):
            if self.worker.isRunning():
                if not self.closing:
                    self.closing = True
                    self.update_buttons()
                    self.status.setText("正在等待任务完成、释放 MRAW 并断开设备…")
                    self.worker.jobs.put(("shutdown", None))
                event.ignore()
            else:
                if self.plotter is not None: self.plotter.close()
                event.accept()

        def worker_finished(self):
            if self.closing: self.close()

    return CollectionWindow()


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if "--legacy" in arguments:
        from camera.preview import main as legacy_main
        sys.argv = [sys.argv[0], *[a for a in arguments if a != "--legacy"]]
        return legacy_main()
    parser = argparse.ArgumentParser(description="完整相机采集 GUI：图像、法线、MRAW 与可选机器人快照")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--output", type=Path, default=CAPTURES)
    parser.add_argument("--hand-eye", default="", help="手眼计算结果 result.json；指定后默认启用机器人快照")
    parser.add_argument("--robot-ip", default="192.168.6.12")
    parser.add_argument("--sdk-dir", type=Path, default=EFORT_SDK)
    parser.add_argument("--legacy", action="store_true", help="使用原 OpenCV 预览与参数 CLI")
    args = parser.parse_args(arguments)
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    window = create_window(args.camera, args.output, args.hand_eye, args.robot_ip, args.sdk_dir)
    window.show()
    app.exec()
