"""Offline fixed-point hand-eye calibration; never connects to hardware."""
import argparse
from io import BytesIO
from pathlib import Path
import sys

import numpy as np
from PySide6.QtCore import QThread, QTimer, Qt
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QHeaderView,
    QLabel, QLineEdit, QMainWindow, QPlainTextEdit, QPushButton, QSpinBox,
    QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from data_io.hand_eye_calibration import load_dataset, make_report, save_report
from pipelines.hand_eye_calibration import calibrate_and_validate, split_indices
from project_paths import HAND_EYE_CAPTURES


class Job(QThread):
    def __init__(self, function, parent):
        super().__init__(parent)
        self.function, self.result, self.error = function, None, None

    def run(self):
        try:
            self.result = self.function()
        except Exception as exc:
            self.error = str(exc)


class CalibrationWindow(QMainWindow):
    def __init__(self, session=None, output_root=None):
        super().__init__()
        self.dataset = self.split = self.report = self.worker = None
        self.output_root, self.saved_folder = output_root, None
        self._closing = False
        self.setWindowTitle("手眼标定 · 计算与独立验证")
        self.resize(1340, 900)
        body = QWidget()
        self.setCentralWidget(body)
        layout = QVBoxLayout(body)
        heading = QLabel("手眼标定计算  /  眼在手上 · 固定板")
        heading.setStyleSheet("font-size:22px; font-weight:600; padding:8px 0;")
        layout.addWidget(heading)
        folder_row = QHBoxLayout()
        self.folder = QLineEdit(str(session or ""))
        self.folder.setPlaceholderText("选择含 session.json 和 frame_* 的采集批次文件夹")
        self.browse_button, self.load_button = QPushButton("浏览…"), QPushButton("1  读取采集文件夹")
        for widget in (self.folder, self.browse_button, self.load_button): folder_row.addWidget(widget)
        layout.addLayout(folder_row)
        self.dataset_label = QLabel("尚未读取采集数据")
        layout.addWidget(self.dataset_label)

        settings = QHBoxLayout()
        self.ratio = QSpinBox()
        self.ratio.setRange(1, 99)
        self.ratio.setValue(80)
        self.ratio.setSuffix(" %")
        self.seed = QSpinBox()
        self.seed.setRange(0, 2147483647)
        self.seed.setValue(42)
        self.unit = QComboBox()
        self.unit.addItem("毫米 mm（待核对）", "mm")
        self.unit.addItem("米 m（换算为 mm）", "m")
        self.euler = QComboBox()
        for label, order in [("ZYX 内旋：Rz(A) Ry(B) Rx(C)", "ZYX"),
                             ("xyz 外旋：Rz(C) Ry(B) Rx(A)", "xyz"),
                             ("ZYZ 内旋：Rz(A) Ry(B) Rz(C)", "ZYZ"),
                             ("XYZ 内旋：Rx(A) Ry(B) Rz(C)", "XYZ")]:
            self.euler.addItem(label, order)
        for label, widget in [("计算集比例", self.ratio), ("随机种子", self.seed),
                              ("板坐标原始单位", self.unit), ("机器人 ABC 约定", self.euler)]:
            form = QFormLayout()
            form.addRow(label, widget)
            settings.addLayout(form)
        layout.addLayout(settings)
        notice = QLabel("模型前提：相机刚性固定于 TCP，板固定，所有帧为同一物理特征点。"
                        "原始文件未确认板坐标单位/坐标系与 ABC 映射，结果按所选约定解释。")
        notice.setWordWrap(True)
        notice.setStyleSheet("color:#855b16; background:#fff4da; padding:9px;")
        layout.addWidget(notice)
        actions = QHBoxLayout()
        self.split_button = QPushButton("2  随机分组")
        self.solve_button = QPushButton("3  计算并验证")
        self.save_button = QPushButton("4  保存结果")
        self.group_label = QLabel("")
        for widget in (self.split_button, self.solve_button, self.save_button, self.group_label):
            actions.addWidget(widget)
        actions.addStretch()
        layout.addLayout(actions)
        self.metrics = QLabel("读取数据后设置比例，再随机分组、计算。验证集不参与拟合。")
        self.metrics.setStyleSheet("font-size:16px; padding:10px; background:#edf3fa;")
        self.metrics.setWordWrap(True)
        layout.addWidget(self.metrics)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["帧号", "分组", "距离 mm", "ΔX mm", "ΔY mm", "ΔZ mm"])
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        splitter.addWidget(self.table)
        self.tabs = QTabWidget()
        plot_page = QWidget()
        plot_layout = QVBoxLayout(plot_page)
        self.figure = Figure(figsize=(8, 5), constrained_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        plot_layout.addWidget(NavigationToolbar2QT(self.canvas, self))
        plot_layout.addWidget(self.canvas)
        self.tabs.addTab(plot_page, "误差可视化")
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setStyleSheet("font-family:Consolas,'Microsoft YaHei'; font-size:14px;")
        self.tabs.addTab(self.details, "手眼矩阵与说明")
        splitter.addWidget(self.tabs)
        splitter.setSizes([430, 850])
        layout.addWidget(splitter, 1)
        self.status = QLabel("就绪 · 离线计算，无需连接相机或机械臂")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self._settings_widgets = [self.folder, self.browse_button, self.load_button, self.ratio,
                                  self.seed, self.unit, self.euler]
        self.browse_button.clicked.connect(self.browse)
        self.load_button.clicked.connect(self.load)
        self.split_button.clicked.connect(self.make_split)
        self.solve_button.clicked.connect(self.solve)
        self.save_button.clicked.connect(self.save)
        self.folder.textChanged.connect(self.folder_changed)
        for widget in (self.ratio, self.seed): widget.valueChanged.connect(self.parameters_changed)
        for widget in (self.unit, self.euler): widget.currentIndexChanged.connect(self.parameters_changed)
        self.clear_result()
        self.update_buttons()
        if session: QTimer.singleShot(0, self.load)

    def update_buttons(self):
        idle = self.worker is None
        for widget in self._settings_widgets: widget.setEnabled(idle)
        self.split_button.setEnabled(idle and self.dataset is not None)
        self.solve_button.setEnabled(idle and self.split is not None)
        self.save_button.setEnabled(idle and self.report is not None and self.saved_folder is None)

    def clear_result(self):
        self.report = self.saved_folder = None
        self.metrics.setText("验证集只评估，不参与手眼矩阵及固定点位置的拟合。")
        self.details.clear()
        self.figure.clear()
        axis = self.figure.add_subplot(111)
        axis.text(.5, .5, "Load data → Split → Calculate", ha="center", va="center", transform=axis.transAxes)
        axis.set_axis_off()
        self.canvas.draw_idle()

    def folder_changed(self):
        self.dataset = None
        self.dataset_label.setText("路径已变更，请重新读取采集文件夹")
        self.parameters_changed()

    def parameters_changed(self):
        self.split = None
        self.clear_result()
        if self.dataset is not None:
            n = len(self.dataset.frames)
            train = n * self.ratio.value() // 100
            self.group_label.setText(f"预计 {train} 帧计算 / {n - train} 帧验证 · 请重新分组")
        else:
            self.group_label.clear()
        self.fill_table()
        self.update_buttons()

    def browse(self):
        path = QFileDialog.getExistingDirectory(self, "选择采集批次", self.folder.text() or str(HAND_EYE_CAPTURES))
        if path: self.folder.setText(path)

    def start_job(self, function, callback, text):
        self.status.setText(text)
        self._callback = callback
        self.worker = Job(function, self)
        self.worker.finished.connect(self.job_finished)
        self.update_buttons()
        self.worker.start()

    def job_finished(self):
        job = self.worker
        self.worker = None
        if not self._closing:
            try:
                if job.error: raise RuntimeError(job.error)
                self._callback(job.result)
            except Exception as exc:
                self.status.setText(f"失败：{exc}")
        job.deleteLater()
        self.update_buttons()
        if self._closing: self.close()

    def load(self):
        if self.worker is not None: return
        path = self.folder.text().strip()
        self.folder_changed()
        self.start_job(lambda: load_dataset(path), self.loaded, "正在读取、校验采集文件…")

    def loaded(self, dataset):
        self.dataset = dataset
        known_unit = dataset.frames[0]["board"].get("unit")
        if known_unit: self.unit.setCurrentIndex(self.unit.findData(known_unit))
        self.dataset_label.setText(f"已读取 {len(dataset.frames)} 帧  |  板 {dataset.config['board_model']}  |  "
                                   f"工具 {dataset.frames[0]['robot']['tool_name']}  |  忽略失败暂存目录 {dataset.ignored_pending} 个")
        self.parameters_changed()
        self.status.setText("读取完成。设置计算集比例和随机种子，然后随机分组。")

    def make_split(self):
        if self.dataset is None or self.worker is not None: return
        self.clear_result()
        self.split = None
        try:
            self.split = split_indices(len(self.dataset.frames), self.ratio.value() / 100, self.seed.value())
            train, validation = self.split
            self.group_label.setText(f"{len(train)} 帧计算 / {len(validation)} 帧验证 · 种子 {self.seed.value()}")
            self.status.setText("分组完成。蓝色为计算集，橙色为验证集；同一种子及比例可复现同一分组。")
        except Exception as exc:
            self.status.setText(str(exc))
        self.fill_table()
        self.update_buttons()

    def solve(self):
        if self.split is None or self.worker is not None: return
        dataset = self.dataset
        train, validation = (part.copy() for part in self.split)
        fraction, seed = self.ratio.value() / 100, self.seed.value()
        unit, order = self.unit.currentData(), self.euler.currentData()
        self.clear_result()
        self.fill_table()
        def calculate():
            known_unit = dataset.frames[0]["board"].get("unit")
            if known_unit and known_unit != unit:
                raise ValueError("所选单位与采集文件明确记录的单位不一致")
            fit = calibrate_and_validate(dataset.points, dataset.tcp, train, validation, unit, order)
            return make_report(dataset, fit, fraction, seed)
        self.start_job(calculate, self.solved, "正在仅用计算集拟合旋转、平移和固定点，再评估验证集…")

    def solved(self, report):
        self.report = report
        fit = report["fit"]
        t, v = fit["training_metrics"], fit["validation_metrics"]
        self.metrics.setText(f"计算集 {t['count']} 帧：RMSE {t['rmse_mm']:.3f} mm / 最大 {t['max_mm']:.3f} mm\n"
                             f"验证集 {v['count']} 帧：RMSE {v['rmse_mm']:.3f} mm / 最大 {v['max_mm']:.3f} mm")
        matrix = lambda key: np.array2string(np.asarray(fit[key]), precision=8, suppress_small=True)
        self.details.setPlainText(
            "T_tcp_from_camera（相机 → 当前工具 TCP，平移单位 mm）\n" + matrix("T_tcp_from_camera")
            + "\n\np_tcp = R @ p_camera_mm + t\nT_base_from_camera = T_base_from_tcp @ T_tcp_from_camera\n"
            + "\nT_camera_from_tcp（逆变换）\n" + matrix("T_camera_from_tcp")
            + "\n\n由计算集拟合的板固定点（机器人基坐标系，mm）\n" + matrix("fixed_point_base_mm")
            + f"\n\n缩放 Jacobian 条件数：{fit['scaled_jacobian_condition']:.3f}"
            + f"\n相机原始单位假设：{fit['camera_unit_assumption']}；ABC 约定：{fit['robot_euler_order']}"
            + f"\n随机种子：{report['split']['seed']}；计算比例：{report['split']['train_fraction']:.0%}"
            + "\n\n误差定义：每帧点变换到基坐标后，减去仅用计算集拟合的固定点。"
            + "\nRMSE = sqrt(mean(ΔX² + ΔY² + ΔZ²))；验证集不重估固定点。"
            + "\n这是固定点一致性检验，不是独立测量的绝对定位精度。"
            + "\n单点数据不能直接验证标定板姿态；不输出虚构的角度误差。"
            + "\n单位、坐标系及 EFORT 原生 ABC 映射仍需实机核对。"
            + "\nZYX 默认参考 Mech-Mind 的 EFORT 欧拉角表，不能用挑选验证最优的约定代替核对。"
            + "\n若根据验证结果调参、筛帧或反复换种子，最终应另采未使用的数据检验。"
            + ("\n\n提示：" + fit["warning"] if fit["warning"] else ""))
        self.fill_table()
        self.plot_result()
        self.status.setText("计算完成。结果按所选单位与旋转约定解释；可保存矩阵、分组、逐帧误差和图表。")

    def fill_table(self):
        frames = self.dataset.frames if self.dataset else []
        self.table.setRowCount(len(frames))
        train = set(self.split[0]) if self.split is not None else set()
        for i, frame in enumerate(frames):
            group = ("计算" if i in train else "验证") if self.split is not None else "未分组"
            values = [str(frame["index"]), group, "—", "—", "—", "—"]
            if self.report:
                fit = self.report["fit"]
                values[2:] = [f"{v:.4f}" for v in [fit["error_norms_mm"][i], *fit["errors_base_mm"][i]]]
            for j, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(frame["frame_id"])
                if j == 1 and self.split is not None:
                    from PySide6.QtGui import QColor
                    item.setForeground(QColor("#1764a6" if i in train else "#b45a00"))
                self.table.setItem(i, j, item)

    def plot_result(self):
        fit = self.report["fit"]
        self.figure.clear()
        grid = self.figure.add_gridspec(2, 2, height_ratios=[1, 1.15])
        bar = self.figure.add_subplot(grid[0, :])
        scatter = self.figure.add_subplot(grid[1, 0], projection="3d")
        xy = self.figure.add_subplot(grid[1, 1])
        error = np.asarray(fit["errors_base_mm"])
        index = np.asarray(self.report["capture_indices"])
        for key, color, label in [("train_indices", "#2475b0", "Train"), ("validation_indices", "#ed8b23", "Validation")]:
            ids = np.asarray(fit[key])
            bar.bar(index[ids], np.asarray(fit["error_norms_mm"])[ids], color=color, label=label)
            scatter.scatter(*error[ids].T, color=color, label=label, s=30)
            xy.scatter(error[ids, 0], error[ids, 1], color=color, label=label, s=30)
        bar.set(xlabel="Capture frame", ylabel="3D error (mm)", title="Fixed-point residual per frame")
        bar.legend(loc="upper right")
        bar.grid(axis="y", alpha=.25)
        limit = max(float(np.abs(error).max()) * 1.15, .01)
        scatter.scatter([0], [0], [0], marker="*", color="black", s=70)
        scatter.set(xlabel="dX (mm)", ylabel="dY (mm)", zlabel="dZ (mm)",
                    xlim=(-limit, limit), ylim=(-limit, limit), zlim=(-limit, limit), title="Error in robot base frame")
        scatter.set_box_aspect((1, 1, 1))
        xy.scatter([0], [0], marker="*", color="black", s=70)
        xy.axhline(0, color="gray", linewidth=.5)
        xy.axvline(0, color="gray", linewidth=.5)
        xy.set(xlabel="dX (mm)", ylabel="dY (mm)", xlim=(-limit, limit), ylim=(-limit, limit), title="XY projection (target = origin)")
        xy.set_aspect("equal", adjustable="box")
        xy.grid(alpha=.2)
        self.canvas.draw_idle()

    def save(self):
        if self.report is None or self.worker is not None or self.saved_folder is not None: return
        try:
            image = BytesIO()
            self.figure.savefig(image, format="png", dpi=160)
            report, png, root = self.report, image.getvalue(), self.output_root
        except Exception as exc:
            self.status.setText(f"图表导出失败：{exc}")
            return
        self.start_job(lambda: save_report(report, png, root), self.saved, "正在保存计算快照、逐帧误差和图表…")

    def saved(self, folder):
        self.saved_folder = Path(folder)
        self.status.setText(f"已保存：{folder}  （result.json / frame_errors.csv / errors.png）")

    def closeEvent(self, event):
        if self.worker is not None:
            self._closing = True
            self.status.setText("正在等待当前任务结束后关闭…")
            event.ignore()
        else:
            event.accept()


def main(argv=None):
    parser = argparse.ArgumentParser(description="手眼固定点标定：离线读取、随机拆分、求解和独立验证")
    parser.add_argument("--session", type=Path, help="含 session.json 的采集批次文件夹")
    args = parser.parse_args(argv)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    window = CalibrationWindow(args.session)
    window.show()
    app.exec()
