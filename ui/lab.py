"""Offline capture browser and pipeline workbench (no camera connection)."""

import argparse
from pathlib import Path
import sys

from ui.views import (blend_mask_rgb, depth_jet_rgb, display_cloud, normals_rgb,
                       display_rgb, display_to_pixel, masked_cloud_colors)
from data_io.samples import list_samples, load_sample, masked_aligned_points
from data_io.images import IMAGE_FILTER, import_images, list_images, load_image
from pipelines.sam2 import create_predictor, run_sam2, scan_sam2_models
from pipelines.polygon_prompt import polygon_prompt
from pipelines.plane import grow_plane
from pipelines.vlm import request_vlm
from data_io.results import save_result, save_vlm_result
from project_paths import CAPTURES, IMAGES_2D, LAB_SETTINGS, RESULTS


def main() -> None:
    parser = argparse.ArgumentParser(description="Mech-Eye 离线算法测试平台")
    parser.add_argument("--captures", type=Path, default=CAPTURES,
                        help="已保存样本目录")
    parser.add_argument("--images-2d", type=Path, default=IMAGES_2D,
                        help="导入的纯 2D 图片存放目录")
    parser.add_argument("--max-points", type=int, default=200_000,
                        help="3D 显示点数上限；原始样本不降采样")
    parser.add_argument("--sam2-dir", type=Path, default=None, help="本地 SAM2 仓库文件夹")
    parser.add_argument("--results", type=Path, default=RESULTS,
                        help="算法结果输出目录")
    args = parser.parse_args()
    if args.max_points < 1:
        parser.error("--max-points 必须为正整数")

    try:
        import cv2
        from PySide6.QtCore import Qt, QThread, Signal, QSettings
        from PySide6.QtGui import QFont, QImage, QPixmap
        from PySide6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QListWidget,
                                       QScrollArea, QSlider, QSplitter, QVBoxLayout,
                                       QWidget, QDoubleSpinBox, QSpinBox)
        from pyvistaqt import QtInteractor
        from ui.vlm_panel import VlmPanel
        from ui.controls import ParameterWheelGuard
        from ui.cad_panel import CadPanel
        from ui.language import (language, QCheckBox, QComboBox, QFileDialog, QLabel,
                                 QLineEdit, QMainWindow, QMessageBox, QPushButton, QTabWidget)
    except ImportError as exc:
        raise SystemExit("离线 GUI 缺少依赖。请在 mecheye 环境执行："
                         "python -m pip install -r requirements.txt\n"
                         f"原始错误：{exc}") from exc

    class FitImage(QLabel):
        """Scale a source RGB image to the available tab area, preserving aspect."""

        prompted = Signal(object)

        def __init__(self):
            super().__init__("请选择样本")
            self.source = None
            self.base_rgb = None
            self.mask = None
            self.mask_alpha = 0.45
            self.foreground = ()
            self.background = ()
            self.box = None
            self.tool = None
            self.polygon = self.auto_background = ()
            self.polygon_closed = False
            self.drag_start = None
            self.drag_end = None
            self.setAlignment(Qt.AlignCenter)
            self.setMinimumSize(200, 160)
            self.setStyleSheet("background: #17191c; color: #cccccc")

        def set_rgb(self, rgb):
            self.base_rgb = rgb
            self.mask = None
            self.foreground = ()
            self.background = ()
            self.box = None
            self.drag_start = self.drag_end = None
            self.polygon = self.auto_background = ()
            self.polygon_closed = False
            self._rebuild()

        def clear_image(self):
            self.source = self.base_rgb = self.mask = None
            self.foreground = self.background = ()
            self.box = self.drag_start = self.drag_end = None
            self.polygon = self.auto_background = ()
            self.polygon_closed = False
            self.clear()
            self.setText("请选择样本")

        def set_annotations(self, mask, foreground, background, box, *, polygon=(),
                            polygon_closed=False, auto_background=()):
            self.mask = mask
            self.foreground = tuple(foreground)
            self.background = tuple(background)
            self.box = box
            self.polygon = tuple(polygon)
            self.polygon_closed = polygon_closed
            self.auto_background = tuple(auto_background)
            self._rebuild()

        def _rebuild(self):
            if self.base_rgb is None:
                return
            rgb = (blend_mask_rgb(self.base_rgb, self.mask, self.mask_alpha)
                   if self.mask is not None else self.base_rgb.copy())
            for u, v in self.foreground:
                cv2.circle(rgb, (u, v), 7, (30, 240, 50), 2)
            for u, v in self.background:
                if (u, v) not in self.auto_background:
                    cv2.circle(rgb, (u, v), 7, (255, 60, 60), 2)
            for u, v in self.auto_background:
                cv2.drawMarker(rgb, (u, v), (255, 140, 40), cv2.MARKER_TILTED_CROSS, 10, 2)
            if self.polygon:
                for index, point in enumerate(self.polygon):
                    cv2.circle(rgb, point, 4, (60, 180, 255), -1)
                    cv2.putText(rgb, str(index+1), (point[0]+5, point[1]-5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 180, 255), 1)
                    if index:
                        cv2.line(rgb, self.polygon[index-1], point, (60, 180, 255), 2)
                if self.polygon_closed:
                    cv2.line(rgb, self.polygon[-1], self.polygon[0], (60, 180, 255), 2)
            draw_box = self.box
            if self.drag_start is not None and self.drag_end is not None:
                draw_box = (*self.drag_start, *self.drag_end)
            if draw_box is not None:
                cv2.rectangle(rgb, draw_box[:2], draw_box[2:], (255, 220, 50), 2)
            height, width = rgb.shape[:2]
            image = QImage(rgb.data, width, height, rgb.strides[0], QImage.Format_RGB888)
            self.source = QPixmap.fromImage(image.copy())
            self._fit()

        def _pixel(self, position):
            if self.base_rgb is None or self.pixmap() is None:
                return None
            height, width = self.base_rgb.shape[:2]
            pixmap = self.pixmap()
            return display_to_pixel(position.x(), position.y(),
                                    (self.width(), self.height()),
                                    (pixmap.width(), pixmap.height()), (width, height))

        def mousePressEvent(self, event):
            pixel = self._pixel(event.position()) if event.button() == Qt.LeftButton else None
            if pixel is not None and self.tool in ("positive", "negative", "seed", "vertex", "section"):
                self.prompted.emit((self.tool, pixel))
            elif pixel is not None and self.tool == "box":
                self.drag_start = pixel
                self.drag_end = pixel
                self._rebuild()
            super().mousePressEvent(event)

        def mouseMoveEvent(self, event):
            if self.drag_start is not None:
                pixel = self._pixel(event.position())
                if pixel is not None:
                    self.drag_end = pixel
                    self._rebuild()
            super().mouseMoveEvent(event)

        def mouseReleaseEvent(self, event):
            if self.drag_start is not None:
                end = self._pixel(event.position())
                start = self.drag_start
                self.drag_start = self.drag_end = None
                if end is not None:
                    x0, x1 = sorted((start[0], end[0]))
                    y0, y1 = sorted((start[1], end[1]))
                    if x0 < x1 and y0 < y1:
                        self.prompted.emit(("box", (x0, y0, x1, y1)))
                self._rebuild()
            super().mouseReleaseEvent(event)

        def resizeEvent(self, event):
            super().resizeEvent(event)
            self._fit()

        def _fit(self):
            if self.source is not None:
                self.setPixmap(self.source.scaled(self.size(), Qt.KeepAspectRatio,
                                                  Qt.SmoothTransformation))

    class ReadWorker(QThread):
        """Keep directory validation and NPZ decompression off the UI thread."""

        done = Signal(object)
        failed = Signal(str)

        def __init__(self, read):
            super().__init__()
            self.read = read

        def run(self):
            try:
                self.done.emit(self.read())
            except Exception as exc:
                self.failed.emit(str(exc))

    class LabWindow(QMainWindow):
        def __init__(self):
            super().__init__()
            self.settings = QSettings(str(LAB_SETTINGS), QSettings.IniFormat)
            language.set(self.settings.value("language", "zh", type=str))
            self.setWindowTitle("Mech-Eye 离线测试平台")
            self.setFont(QFont("Microsoft YaHei UI", 10))
            self.resize(1500, 880)
            self.sample = None
            self.capture_root = args.captures
            self.reader = None
            self.select_first_after_read = False
            self.prompts = []
            self.polygon_box = None
            self.auto_negative = []
            self.sam_result = None
            self.plane_result = None
            self.sam_run_context = None
            self.plane_run_context = None
            self.closing = False
            self.plane_seed = None
            self.sam_predictor = None
            self.sam_model_key = None
            self.cloud_points = self.cloud_rgb = self.cloud_ids = None
            args.images_2d.mkdir(parents=True, exist_ok=True)

            self.samples = QListWidget()
            self.samples.currentRowChanged.connect(self.choose_sample)
            self.source_kind = QComboBox()
            self.source_kind.addItems(("已保存相机样本", "纯 2D 图像"))
            self.source_kind.currentIndexChanged.connect(self.refresh_samples)
            self.import_button = QPushButton("导入 2D 图片（可多选）")
            self.import_button.clicked.connect(self._import_files)
            self.import_folder_button = QPushButton("导入图片文件夹")
            self.import_folder_button.clicked.connect(self._import_folder)
            self.refresh_button = QPushButton("刷新列表")
            self.refresh_button.clicked.connect(self.refresh_samples)
            self.capture_folder_button = QPushButton("打开采集目录或单帧样本")
            self.capture_folder_button.clicked.connect(self._open_capture_folder)
            left = QWidget()
            left_box = QVBoxLayout(left)
            left_box.addWidget(QLabel("语言 / Language"))
            self.language_choice = QComboBox()
            self.language_choice.addItem("中文", "zh")
            self.language_choice.addItem("English", "en")
            self.language_choice.setCurrentIndex(1 if language.code == "en" else 0)
            self.language_choice.currentIndexChanged.connect(self._change_language)
            left_box.addWidget(self.language_choice)
            left_box.addWidget(QLabel("输入来源"))
            left_box.addWidget(self.source_kind)
            left_box.addWidget(self.capture_folder_button)
            left_box.addWidget(self.samples)
            left_box.addWidget(self.import_button)
            left_box.addWidget(self.import_folder_button)
            left_box.addWidget(self.refresh_button)

            self.aligned_view = FitImage()
            self.aligned_view.prompted.connect(self._add_prompt)
            self.depth_view = FitImage()
            self.normal_view = FitImage()
            self.cloud_view = QtInteractor(self)
            self.tabs = QTabWidget()
            self.tabs.addTab(self.aligned_view, "对齐纹理 2D")
            self.tabs.addTab(self.depth_view, "深度 Jet")
            self.tabs.addTab(self.cloud_view.interactor, "点云 3D")
            self.tabs.addTab(self.normal_view, "法线图")
            left_box.addWidget(QLabel("点云着色"))
            self.cloud_color = QComboBox()
            self.cloud_color.addItems(("纹理", "深度 Jet"))
            self.cloud_color.currentIndexChanged.connect(lambda _: self._draw_cloud(reset=False))
            left_box.addWidget(self.cloud_color)

            self.route = QComboBox()
            self.route.addItems(("人工提示 + SAM2", "种子点平面生长", "VLM + SAM2"))
            self.route.currentIndexChanged.connect(self._route_changed)
            self.route_state = QLabel("")
            self.route_state.setWordWrap(True)
            self.sam_panel = QWidget()
            sam_box = QVBoxLayout(self.sam_panel)
            sam_box.addWidget(QLabel("在“对齐纹理 2D”图上提示："))
            self.prompt_tool = QComboBox()
            self.prompt_tool.addItems(("正点", "负点", "画框", "多边形"))
            self.prompt_tool.currentIndexChanged.connect(self._tool_changed)
            sam_box.addWidget(self.prompt_tool)
            edit_row = QHBoxLayout()
            undo = QPushButton("撤销")
            undo.clicked.connect(self._undo_prompt)
            clear = QPushButton("清空")
            clear.clicked.connect(self._clear_prompts)
            edit_row.addWidget(undo)
            edit_row.addWidget(clear)
            sam_box.addLayout(edit_row)
            self.prompt_info = QLabel("尚无提示")
            self.prompt_info.setWordWrap(True)
            sam_box.addWidget(self.prompt_info)
            self.polygon_panel = QWidget()
            polygon_layout = QVBoxLayout(self.polygon_panel)
            self.close_polygon_button = QPushButton("闭合多边形 / 生成提示")
            self.close_polygon_button.clicked.connect(self._close_polygon)
            polygon_layout.addWidget(self.close_polygon_button)
            self.auto_negative_enabled = QCheckBox("自动添加负点（橙色 ×）")
            self.auto_negative_enabled.setChecked(True)
            polygon_layout.addWidget(self.auto_negative_enabled)
            polygon_layout.addWidget(QLabel("自动负点数量上限"))
            self.negative_count = QSpinBox()
            self.negative_count.setRange(1, 128)
            self.negative_count.setValue(16)
            polygon_layout.addWidget(self.negative_count)
            polygon_layout.addWidget(QLabel("边界避让距离（原图像素）"))
            self.negative_margin = QDoubleSpinBox()
            self.negative_margin.setRange(0, 1000)
            self.negative_margin.setValue(5.0)
            polygon_layout.addWidget(self.negative_margin)
            self.polygon_info = QLabel("依次点击至少 3 个顶点后闭合；顶点不作为 SAM 正点。")
            self.polygon_info.setWordWrap(True)
            polygon_layout.addWidget(self.polygon_info)
            sam_box.addWidget(self.polygon_panel)
            self.polygon_panel.hide()
            self.auto_negative_enabled.toggled.connect(self._polygon_settings_changed)
            self.negative_count.valueChanged.connect(self._polygon_settings_changed)
            self.negative_margin.valueChanged.connect(self._polygon_settings_changed)
            self.vlm_panel = VlmPanel()
            self.vlm_panel.request_clicked.connect(self._run_vlm)
            self.vlm_panel.save_clicked.connect(self._save_vlm)
            self.vlm_panel.prompt_changed.connect(self._vlm_prompt_changed)
            self.tabs.addTab(self.vlm_panel.response_view, "VLM 回复")
            self.model_panel = QWidget()
            model_layout = QVBoxLayout(self.model_panel)
            model_layout.addWidget(QLabel("本地 SAM2 模型文件夹"))
            initial_model_dir = (str(args.sam2_dir) if args.sam2_dir else
                                 self.settings.value("sam2_dir", "", type=str))
            self.model_dir = QLineEdit(initial_model_dir)
            self.model_dir.setPlaceholderText("包含 checkpoints/ 和 sam2/configs/ 的文件夹")
            self.model_dir.editingFinished.connect(self._scan_models)
            model_row = QHBoxLayout()
            model_row.addWidget(self.model_dir)
            browse = QPushButton("浏览")
            browse.clicked.connect(self._browse_model_dir)
            model_row.addWidget(browse)
            model_layout.addLayout(model_row)
            scan = QPushButton("扫描模型")
            scan.clicked.connect(self._scan_models)
            model_layout.addWidget(scan)
            self.models = QComboBox()
            model_layout.addWidget(self.models)
            self.sam_output_panel = QWidget()
            output_layout = QVBoxLayout(self.sam_output_panel)
            self.run_button = QPushButton("运行 SAM2")
            self.run_button.clicked.connect(self._run_sam2)
            output_layout.addWidget(self.run_button)
            self.candidates = QComboBox()
            self.candidates.currentIndexChanged.connect(self._candidate_changed)
            output_layout.addWidget(self.candidates)
            output_layout.addWidget(QLabel("mask 透明度"))
            opacity = QSlider(Qt.Horizontal)
            opacity.setRange(0, 100)
            opacity.setValue(45)
            opacity.valueChanged.connect(self._mask_opacity_changed)
            self.opacity = opacity
            output_layout.addWidget(opacity)
            self.sam_info = QLabel("等待模型结果")
            self.sam_info.setWordWrap(True)
            output_layout.addWidget(self.sam_info)
            self.cad_button = QPushButton("检查 CAD 配准")
            self.cad_button.clicked.connect(self._open_cad)
            output_layout.addWidget(self.cad_button)
            self.cad_image = FitImage()
            self.cad_panel = CadPanel(self, self.cad_image)
            self.tabs.addTab(self.cad_image, "CAD 配准")
            self.tabs.setTabVisible(self.tabs.indexOf(self.cad_image), False)
            self.tabs.currentChanged.connect(self._cad_tab_changed)
            self.plane_panel = QWidget()
            plane_box = QVBoxLayout(self.plane_panel)
            plane_box.addWidget(QLabel("点击对齐纹理上的平面内部作为种子"))
            self.plane_controls = {}
            self.plane_defaults = {}
            for key, label, default, maximum in (
                ("seed_radius", "种子拟合半径（像素）", 8, 100),
                ("normal_radius", "法线差分半径（像素）", 2, 30),
                ("angle_deg", "法线与种子平面夹角（°）", 25.0, 89.0),
                ("distance_mm", "到种子平面距离（mm）", 2.0, 100.0),
                ("max_step_mm", "相邻点最大距离（mm）", 5.0, 500.0)):
                control = QSpinBox() if isinstance(default, int) else QDoubleSpinBox()
                control.setRange(1 if isinstance(default, int) else 0.01, maximum)
                control.setValue(default)
                self.plane_controls[key] = control
                self.plane_defaults[key] = default
                plane_box.addWidget(QLabel(label))
                plane_box.addWidget(control)
            self.plane_button = QPushButton("运行平面生长")
            self.plane_button.clicked.connect(self._run_plane)
            plane_box.addWidget(self.plane_button)
            self.plane_info = QLabel("尚未选择种子")
            self.plane_info.setWordWrap(True)
            plane_box.addWidget(self.plane_info)
            self.info = QLabel("未选择样本")
            self.info.setWordWrap(True)
            self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
            right = QWidget()
            right_box = QVBoxLayout(right)
            right_box.addWidget(QLabel("测试路线"))
            right_box.addWidget(self.route)
            right_box.addWidget(self.route_state)
            self.reset_parameters = QPushButton("恢复默认调参值")
            self.reset_parameters.clicked.connect(self._reset_parameters)
            right_box.addWidget(self.reset_parameters)
            right_box.addWidget(self.sam_panel)
            right_box.addWidget(self.plane_panel)
            right_box.addWidget(self.vlm_panel)
            right_box.addWidget(self.model_panel)
            right_box.addWidget(self.sam_output_panel)
            right_box.addWidget(self.cad_panel)
            self.cad_panel.hide()
            self.save_button = QPushButton("保存本次结果")
            self.save_button.setEnabled(False)
            self.save_button.clicked.connect(self._save_current_result)
            right_box.addWidget(self.save_button)
            right_box.addWidget(QFrame())
            right_box.addWidget(QLabel("当前样本"))
            right_box.addWidget(self.info)
            right_box.addStretch()

            splitter = QSplitter()
            splitter.addWidget(left)
            splitter.addWidget(self.tabs)
            right_scroll = QScrollArea()
            right_scroll.setWidgetResizable(True)
            right_scroll.setWidget(right)
            self.parameter_wheel_guard = ParameterWheelGuard(right_scroll)
            splitter.addWidget(right_scroll)
            splitter.setStretchFactor(0, 0)
            splitter.setStretchFactor(1, 1)
            splitter.setStretchFactor(2, 0)
            splitter.setSizes((190, 910, 400))
            root = QWidget()
            layout = QHBoxLayout(root)
            layout.addWidget(splitter)
            self.setCentralWidget(root)
            self.statusBar().showMessage("离线模式：不会连接相机")
            self._route_changed(0)
            if self.model_dir.text().strip():
                self._scan_models()
            self.refresh_samples()

        def _reset_parameters(self):
            self.vlm_panel.reset_parameters()
            for name, value in self.plane_defaults.items():
                self.plane_controls[name].setValue(value)
            self.opacity.setValue(45)
            self.auto_negative_enabled.setChecked(True)
            self.negative_count.setValue(16)
            self.negative_margin.setValue(5.0)
            self.statusBar().showMessage("已恢复 VLM / 平面生长 / 多边形负点默认参数及 mask 透明度")

        def _route_changed(self, _index):
            if self.route.currentIndex() == 1 and not (self.sample and self.sample.has_depth):
                self.route.setCurrentIndex(0)
                return
            manual = self.route.currentIndex() == 0
            plane = self.route.currentIndex() == 1
            vlm = self.route.currentIndex() == 2
            self.sam_panel.setVisible(manual)
            self.plane_panel.setVisible(plane)
            self.vlm_panel.setVisible(vlm)
            self.tabs.setTabVisible(self.tabs.indexOf(self.vlm_panel.response_view), vlm)
            self.model_panel.setVisible(manual or vlm)
            self.sam_output_panel.setVisible(manual or vlm)
            self.aligned_view.tool = (("positive", "negative", "box", "vertex")[self.prompt_tool.currentIndex()]
                                      if manual else "seed" if plane else self._vlm_tool() if vlm else None)
            self.route_state.setText("在对齐纹理上选点或画框。" if manual else
                                     "固定种子平面 + 局部法线 + 四邻域连通。" if plane else
                                     "先单独测试 VLM；可用自由文本、目标框、目标点或坡口四点，检查提示后运行 SAM2。")
            self._clear_result()
            self._update_prompt_view()
            self._draw_cloud(reset=False)

        def _run_plane(self):
            if self.reader is not None:
                return
            if self.sample is None or not self.sample.has_depth or self.plane_seed is None:
                self.plane_info.setText("请先选样本并点击一个平面种子")
                return
            sample = self.sample
            seed = self.plane_seed
            params = {key: control.value() for key, control in self.plane_controls.items()}
            self.plane_run_context = {"seed_uv": seed, **params}
            self.plane_info.setText("计算局部法线与平面连通区域中…")
            self.plane_button.setEnabled(False)
            self._read(lambda: grow_plane(sample.xyz_aligned_mm, sample.valid_aligned,
                                         seed, **params), self._plane_ready, "平面生长")

        def _plane_ready(self, result):
            self.plane_result = result
            self.save_button.setEnabled(True)
            self.plane_info.setText(f"种子：{self.plane_seed}\n平面点：{result.mask.sum():,}\n"
                                    f"占全部有效点：{result.valid_fraction:.1%}\n"
                                    f"到种子平面 RMS：{result.rms_mm:.3f} mm")
            self._update_prompt_view()
            self._draw_cloud(reset=False)

        def _tool_changed(self, index):
            if self.route.currentIndex() == 0:
                self.aligned_view.tool = ("positive", "negative", "box", "vertex")[index]
            self.polygon_panel.setVisible(index == 3 or bool(self._polygon_vertices()))

        def _mask_opacity_changed(self, value):
            self.aligned_view.mask_alpha = value / 100
            self._update_prompt_view()

        def _browse_model_dir(self):
            chosen = QFileDialog.getExistingDirectory(self, "选择 SAM2 仓库文件夹",
                                                      self.model_dir.text())
            if chosen:
                self.model_dir.setText(chosen)
                self._scan_models()

        def _scan_models(self):
            folder = self.model_dir.text().strip()
            models = scan_sam2_models(folder) if folder else []
            self.models.clear()
            for model in models:
                self.models.addItem(model.name, model)
            self.sam_info.setText(f"找到 {len(models)} 个 checkpoint/config 配对" if models else
                                  "未找到配对模型；请选择包含 checkpoints/ 和 sam2/configs/ 的文件夹")
            if models:
                self.settings.setValue("sam2_dir", str(Path(folder).resolve()))
                self.settings.sync()
                if self.settings.status() != QSettings.NoError:
                    self.sam_info.appendText("\n模型可用，但路径记忆写入失败，请检查项目目录权限。")

        def _vlm_tool(self):
            target = self.vlm_panel.selected_prompt
            if target and target["kind"] == "quad":
                return None  # Edit ordered corner coordinates in the VLM panel.
            return ("box" if target["kind"] == "box" else "positive") if target else None

        def _vlm_prompt_changed(self):
            if self.route.currentIndex() == 2:
                self.aligned_view.tool = self._vlm_tool()
                self._clear_result()
                self._update_prompt_view()

        def _run_vlm(self):
            if self.reader is not None:
                return
            if self.sample is None:
                self.vlm_panel.info.setText("请先选择样本")
                return
            try:
                context, api_key = self.vlm_panel.prepare_request()
            except ValueError as exc:
                self.vlm_panel.info.setText(str(exc))
                return
            sample_id = self.sample.sample_id
            aligned_bgr = self.sample.aligned_bgr
            self.vlm_panel.clear_reply()
            self.vlm_panel.info.setText("正在发送对齐彩色图与 Prompt，等待 VLM 回复…")
            self.vlm_panel.request_button.setEnabled(False)

            def predict():
                try:
                    reply = request_vlm(aligned_bgr, context["prompt"], context["endpoint"],
                                        context["model"], api_key, timeout=context["timeout"],
                                        temperature=context["temperature"], max_tokens=context["max_tokens"])
                    return sample_id, reply, context
                except (ValueError, RuntimeError) as exc:
                    raise RuntimeError(str(exc)) from None
                except Exception:
                    raise RuntimeError("VLM 请求失败；服务或响应格式异常") from None

            self._read(predict, self._vlm_ready, "VLM")

        def _vlm_ready(self, payload):
            sample_id, reply, request_context = payload
            if self.sample is None or self.sample.sample_id != sample_id:
                return
            self.vlm_panel.accept_reply(reply, request_context)
            self.tabs.setCurrentWidget(self.aligned_view if self.vlm_panel.selected_prompt
                                       else self.vlm_panel.response_view)

        def _save_vlm(self):
            if self.sample is None or self.vlm_panel.reply is None:
                return
            try:
                folder = save_vlm_result(args.results, self.sample, self.vlm_panel.report())
            except Exception as exc:
                QMessageBox.critical(self, "保存 VLM 结果失败", str(exc))
                return
            self.vlm_panel.info.setText(f"VLM 实验已保存：{folder}")
            self.statusBar().showMessage(f"VLM 实验已保存：{folder}")

        def _prompt_parts(self):
            positive = [value for kind, value in self.prompts if kind == "positive"]
            negative = [value for kind, value in self.prompts if kind == "negative"]
            boxes = [value for kind, value in self.prompts if kind == "box"]
            negative = list(dict.fromkeys(negative + self.auto_negative))
            return positive, negative, self.polygon_box or (boxes[-1] if boxes else None)

        def _polygon_vertices(self):
            return [value for kind, value in self.prompts if kind == "vertex"]

        def _polygon_closed(self):
            return any(kind == "polygon_close" for kind, _ in self.prompts)

        def _make_polygon_prompt(self):
            return polygon_prompt(self._polygon_vertices(), self.sample.aligned_bgr.shape,
                                  negative_count=self.negative_count.value() if self.auto_negative_enabled.isChecked() else 0,
                                  margin_px=self.negative_margin.value(),
                                  positive_points=[value for kind, value in self.prompts if kind == "positive"])

        def _recompute_polygon(self):
            self.polygon_box = None
            self.auto_negative = []
            vertices = self._polygon_vertices()
            enabled = self.auto_negative_enabled.isChecked()
            self.negative_count.setEnabled(enabled)
            self.negative_margin.setEnabled(enabled)
            self.polygon_panel.setVisible(self.prompt_tool.currentIndex() == 3 or bool(vertices))
            self.close_polygon_button.setEnabled(len(vertices) >= 3 and not self._polygon_closed())
            if self._polygon_closed() and self.sample is not None:
                generated = self._make_polygon_prompt()
                self.polygon_box, self.auto_negative = generated.box, generated.negative
                self.polygon_info.setText(
                    f"已闭合 {len(vertices)} 个顶点；自动负点 {len(self.auto_negative)} 个。\n"
                    + ("空间不足或避让较大时可能少于设定数量。" if enabled else "自动负点已关闭，保留外接框及手动点。")
                    + "\n可切换正/负点补充提示；撤销可回退闭合或上一操作。")
            else:
                self.polygon_info.setText(f"已选 {len(vertices)} 个顶点；至少 3 点后点击闭合。顶点不作为 SAM 正点。")

        def _manual_prompts_changed(self):
            self._recompute_polygon()
            self._clear_result()
            self._update_prompt_view()

        def _change_language(self):
            language.set(self.language_choice.currentData())
            self.settings.setValue("language", language.code)
            self.settings.sync()
            if self.settings.status() != QSettings.NoError:
                self.statusBar().showMessage("语言已切换，但无法保存语言选择，请检查项目目录权限。")

        def _polygon_settings_changed(self, _value=None):
            if self._polygon_closed():
                self._manual_prompts_changed()
            else:
                self._recompute_polygon()

        def _close_polygon(self):
            if self.reader is not None or self.sample is None or self._polygon_closed():
                return
            try:
                self._make_polygon_prompt()
            except ValueError as exc:
                self.polygon_info.setText(str(exc))
                return
            self.prompts = [(kind, value) for kind, value in self.prompts if kind != "box"]
            self.prompts.append(("polygon_close", None))
            self._manual_prompts_changed()

        def _add_prompt(self, item):
            if self.sample is None or self.reader is not None:
                return
            kind, value = item
            if kind == "seed":
                self.plane_seed = value
                self.plane_result = None
                self.plane_run_context = None
                self.save_button.setEnabled(False)
                self.plane_info.setText(f"种子：{value}；请运行平面生长")
                self._update_prompt_view()
                self._draw_cloud(reset=False)
                return
            if self.route.currentIndex() == 2:
                self.vlm_panel.manual_prompt(kind, value)
                return
            if kind == "box":
                self.prompts = [(old_kind, old_value) for old_kind, old_value in self.prompts
                                if old_kind not in ("box", "vertex", "polygon_close")]
            if kind == "vertex" and self._polygon_closed():
                self.polygon_info.setText("多边形已闭合；请撤销至未闭合状态，或清空后重画。")
                return
            self.prompts.append((kind, value))
            self._manual_prompts_changed()

        def _undo_prompt(self):
            if self.reader is not None:
                return
            if self.prompts:
                self.prompts.pop()
                self._manual_prompts_changed()

        def _clear_prompts(self):
            if self.reader is not None:
                return
            self.prompts.clear()
            self._manual_prompts_changed()

        def _clear_result(self):
            self._clear_cad()
            self.sam_result = None
            self.sam_run_context = None
            self.save_button.setEnabled(False)
            self.candidates.blockSignals(True)
            self.candidates.clear()
            self.candidates.blockSignals(False)
            if self.sample is not None:
                self._draw_cloud(reset=False)
            self.sam_info.setText("等待模型结果")

        def _update_prompt_view(self):
            positive, negative, box = self._prompt_parts()
            if self.route.currentIndex() == 1:
                positive, negative, box = ([self.plane_seed] if self.plane_seed else []), [], None
            elif self.route.currentIndex() == 2:
                positive, negative, box = self.vlm_panel.prompt_parts()
            self.prompt_info.setText(f"正点 {len(positive)} · 负点 {len(negative)} · "
                                     f"框 {'有' if box else '无'}")
            if self.sample is not None:
                mask = self._selected_mask()
                manual = self.route.currentIndex() == 0
                polygon = self._polygon_vertices() if manual else ()
                closed = self._polygon_closed() if manual else False
                automatic = self.auto_negative if manual else ()
                target = self.vlm_panel.selected_prompt if self.route.currentIndex() == 2 else None
                if target and target["kind"] == "quad":
                    polygon, closed = target["coordinates"], True
                    automatic = self.vlm_panel.quad_hint.negative if self.vlm_panel.quad_hint else ()
                self.aligned_view.set_annotations(mask, positive, negative, box,
                    polygon=polygon, polygon_closed=closed, auto_background=automatic)

        def _selected_mask(self):
            if self.route.currentIndex() == 1:
                return self.plane_result.mask if self.plane_result is not None else None
            if self.route.currentIndex() not in (0, 2):
                return None
            index = self.candidates.currentIndex()
            return (self.sam_result.masks[index] if self.sam_result is not None
                    and 0 <= index < len(self.sam_result.masks) else None)

        def _run_sam2(self):
            if self.reader is not None:
                return
            if self.sample is None:
                self.sam_info.setText("请先选择样本")
                return
            model = self.models.currentData()
            if model is None:
                self.sam_info.setText("请先选择 SAM2 模型文件夹并扫描模型")
                return
            positive, negative, box = (self._prompt_parts() if self.route.currentIndex() == 0
                                       else self.vlm_panel.prompt_parts())
            if self.route.currentIndex() == 0 and self._polygon_vertices() and not self._polygon_closed():
                self.sam_info.setText("请先闭合多边形，或清空多边形后使用普通点/框提示")
                return
            if not positive and not negative and box is None:
                self.sam_info.setText("请先在对齐纹理上点选或画框，或解析并选择 VLM 目标框/点")
                return
            sample_id = self.sample.sample_id
            aligned_bgr = self.sample.aligned_bgr
            model_key = (str(model.checkpoint), model.config)
            route_index = self.route.currentIndex()
            run_context = {"route_index": route_index, "model_key": model_key,
                           "positive_points_uv": positive, "negative_points_uv": negative,
                           "box_xyxy": box,
                           "vlm_request": self.vlm_panel.report() if route_index == 2 else None}
            self.sam_info.setText("SAM2 推理中…")
            if route_index == 0 and self._polygon_closed():
                run_context["polygon"] = {
                    "vertices_uv": list(self._polygon_vertices()),
                    "auto_negative_enabled": self.auto_negative_enabled.isChecked(),
                    "negative_count_limit": self.negative_count.value(),
                    "margin_px": self.negative_margin.value(),
                    "generated_negative_points_uv": list(self.auto_negative),
                    "sampling": "grid65_farthest_v1"}
            self.run_button.setEnabled(False)

            def predict():
                predictor = (self.sam_predictor if self.sam_model_key == model_key
                             else create_predictor(*model_key))
                result = run_sam2(aligned_bgr, positive, negative, box, predictor=predictor)
                return sample_id, model_key, predictor, result, run_context

            self._read(predict, self._sam_ready, "SAM2")

        def _sam_ready(self, payload):
            sample_id, model_key, predictor, result, context = payload
            if self.sample is None or self.sample.sample_id != sample_id:
                return
            self.sam_predictor = predictor
            self.sam_model_key = model_key
            self.sam_result = result
            self.sam_run_context = context
            self.tabs.setCurrentWidget(self.aligned_view)
            self.save_button.setEnabled(True)
            self.candidates.blockSignals(True)
            self.candidates.clear()
            for index, score in enumerate(result.scores):
                self.candidates.addItem(f"候选 {index + 1} · SAM 评分 {score:.3f}")
            best = int(result.scores.argmax())
            self.candidates.setCurrentIndex(best)
            self.candidates.blockSignals(False)
            self._candidate_changed(best)

        def _candidate_changed(self, _index):
            self._clear_cad()
            mask = self._selected_mask()
            self._update_prompt_view()
            if mask is None or self.sample is None:
                return
            if not self.sample.has_depth:
                self.sam_info.setText(f"mask 像素：{int(mask.sum()):,}\n纯 2D 图像，无深度或三维点")
                return
            self.cad_button.setEnabled(True)
            _, ids = masked_aligned_points(self.sample, mask)
            pixels = int(mask.sum())
            coverage = len(ids) / pixels if pixels else 0.0
            self.sam_info.setText(f"mask 像素：{pixels:,}\n有效 3D 点：{len(ids):,}\n"
                                  f"有效深度覆盖率：{coverage:.1%}")
            self._draw_cloud(reset=False)

        def _save_current_result(self):
            mask = self._selected_mask()
            if self.sample is None or mask is None:
                return
            route_index = self.route.currentIndex()
            model = self.models.currentData() if route_index in (0, 2) else None
            if route_index == 0:
                route = "manual_sam2"
                context = self.sam_run_context or {}
                model_key = context.get("model_key", ("", ""))
                model = None
                positive = context.get("positive_points_uv", [])
                negative = context.get("negative_points_uv", [])
                box = context.get("box_xyxy")
                candidate = self.candidates.currentIndex()
                params = {"positive_points_uv": positive, "negative_points_uv": negative,
                          "box_xyxy": box, "candidate_index": candidate,
                          "sam_score": float(self.sam_result.scores[candidate])}
                prompt = {"type": "manual_points_and_box"}
                if "polygon" in context:
                    params["polygon"] = context["polygon"]
                    prompt = {"type": "manual_polygon_box_and_points"}
            elif route_index == 1:
                route = "plane_regiongrow"
                params = dict(self.plane_run_context or {})
                prompt = None
            else:
                route = "vlm_sam2"
                context = self.sam_run_context or {}
                model_key = context.get("model_key", ("", ""))
                model = None
                candidate = self.candidates.currentIndex()
                params = {"box_xyxy": context.get("box_xyxy"),
                          "positive_points_uv": context.get("positive_points_uv", []),
                          "negative_points_uv": context.get("negative_points_uv", []), "candidate_index": candidate,
                          "sam_score": float(self.sam_result.scores[candidate])}
                prompt = context.get("vlm_request")
            models = {}
            if route_index in (0, 2) and model_key[0]:
                models["sam2"] = {"checkpoint": model_key[0], "config": model_key[1]}
            if route_index == 2:
                request = (context.get("vlm_request") or {}).get("request") or {}
                models["vlm"] = {key: request.get(key, "") for key in ("endpoint", "model")}
            metrics = {}
            if route_index == 1:
                metrics = {"plane_rms_mm": float(self.plane_result.rms_mm),
                           "valid_point_fraction": float(self.plane_result.valid_fraction),
                           "plane_normal": self.plane_result.normal.tolist(),
                           "plane_center_mm": self.plane_result.center_mm.tolist()}
            try:
                folder = save_result(args.results, self.sample, route, mask,
                                     parameters=params, prompt=prompt, models=models,
                                     metrics=metrics, aligned_bgr=self.sample.aligned_bgr)
            except Exception as exc:
                QMessageBox.critical(self, "保存结果失败", str(exc))
                return
            QMessageBox.information(self, "结果已保存", str(folder))
            self.statusBar().showMessage(f"结果已保存：{folder}")

        def _draw_cloud(self, reset):
            if self.cloud_points is None:
                return
            previous_camera = None if reset else self.cloud_view.camera_position
            rgb = self.cloud_rgb
            if self.cloud_color.currentIndex() == 1:
                rgb = self.cloud_jet_rgb
            mask = self._selected_mask()
            if mask is not None:
                rgb = masked_cloud_colors(rgb, self.cloud_ids, mask)
            if self.cad_panel.isVisible() and self.cad_panel.cloud_rgb is not None:
                rgb = self.cad_panel.cloud_rgb
            self.cloud_view.clear()
            if len(self.cloud_ids):
                self.cloud_view.add_points(self.cloud_points, scalars=rgb, rgb=True,
                                           point_size=2, render_points_as_spheres=False)
                if self.cad_panel.isVisible():
                    for (path,_,_),color in zip(self.cad_panel.paths, ("skyblue","orange","hotpink","silver")):
                        self.cloud_view.add_lines(path, color=color, width=2, connected=True)
                if previous_camera is None:
                    self.cloud_view.reset_camera()
                else:
                    self.cloud_view.camera_position = previous_camera

        def _clear_cad(self):
            self.cad_button.setEnabled(False)
            self.cad_panel.hide()
            self.tabs.setTabVisible(self.tabs.indexOf(self.cad_image), False)
            self.cad_panel.clear()

        def _open_cad(self):
            if self._selected_mask() is None or not self.sample.has_depth:
                return
            self.tabs.setTabVisible(self.tabs.indexOf(self.cad_image), True)
            self.tabs.setCurrentWidget(self.cad_image)
            if self.cad_panel.trace is None:
                self.cad_panel.start()

        def _cad_tab_changed(self, _index):
            visible = self.tabs.isTabVisible(self.tabs.indexOf(self.cad_image)) and (
                self.tabs.currentWidget() in (self.cad_image, self.cloud_view.interactor))
            self.cad_panel.setVisible(visible)
            if hasattr(self, "save_button"):
                self.route_state.setVisible(not visible)
                self.reset_parameters.setVisible(not visible)
                sam = self.route.currentIndex() in (0,2)
                self.model_panel.setVisible(sam and not visible)
                self.sam_output_panel.setVisible(sam and not visible)
                self.sam_panel.setVisible(self.route.currentIndex()==0 and not visible)
                self.save_button.setVisible(not visible)
                self._draw_cloud(False)

        def _read(self, operation, on_done, operation_name="读取"):
            if self.reader is not None:
                return
            self.samples.setEnabled(False)
            for control in (self.source_kind, self.import_button, self.import_folder_button, self.refresh_button, self.capture_folder_button):
                control.setEnabled(False)
            self.route.setEnabled(False)
            self.reset_parameters.setEnabled(False)
            self.vlm_panel.setEnabled(False)
            self.sam_panel.setEnabled(False)
            self.candidates.setEnabled(False)
            self.cad_panel.setEnabled(False)
            self.vlm_panel.response_view.setEnabled(False)
            self.active_operation = operation_name
            self.statusBar().showMessage(f"{operation_name}中…")
            worker = ReadWorker(operation)
            self.reader = worker
            worker.done.connect(on_done)
            worker.failed.connect(self._read_failed)
            worker.finished.connect(self._read_finished)
            worker.start()

        def _read_failed(self, message):
            if self.active_operation == "CAD":
                self.cad_panel.clear()
                self.cad_panel.status.setText(message)
            self.statusBar().showMessage(f"{self.active_operation}失败：{message}")
            if self.active_operation == "VLM":
                self.vlm_panel.info.setText(f"VLM 失败：{message}")
            if self.active_operation == "SAM2":
                self.sam_info.setText(f"SAM2 失败：{message}")
            if self.active_operation == "平面生长":
                self.plane_info.setText(f"平面生长失败：{message}")

        def _read_finished(self):
            self.samples.setEnabled(True)
            for control in (self.source_kind, self.import_button, self.import_folder_button, self.refresh_button, self.capture_folder_button):
                control.setEnabled(True)
            self.route.setEnabled(True)
            self.reset_parameters.setEnabled(True)
            self.run_button.setEnabled(True)
            self.plane_button.setEnabled(bool(self.sample and self.sample.has_depth))
            self.vlm_panel.setEnabled(True)
            self.sam_panel.setEnabled(True)
            self.candidates.setEnabled(True)
            self.cad_panel.setEnabled(True)
            self.vlm_panel.response_view.setEnabled(True)
            self.vlm_panel.request_button.setEnabled(True)
            self.reader.deleteLater()
            self.reader = None
            if self.closing:
                self.close()
                return
            if self.select_first_after_read:
                self.select_first_after_read = False
                self.samples.setCurrentRow(0)

        def _import_files(self):
            if self.reader is not None:
                return
            paths, _ = QFileDialog.getOpenFileNames(self, "导入 2D 图片（可多选）", "", IMAGE_FILTER)
            if paths:
                self._import_paths(paths)

        def _import_folder(self):
            if self.reader is not None:
                return
            folder = QFileDialog.getExistingDirectory(self, "导入图片文件夹（仅当前层，不含子文件夹）")
            if folder:
                self._import_paths(list_images(folder))

        def _import_paths(self, paths):
            if self.reader is not None:
                return
            if not paths:
                QMessageBox.information(self, "未找到图片", "支持 JPG、PNG、BMP、TIFF、WebP；HEIC/HEIF 请先转换。")
                return
            self._read(lambda: (import_images(paths, args.images_2d), list_images(args.images_2d)),
                       self._import_ready, "导入图片")

        def _import_ready(self, payload):
            (imported, errors), paths = payload
            self.source_kind.blockSignals(True)
            self.source_kind.setCurrentIndex(1)
            self.source_kind.blockSignals(False)
            self._clear_sample()
            self._samples_ready(paths)
            self.statusBar().showMessage(f"已导入 {len(imported)} 张图片：{args.images_2d}")
            if errors:
                QMessageBox.warning(self, "部分图片导入失败", "\n".join(errors))

        def _set_depth_available(self, available):
            self.cloud_color.setEnabled(available)
            for widget in (self.depth_view, self.cloud_view.interactor, self.normal_view):
                self.tabs.setTabVisible(self.tabs.indexOf(widget), available)
            self.route.model().item(1).setEnabled(available)
            self.plane_button.setEnabled(available and self.reader is None)
            if not available and self.route.currentIndex() == 1:
                self.route.setCurrentIndex(0)

        def _clear_sample(self):
            self.sample = None
            self.prompts.clear()
            self._recompute_polygon()
            self.plane_seed = self.plane_result = self.plane_run_context = None
            self.cloud_points = self.cloud_rgb = self.cloud_ids = None
            self.cloud_view.clear()
            self._clear_result()
            self.vlm_panel.image_size = None
            self.vlm_panel.clear_reply()
            self.aligned_view.clear_image()
            self.depth_view.clear_image()
            self.normal_view.clear_image()
            self._set_depth_available(False)
            self.tabs.setCurrentWidget(self.aligned_view)
            self.info.setText("未选择样本")
            self.plane_info.setText("尚未选择种子")

        def _open_capture_folder(self):
            folder = QFileDialog.getExistingDirectory(self, "打开采集目录或单帧样本", str(self.capture_root))
            if folder:
                self.capture_root = Path(folder)
                if self.source_kind.currentIndex() == 0:
                    self.refresh_samples()
                else:
                    self.source_kind.setCurrentIndex(0)

        def refresh_samples(self, _index=None):
            if self.reader is not None:
                return
            self._clear_sample()
            self.samples.clear()
            image_only = self.source_kind.currentIndex() == 1
            root = args.images_2d if image_only else self.capture_root
            self._read(lambda: list_images(root) if image_only else list_samples(root)[::-1],
                       self._samples_ready)

        def _samples_ready(self, paths):
            self.samples.blockSignals(True)
            self.samples.clear()
            for path in paths:
                self.samples.addItem(path.name)
                self.samples.item(self.samples.count() - 1).setData(Qt.UserRole, path)
            self.samples.blockSignals(False)
            message = (f"找到 {len(paths)} 张图片" if self.source_kind.currentIndex() == 1 else
                       f"找到 {len(paths)} 组有效样本")
            self.info.setText(message)
            self.statusBar().showMessage(message)
            self.select_first_after_read = bool(paths)

        def choose_sample(self, row):
            if self.reader is not None:
                return
            item = self.samples.item(row)
            if item is not None:
                path = item.data(Qt.UserRole)
                loader = load_image if self.source_kind.currentIndex() == 1 else load_sample
                self._clear_sample()
                self._read(lambda: loader(path), self._sample_ready)

        def _sample_ready(self, sample):
            self.sample = sample
            self.prompts.clear()
            self._recompute_polygon()
            self.sam_result = None
            self.plane_result = None
            self.sam_run_context = None
            self.plane_run_context = None
            self.save_button.setEnabled(False)
            self.plane_seed = None
            self.vlm_panel.set_sample(sample.aligned_bgr.shape[1], sample.aligned_bgr.shape[0])
            self.plane_info.setText("尚未选择种子")
            self.candidates.clear()
            self.aligned_view.set_rgb(display_rgb(sample.aligned_bgr))
            self._set_depth_available(sample.has_depth)
            self.tabs.setCurrentWidget(self.aligned_view)
            if not sample.has_depth:
                self._update_prompt_view()
                self.sam_info.setText("等待模型结果")
                self.info.setText(f"图片：{sample.path.name}\n"
                                  f"尺寸：{sample.aligned_bgr.shape[1]} × {sample.aligned_bgr.shape[0]}\n"
                                  "纯 2D 图像（已处理 EXIF 方向）\n无深度、点云；不支持平面生长")
                self.statusBar().showMessage(f"已加载 {sample.path.name}")
                return
            self.depth_view.set_rgb(depth_jet_rgb(sample.depth_mm, sample.valid_depth))
            self.normal_view.clear_image()
            if getattr(sample, "normals_aligned", None) is not None:
                self.normal_view.set_rgb(normals_rgb(sample.normals_aligned, sample.valid_normals_aligned))
            else:
                self.normal_view.setText("此样本未保存法线，请使用新版拍摄程序采集。")
            self.cloud_points, self.cloud_rgb, self.cloud_ids = display_cloud(sample, args.max_points)
            self.cloud_jet_rgb = depth_jet_rgb(sample.xyz_aligned_mm[..., 2],
                                               sample.valid_aligned).reshape(-1, 3)[self.cloud_ids]
            self._draw_cloud(reset=True)
            self._update_prompt_view()
            self.sam_info.setText("等待模型结果")
            meta = sample.metadata
            self.info.setText(
                f"编号：{sample.sample_id}\n"
                f"采集：{meta.get('captured_at', '未知')}\n"
                f"相机：{meta.get('camera', {}).get('model', '未知')}\n"
                f"参数组：{sample.parameters.get('user_set', '未知')}\n"
                f"采集时平滑：{sample.parameters.get('values', {}).get('PointCloudSurfaceSmoothing', {}).get('label', '未记录')}\n"
                f"对齐图：{sample.aligned_bgr.shape[1]} × {sample.aligned_bgr.shape[0]}\n"
                f"有效三维点：{int(sample.valid_aligned.sum()):,}\n"
                f"3D 显示点：{len(self.cloud_ids):,}（原始索引保留）")
            self.statusBar().showMessage(f"已加载 {sample.sample_id}")

        def closeEvent(self, event):
            if self.reader is not None:
                self.closing = True
                self.statusBar().showMessage("等待当前请求/计算结束后退出…")
                event.ignore()
                return
            self.cloud_view.close()
            super().closeEvent(event)

    app = QApplication(sys.argv)
    window = LabWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
