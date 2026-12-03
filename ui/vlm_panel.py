"""VLM experiment controls; no network, SAM model, or camera access here."""

from copy import deepcopy
from urllib.parse import urlsplit

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QDoubleSpinBox, QGridLayout, QHBoxLayout,
                              QSpinBox, QVBoxLayout, QWidget)

from pipelines.vlm import (PROMPT_TEMPLATES, build_prompt, chat_completions_url,
                          load_vlm_settings, parse_targets)
from pipelines.polygon_prompt import polygon_prompt
from ui.language import (language, QCheckBox, QComboBox, QFormLayout, QLabel,
                         QLineEdit, QPlainTextEdit, QPushButton)
from ui.lab_strings import EN_PROMPT_TEMPLATES


class VlmPanel(QWidget):
    request_clicked = Signal()
    save_clicked = Signal()
    prompt_changed = Signal()

    def __init__(self):
        super().__init__()
        self.image_size = None
        self.targets = []
        self.request_context = None
        self.reply = None
        self.selected_prompt = None
        self.quad_hint = None
        settings = load_vlm_settings()
        layout = QVBoxLayout(self)
        self.mode = QComboBox()
        for label, value in (("自由问答 / 场景理解", "text"), ("目标识别 + 框", "box"),
                             ("目标识别 + 点", "point"), ("坡口识别 + 四个角点", "quad")):
            self.mode.addItem(label, value)
        layout.addWidget(self.mode)
        layout.addWidget(QLabel("问题 / 目标描述"))
        self.prompt = QPlainTextEdit()
        self.prompt.setPlaceholderText("例如：描述场景，或：左侧的纸箱")
        self.prompt.setFixedHeight(75)
        layout.addWidget(self.prompt)
        layout.addWidget(QLabel("可编辑模板（{target} 会替换为上述描述）"))
        self.template = QPlainTextEdit()
        self.template.setFixedHeight(115)
        layout.addWidget(self.template)
        self.templates = dict(self._default_templates())
        self.last_mode = "text"
        self.template.setPlainText(self.templates["text"])
        reset = QPushButton("恢复当前模式默认模板")
        reset.clicked.connect(lambda: self.template.setPlainText(self._default_templates()[self.mode.currentData()]))
        layout.addWidget(reset)
        self.mode.currentIndexChanged.connect(self._mode_changed)

        form = QFormLayout()
        self.url = QLineEdit(settings["url"])
        self.model = QLineEdit(settings["model"])
        self.key = QLineEdit(settings["api_key"])
        self.key.setEchoMode(QLineEdit.Password)
        self.key.setPlaceholderText("读取 .env: PARATERA_API_KEY；可临时覆盖")
        self.temperature = QDoubleSpinBox()
        self.temperature.setRange(0, 2)
        self.temperature.setSingleStep(0.1)
        self.temperature.setValue(0.1)
        self.max_tokens = QSpinBox()
        self.max_tokens.setRange(1, 32768)
        self.max_tokens.setValue(4096)
        self.timeout = QSpinBox()
        self.timeout.setRange(1, 600)
        self.timeout.setValue(120)
        for label, widget in (("API URL", self.url), ("模型名", self.model),
                              ("API key", self.key), ("Temperature", self.temperature),
                              ("最大输出 tokens", self.max_tokens), ("超时（秒）", self.timeout)):
            form.addRow(label, widget)
        layout.addLayout(form)
        self.request_button = QPushButton("发送图像与 Prompt（仅运行 VLM）")
        self.request_button.clicked.connect(self.request_clicked.emit)
        layout.addWidget(self.request_button)
        self.info = QLabel("选择已保存样本后可单独测试 VLM，无需加载 SAM2。")
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.target_list = QComboBox()
        self.target_list.currentIndexChanged.connect(self._select_target)
        layout.addWidget(QLabel("选择要交给 SAM2 的目标（每次一个）"))
        layout.addWidget(self.target_list)
        self.coord_label = QLabel("坐标会换算为对齐图像的像素 (u, v)")
        self.coord_label.setWordWrap(True)
        layout.addWidget(self.coord_label)
        coords_row = QGridLayout()
        self.coord_names = [QLabel(f"顶点 {i+1}") for i in range(4)]
        for i, name in enumerate(self.coord_names):
            coords_row.addWidget(name, i, 0)
        self.coords = []
        for j in range(8):
            control = QSpinBox()
            control.setRange(0, 99999)
            control.valueChanged.connect(self._edit_coordinates)
            coords_row.addWidget(control, j // 2, 1 + j % 2)
            self.coords.append(control)
        layout.addLayout(coords_row)
        self.quad_controls = QWidget()
        quad_layout = QVBoxLayout(self.quad_controls)
        self.quad_negatives = QCheckBox("四点外自动负点（橙色 ×，用于 SAM2）")
        self.quad_negatives.setChecked(True)
        quad_layout.addWidget(self.quad_negatives)
        quad_layout.addWidget(QLabel("自动负点数量上限"))
        self.quad_count = QSpinBox()
        self.quad_count.setRange(1, 128)
        self.quad_count.setValue(16)
        quad_layout.addWidget(self.quad_count)
        quad_layout.addWidget(QLabel("边界避让距离（原图像素）"))
        self.quad_margin = QDoubleSpinBox()
        self.quad_margin.setRange(0, 1000)
        self.quad_margin.setValue(5.0)
        quad_layout.addWidget(self.quad_margin)
        layout.addWidget(self.quad_controls)
        self.quad_controls.hide()
        self.quad_negatives.toggled.connect(self._quad_settings_changed)
        self.quad_count.valueChanged.connect(self._quad_settings_changed)
        self.quad_margin.valueChanged.connect(self._quad_settings_changed)
        self.restore_coordinates = QPushButton("恢复 VLM 原始坐标")
        self.restore_coordinates.setEnabled(False)
        self.restore_coordinates.clicked.connect(self._restore_coordinates)
        layout.addWidget(self.restore_coordinates)
        self.save_button = QPushButton("保存 VLM 回复与提示（无需 SAM）")
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self.save_clicked.emit)
        layout.addWidget(self.save_button)

        # Separate large tab for reading replies and correcting structured output.
        self.response_view = QWidget()
        response_layout = QVBoxLayout(self.response_view)
        response_layout.addWidget(QLabel("VLM 原始回复（只读，可复制）"))
        self.response = QPlainTextEdit()
        self.response.setReadOnly(True)
        response_layout.addWidget(self.response, 2)
        response_layout.addWidget(QLabel("结构化解析区（框/点/四点模式自动填入；可修正 JSON 后重新解析）"))
        self.parse_editor = QPlainTextEdit()
        response_layout.addWidget(self.parse_editor, 1)
        parse_row = QHBoxLayout()
        parse_row.addWidget(QLabel("未声明坐标系时使用："))
        self.coordinate_system = QComboBox()
        self.coordinate_system.addItems(("normalized_1000", "pixel", "normalized"))
        parse_row.addWidget(self.coordinate_system)
        self.parse_button = QPushButton("重新解析框 / 点 / 四点")
        self.parse_button.clicked.connect(self.parse_reply)
        parse_row.addWidget(self.parse_button)
        response_layout.addLayout(parse_row)
        self.parse_editor.textChanged.connect(self._invalidate_targets)
        self.coordinate_system.currentIndexChanged.connect(self._invalidate_targets)
        self._invalidate_targets()

        language.changed.connect(self._translate_templates)

    def _default_templates(self):
        return EN_PROMPT_TEMPLATES if language.code == "en" else PROMPT_TEMPLATES

    def _translate_templates(self):
        # Preserve custom text in every mode, including the currently open editor.
        self.templates[self.last_mode] = self.template.toPlainText()
        for mode, text in self.templates.items():
            if text in (PROMPT_TEMPLATES[mode], EN_PROMPT_TEMPLATES[mode]):
                self.templates[mode] = self._default_templates()[mode]
        if self.template.toPlainText() != self.templates[self.last_mode]:
            self.template.setPlainText(self.templates[self.last_mode])

    def reset_parameters(self):
        self.temperature.setValue(0.1)
        self.max_tokens.setValue(4096)
        self.timeout.setValue(120)
        self.quad_negatives.setChecked(True)
        self.quad_count.setValue(16)
        self.quad_margin.setValue(5.0)

    def _restore_coordinates(self):
        if self.reply is not None:
            self.coordinate_system.setCurrentText(self.request_context["default_coordinates"])
            self.parse_editor.setPlainText(self.reply["text"])
            self.parse_reply()

    def _mode_changed(self):
        self.templates[self.last_mode] = self.template.toPlainText()
        self.last_mode = self.mode.currentData()
        self.template.setPlainText(self.templates[self.last_mode])
        # The prior response remains inspectable; never silently reuse its prompt.
        self._invalidate_targets()

    def set_sample(self, width, height):
        self.image_size = (width, height)
        self.clear_reply()

    def clear_reply(self):
        self.request_context = self.reply = None
        self.response.clear()
        self.parse_editor.clear()
        self.save_button.setEnabled(False)
        self.restore_coordinates.setEnabled(False)
        self._invalidate_targets()
        self.info.setText("尚未请求 VLM；自由问答可直接查看文本，框/点/四点可继续运行 SAM2。")

    def prepare_request(self):
        if self.image_size is None:
            raise ValueError("请先选择样本")
        endpoint = chat_completions_url(self.url.text())
        key = self.key.text().strip()
        if urlsplit(endpoint).hostname == "llmapi.paratera.com" and not key:
            raise ValueError("请在项目 .env 中填写 PARATERA_API_KEY 后重启，或在 API key 框临时填写")
        if not self.model.text().strip():
            raise ValueError("请填写 VLM 模型名")
        prompt = build_prompt(self.template.toPlainText(), self.prompt.toPlainText())
        width, height = self.image_size
        return {"prompt": prompt, "target": self.prompt.toPlainText(),
                "template": self.template.toPlainText(), "mode": self.mode.currentData(),
                "endpoint": endpoint, "model": self.model.text().strip(),
                "image_size_wh": [width, height], "temperature": self.temperature.value(),
                "max_tokens": self.max_tokens.value(), "timeout": self.timeout.value(),
                "default_coordinates": self.coordinate_system.currentText()}, key

    def accept_reply(self, reply, context):
        self.request_context = context
        self.reply = reply
        self.restore_coordinates.setEnabled(context["mode"] != "text")
        self.response.setPlainText(reply["text"])
        self.save_button.setEnabled(True)
        if context["mode"] == "text":
            self.info.setText("已收到文本回复，见“VLM 回复”页。")
        else:
            self.parse_editor.setPlainText(reply["text"])
            self.parse_reply()
        if reply.get("finish_reason") == "length":
            self.info.appendText("\n回复因 token 上限截断；可增加最大输出 tokens 后重试。")

    def _invalidate_targets(self):
        self.targets = []
        self.selected_prompt = None
        self.quad_hint = None
        self.quad_controls.hide()
        self.target_list.blockSignals(True)
        self.target_list.clear()
        self.target_list.blockSignals(False)
        for control in self.coords:
            control.setEnabled(False)
            control.hide()
        for name in self.coord_names:
            name.hide()
        self.prompt_changed.emit()

    def parse_reply(self):
        self._invalidate_targets()
        if self.image_size is None:
            return
        try:
            targets = parse_targets(self.parse_editor.toPlainText(), *self.image_size,
                                    default_coordinates=self.coordinate_system.currentText())
            if self.mode.currentData() == "quad" and any(t["kind"] != "quad" for t in targets):
                raise ValueError("坡口四点模式需要 quad 字段，请按四点模板返回或修正 JSON")
        except ValueError as exc:
            self.info.setText(f"解析失败：{exc}；原始回复已保留。")
            return
        self.targets = targets
        self.target_list.blockSignals(True)
        for target in targets:
            kind_name = {"box": "框", "point": "点", "quad": "坡口四点"}[target['kind']]
            self.target_list.addItem(f"{target['label']} · {kind_name}")
        self.target_list.blockSignals(False)
        self._select_target()
        if not targets:
            self.info.setText("回复中没有目标（objects 为空），可修改描述后重试。")

    def _select_target(self):
        index = self.target_list.currentIndex()
        self.selected_prompt = None
        self.quad_hint = None
        self.quad_controls.hide()
        if 0 <= index < len(self.targets):
            target = self.targets[index]
            quad = target["kind"] == "quad"
            self.coord_label.setText("四个角点 (x,y)，按轮廓顺序；在下方编辑或修正 JSON，不作为四个 SAM 正点" if quad else
                                    "像素框 (x0, y0, x1, y1)，可改坐标或在图上重画" if target["kind"] == "box"
                                    else "像素点 (x, y)，可改坐标或在图上重新点选")
            values = [v for p in target["coordinates"] for v in p] if quad else target["coordinates"]
            self.quad_controls.setVisible(quad)
            for j, name in enumerate(self.coord_names):
                name.setVisible(j < len(values)//2)
                name.setText(f"顶点 {j+1}" if quad else ("左上", "右下")[j] if j < 2 and target["kind"] == "box" else "内部点")
            for j, control in enumerate(self.coords):
                control.blockSignals(True)
                control.setValue(values[j] if j < len(values) else 0)
                control.setEnabled(j < len(values))
                control.setVisible(j < len(values))
                control.blockSignals(False)
            self.selected_prompt = deepcopy(target)
            self.info.setText(f"已选：{target['label']}，共 {len(self.targets)} 个目标；检查提示后运行 SAM2。")
        self._refresh_quad_hint()
        self.prompt_changed.emit()

    def _edit_coordinates(self):
        index = self.target_list.currentIndex()
        if not 0 <= index < len(self.targets) or self.image_size is None:
            return
        target = self.targets[index]
        count = 8 if target["kind"] == "quad" else 4 if target["kind"] == "box" else 2
        values = tuple(control.value() for control in self.coords[:count])
        width, height = self.image_size
        valid = all(0 <= v < (width if j % 2 == 0 else height) for j, v in enumerate(values))
        if count == 4:
            valid = valid and values[0] < values[2] and values[1] < values[3]
        self.selected_prompt = None
        error = "提示坐标无效：须位于图内，框须满足 x0 < x1、y0 < y1。"
        if valid and count == 8:
            values = tuple((values[j], values[j+1]) for j in range(0, 8, 2))
            try:
                polygon_prompt(values, (height, width), negative_count=0)
            except ValueError as exc:
                valid, error = False, str(exc)
        if valid:
            target["coordinates"] = values
            self.selected_prompt = deepcopy(target)
            self.info.setText("已修改像素提示；可继续运行 SAM2。")
        else:
            self.info.setText(error)
        self._refresh_quad_hint()
        self.prompt_changed.emit()

    def manual_prompt(self, kind, values):
        if self.selected_prompt is None or self.selected_prompt["kind"] == "quad":
            return
        expected = "box" if self.selected_prompt["kind"] == "box" else "positive"
        if kind != expected:
            return
        for control, value in zip(self.coords, values):
            control.blockSignals(True)
            control.setValue(value)
            control.blockSignals(False)
        self._edit_coordinates()

    def prompt_parts(self):
        target = self.selected_prompt
        if target is None:
            return [], [], None
        if target["kind"] == "quad":
            return ([], list(self.quad_hint.negative), self.quad_hint.box) if self.quad_hint else ([], [], None)
        return ([], [], target["coordinates"]) if target["kind"] == "box" else ([target["coordinates"]], [], None)

    def _refresh_quad_hint(self):
        self.quad_hint = None
        enabled = self.quad_negatives.isChecked()
        self.quad_count.setEnabled(enabled)
        self.quad_margin.setEnabled(enabled)
        if self.selected_prompt is not None and self.selected_prompt["kind"] == "quad":
            width, height = self.image_size
            self.quad_hint = polygon_prompt(self.selected_prompt["coordinates"], (height, width),
                negative_count=self.quad_count.value() if enabled else 0, margin_px=self.quad_margin.value())

    def _quad_settings_changed(self, _value=None):
        self._refresh_quad_hint()
        if self.quad_hint:
            self.info.setText(f"四点提示已更新；实际自动负点 {len(self.quad_hint.negative)} 个，需重新运行 SAM2。")
        self.prompt_changed.emit()

    def report(self):
        report = {"request": self.request_context, "response": self.reply,
                         "edited_response": self.parse_editor.toPlainText(),
                         "default_coordinates": self.coordinate_system.currentText(),
                  "targets_pixel": self.targets, "selected_target": self.selected_prompt}
        if self.quad_hint:
            report["quad_sam_prompt"] = {"box_xyxy": self.quad_hint.box,
                "auto_negative_enabled": self.quad_negatives.isChecked(),
                "negative_count_limit": self.quad_count.value(), "margin_px": self.quad_margin.value(),
                "generated_negative_points_uv": self.quad_hint.negative, "sampling": "grid65_farthest_v1"}
        return deepcopy(report)
