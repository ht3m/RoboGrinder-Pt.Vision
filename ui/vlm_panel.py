"""VLM experiment controls; no network, SAM model, or camera access here."""

from copy import deepcopy
from urllib.parse import urlsplit

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout,
    QLabel, QLineEdit, QPlainTextEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget)

from pipelines.vlm import (PROMPT_TEMPLATES, build_prompt, chat_completions_url,
                          load_vlm_settings, parse_targets)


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
        settings = load_vlm_settings()
        layout = QVBoxLayout(self)
        self.mode = QComboBox()
        for label, value in (("自由问答 / 场景理解", "text"), ("目标识别 + 框", "box"),
                             ("目标识别 + 点", "point")):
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
        self.templates = dict(PROMPT_TEMPLATES)
        self.last_mode = "text"
        self.template.setPlainText(self.templates["text"])
        reset = QPushButton("恢复当前模式默认模板")
        reset.clicked.connect(lambda: self.template.setPlainText(PROMPT_TEMPLATES[self.mode.currentData()]))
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
        coords_row = QHBoxLayout()
        self.coords = []
        for _ in range(4):
            control = QSpinBox()
            control.setRange(0, 99999)
            control.valueChanged.connect(self._edit_coordinates)
            coords_row.addWidget(control)
            self.coords.append(control)
        layout.addLayout(coords_row)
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
        response_layout.addWidget(QLabel("结构化解析区（框/点模式自动填入；可修正 JSON 后重新解析）"))
        self.parse_editor = QPlainTextEdit()
        response_layout.addWidget(self.parse_editor, 1)
        parse_row = QHBoxLayout()
        parse_row.addWidget(QLabel("未声明坐标系时使用："))
        self.coordinate_system = QComboBox()
        self.coordinate_system.addItems(("normalized_1000", "pixel", "normalized"))
        parse_row.addWidget(self.coordinate_system)
        self.parse_button = QPushButton("重新解析框 / 点")
        self.parse_button.clicked.connect(self.parse_reply)
        parse_row.addWidget(self.parse_button)
        response_layout.addLayout(parse_row)
        self.parse_editor.textChanged.connect(self._invalidate_targets)
        self.coordinate_system.currentIndexChanged.connect(self._invalidate_targets)
        self._invalidate_targets()

    def reset_parameters(self):
        self.temperature.setValue(0.1)
        self.max_tokens.setValue(4096)
        self.timeout.setValue(120)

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
        self.info.setText("尚未请求 VLM；自由问答可直接查看文本，框/点可继续运行 SAM2。")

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
            self.info.setText(self.info.text() + "\n回复因 token 上限截断；可增加最大输出 tokens 后重试。")

    def _invalidate_targets(self):
        self.targets = []
        self.selected_prompt = None
        self.target_list.blockSignals(True)
        self.target_list.clear()
        self.target_list.blockSignals(False)
        for control in self.coords:
            control.setEnabled(False)
        self.prompt_changed.emit()

    def parse_reply(self):
        self._invalidate_targets()
        if self.image_size is None:
            return
        try:
            targets = parse_targets(self.parse_editor.toPlainText(), *self.image_size,
                                    default_coordinates=self.coordinate_system.currentText())
        except ValueError as exc:
            self.info.setText(f"解析失败：{exc}；原始回复已保留。")
            return
        self.targets = targets
        self.target_list.blockSignals(True)
        for target in targets:
            self.target_list.addItem(f"{target['label']} · {'框' if target['kind'] == 'box' else '点'}")
        self.target_list.blockSignals(False)
        self._select_target()
        if not targets:
            self.info.setText("回复中没有目标（objects 为空），可修改描述后重试。")

    def _select_target(self):
        index = self.target_list.currentIndex()
        self.selected_prompt = None
        if 0 <= index < len(self.targets):
            target = self.targets[index]
            self.coord_label.setText("像素框 (x0, y0, x1, y1)，可改坐标或在图上重画" if target["kind"] == "box"
                                     else "像素点 (x, y)，可改坐标或在图上重新点选")
            for j, control in enumerate(self.coords):
                control.blockSignals(True)
                control.setValue(target["coordinates"][j] if j < len(target["coordinates"]) else 0)
                control.setEnabled(j < len(target["coordinates"]))
                control.setVisible(j < len(target["coordinates"]))
                control.blockSignals(False)
            self.selected_prompt = deepcopy(target)
            self.info.setText(f"已选：{target['label']}，共 {len(self.targets)} 个目标；检查提示后运行 SAM2。")
        self.prompt_changed.emit()

    def _edit_coordinates(self):
        index = self.target_list.currentIndex()
        if not 0 <= index < len(self.targets) or self.image_size is None:
            return
        target = self.targets[index]
        count = 4 if target["kind"] == "box" else 2
        values = tuple(control.value() for control in self.coords[:count])
        width, height = self.image_size
        valid = all(0 <= v < (width if j % 2 == 0 else height) for j, v in enumerate(values))
        if count == 4:
            valid = valid and values[0] < values[2] and values[1] < values[3]
        self.selected_prompt = None
        if valid:
            target["coordinates"] = values
            self.selected_prompt = deepcopy(target)
            self.info.setText("已修改像素提示；可继续运行 SAM2。")
        else:
            self.info.setText("提示坐标无效：须位于图内，框须满足 x0 < x1、y0 < y1。")
        self.prompt_changed.emit()

    def manual_prompt(self, kind, values):
        if self.selected_prompt is None:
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
        return ([], [], target["coordinates"]) if target["kind"] == "box" else ([target["coordinates"]], [], None)

    def report(self):
        return deepcopy({"request": self.request_context, "response": self.reply,
                         "edited_response": self.parse_editor.toPlainText(),
                         "default_coordinates": self.coordinate_system.currentText(),
                         "targets_pixel": self.targets, "selected_target": self.selected_prompt})
