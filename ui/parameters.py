"""Run: python parameter_app.py — standalone camera parameter editor."""
import json
import sys

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QHBoxLayout, QHeaderView,
    QInputDialog, QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit,
    QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from camera.capture import check
from camera.parameters import ParameterSession, protected_group
from ui.parameter_labels import parameter_label


class Worker(QThread):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, operation):
        super().__init__()
        self.operation = operation

    def run(self):
        try:
            self.done.emit(self.operation())
        except Exception as exc:
            self.failed.emit(str(exc))


def value_text(spec):
    if spec["error"]:
        return "读取不可用"
    if spec["kind"] == "enum":
        label = next((k for k, v in spec["options"].items() if v == spec["value"]), "")
        return f"{label} ({spec['value']})"
    return json.dumps(spec["value"], ensure_ascii=False)


class ParameterWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setFont(QFont("Microsoft YaHei UI", 10))
        self.setWindowTitle("Mech-Eye 参数组与参数管理")
        self.resize(1350, 820)
        self.session = None
        self.worker = None
        self.current_group = ""
        self.specs = []
        self.closing = False
        root = QWidget()
        layout = QVBoxLayout(root)
        self.setCentralWidget(root)

        connection = QHBoxLayout()
        self.cameras = QComboBox()
        self.cameras.setMinimumWidth(280)
        self.discover_button = QPushButton("搜索相机")
        self.discover_button.clicked.connect(self.discover)
        self.ip = QLineEdit()
        self.ip.setPlaceholderText("可选：直接输入相机 IP")
        self.connect_button = QPushButton("连接")
        self.connect_button.clicked.connect(self.connect_camera)
        self.disconnect_button = QPushButton("断开")
        self.disconnect_button.clicked.connect(self.disconnect_camera)
        for widget in (self.discover_button, self.cameras, self.ip, self.connect_button, self.disconnect_button):
            connection.addWidget(widget)
        layout.addLayout(connection)

        groups = QHBoxLayout()
        self.groups = QComboBox()
        self.groups.currentIndexChanged.connect(self.update_controls)
        self.load_button = QPushButton("装载所选组")
        self.load_button.clicked.connect(self.load_group)
        self.add_button = QPushButton("新建参数组")
        self.add_button.clicked.connect(self.add_group)
        self.delete_button = QPushButton("删除所选组")
        self.delete_button.clicked.connect(self.delete_group)
        self.refresh_button = QPushButton("刷新实时参数")
        self.refresh_button.clicked.connect(self.refresh)
        for widget in (QLabel("参数组"), self.groups, self.load_button, self.add_button,
                       self.delete_button, self.refresh_button):
            groups.addWidget(widget)
        layout.addLayout(groups)
        self.group_info = QLabel("尚未连接。default / calib 组受保护；调参前可从当前设置新建组。")
        self.group_info.setWordWrap(True)
        layout.addWidget(self.group_info)

        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索参数名、说明、类型或当前值")
        self.search.textChanged.connect(self.filter_rows)
        search_row = QHBoxLayout()
        search_row.addWidget(self.search)
        self.chinese = QCheckBox("中文显示")
        self.chinese.setToolTip("切换参数名和说明；SDK 参数标识及英文选项保持不变")
        self.chinese.toggled.connect(self.change_language)
        search_row.addWidget(self.chinese)
        layout.addLayout(search_row)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(("API 参数名", "类型", "当前实时值", "范围 / 单位", "状态"))
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setColumnWidth(0, 280)
        self.table.setColumnWidth(1, 90)
        self.table.setColumnWidth(2, 220)
        self.table.setColumnWidth(3, 170)
        self.table.itemSelectionChanged.connect(self.show_parameter)

        editor = QWidget()
        editor_layout = QVBoxLayout(editor)
        self.parameter_name = QLabel("选择左侧参数")
        self.parameter_name.setWordWrap(True)
        editor_layout.addWidget(self.parameter_name)
        self.description = QPlainTextEdit()
        self.description.setReadOnly(True)
        editor_layout.addWidget(self.description, 1)
        self.choice = QComboBox()
        editor_layout.addWidget(self.choice)
        self.value = QPlainTextEdit()
        self.value.setMaximumHeight(180)
        editor_layout.addWidget(self.value)
        self.editor_hint = QLabel("数值直接填写；数组与 ROI 使用 JSON，保留现有字段名。")
        self.editor_hint.setWordWrap(True)
        editor_layout.addWidget(self.editor_hint)
        self.apply_button = QPushButton("写入并保存至当前组")
        self.apply_button.clicked.connect(self.apply_parameter)
        editor_layout.addWidget(self.apply_button)
        splitter = QSplitter()
        splitter.addWidget(self.table)
        splitter.addWidget(editor)
        splitter.setSizes((960, 380))
        layout.addWidget(splitter, 1)
        self.statusBar().showMessage("点击搜索相机，或输入 IP 后连接")
        self.update_controls()

    def run_operation(self, operation, callback, message):
        if self.worker:
            return
        self.statusBar().showMessage(message)
        self.worker = Worker(operation)
        self.worker.done.connect(callback)
        self.worker.failed.connect(self.operation_failed)
        self.worker.finished.connect(self.operation_finished)
        self.update_controls()
        self.worker.start()

    def operation_failed(self, message):
        self.statusBar().showMessage(message)
        QMessageBox.warning(self, "操作未完成", message)

    def operation_finished(self):
        self.worker.deleteLater()
        self.worker = None
        self.update_controls()
        if self.closing:
            self.close()

    def selected_spec(self):
        row = self.table.currentRow()
        return self.specs[row] if 0 <= row < len(self.specs) else None

    def update_controls(self, *_):
        busy = self.worker is not None
        connected = self.session is not None
        self.discover_button.setEnabled(not busy and not connected)
        self.connect_button.setEnabled(not busy and not connected)
        self.cameras.setEnabled(not busy and not connected)
        self.ip.setEnabled(not busy and not connected)
        self.disconnect_button.setEnabled(not busy and connected)
        for widget in (self.groups, self.load_button, self.add_button, self.refresh_button):
            widget.setEnabled(not busy and connected)
        self.delete_button.setEnabled(not busy and connected and bool(self.groups.currentText())
                                      and not protected_group(self.groups.currentText()))
        spec = self.selected_spec()
        editable = bool(not busy and connected and spec and spec["writable"]
                        and not protected_group(self.current_group))
        self.apply_button.setEnabled(editable)
        self.choice.setEnabled(editable)
        self.value.setReadOnly(not editable)

    def discover(self):
        from mecheye.area_scan_3d_camera import Camera
        def ready(infos):
            self.cameras.clear()
            for i, info in enumerate(infos):
                # SDK CameraInfo properties differ across releases.
                label = " · ".join(str(getattr(info, k, "")) for k in ("model", "serial_number", "ip_address"))
                self.cameras.addItem(f"[{i}] {label}", info)
            self.statusBar().showMessage(f"发现 {len(infos)} 台相机")
        self.run_operation(Camera.discover_cameras, ready, "正在搜索相机…")

    def connect_camera(self):
        from mecheye.area_scan_3d_camera import Camera
        target = self.ip.text().strip() or self.cameras.currentData()
        if target is None:
            self.operation_failed("请先搜索并选择相机，或填写 IP")
            return
        def connect():
            camera = Camera()
            try:
                check(camera.connect(target), "连接失败（请检查相机是否被其他程序占用及网段）")
                session = ParameterSession(camera)
                return session, session.snapshot()
            except Exception:
                camera.disconnect()
                raise
        def ready(payload):
            self.session, snapshot = payload
            self.apply_snapshot(snapshot)
        self.run_operation(connect, ready, "连接并读取参数…")

    def disconnect_camera(self):
        if self.session is None:
            return
        session = self.session
        def ready(_):
            self.session = None
            self.current_group = ""
            self.groups.clear()
            self.specs = []
            self.table.setRowCount(0)
            self.group_info.setText("已断开相机")
            self.statusBar().showMessage("已断开")
        self.run_operation(session.camera.disconnect, ready, "正在断开…")

    def apply_snapshot(self, snapshot):
        selected_name = self.selected_spec()["name"] if self.selected_spec() else None
        self.current_group = snapshot["current"]
        self.groups.clear()
        self.groups.addItems(snapshot["groups"])
        self.groups.setCurrentText(self.current_group)
        self.specs = snapshot["specs"]
        self.table.setRowCount(len(self.specs))
        selected_row = 0
        for row, spec in enumerate(self.specs):
            if spec["name"] == selected_name:
                selected_row = row
            limits = spec["limits"]
            constraint = (f"{limits.get('min', '?')} ~ {limits.get('max', '?')} "
                          if "min" in limits or "max" in limits else "") + str(limits.get("unit", ""))
            state = "不可读" if spec["error"] else "可写" if spec["writable"] else "只读"
            if protected_group(self.current_group):
                state += " / 内置组保护"
            label, description = parameter_label(spec, self.chinese.isChecked())
            for column, text in enumerate((label, spec["kind"], value_text(spec), constraint, state)):
                item = QTableWidgetItem(text)
                item.setToolTip(spec["name"] + "\n" + description + "\n" + spec["error"])
                self.table.setItem(row, column, item)
        self.group_info.setText(f"当前已装载：{self.current_group} · {len(self.specs)} 个参数。"
                               " 写入按钮会回读并持久保存至当前组。default / calib 只读且不可删除。")
        self.filter_rows()
        if self.specs:
            self.table.selectRow(selected_row)
            self.show_parameter()
        self.statusBar().showMessage(f"已读取 {self.current_group} 的实时参数")

    def filter_rows(self):
        query = self.search.text().strip().casefold()
        for row, spec in enumerate(self.specs):
            name_zh, description_zh = parameter_label(spec, True)
            text = f"{spec['name']} {spec['kind']} {spec['description']} {name_zh} {description_zh} {value_text(spec)}".casefold()
            self.table.setRowHidden(row, query not in text)

    def change_language(self):
        # Do not rebuild the editor: that would discard unsubmitted values.
        self.table.horizontalHeaderItem(0).setText("参数名（中文）" if self.chinese.isChecked() else "API 参数名")
        for row, spec in enumerate(self.specs):
            name, description = parameter_label(spec, self.chinese.isChecked())
            self.table.item(row, 0).setText(name)
            for column in range(self.table.columnCount()):
                self.table.item(row, column).setToolTip(spec["name"] + "\n" + description + "\n" + spec["error"])
        self.show_description()
        self.filter_rows()

    def show_description(self):
        spec = self.selected_spec()
        if spec is None:
            return
        name, description = parameter_label(spec, self.chinese.isChecked())
        self.parameter_name.setText(f"{name}\nAPI: {spec['name']}" if self.chinese.isChecked() else name)
        limits = spec["limits"]
        if self.chinese.isChecked():
            labels = {"min": "最小值", "max": "最大值", "step": "步长", "unit": "单位"}
            limits = {labels.get(k, k): v for k, v in limits.items()}
        self.description.setPlainText(description + "\n\n" +
            json.dumps(limits, ensure_ascii=False, indent=2) +
            ("\n\n" + spec["error"] if spec["error"] else ""))

    def show_parameter(self):
        spec = self.selected_spec()
        if spec is None:
            self.update_controls()
            return
        self.show_description()
        self.choice.clear()
        if spec["kind"] == "enum":
            for label, value in spec["options"].items():
                self.choice.addItem(f"{label} ({value})", value)
        elif spec["kind"] == "bool":
            self.choice.addItem("关闭 / false", False)
            self.choice.addItem("开启 / true", True)
        use_choice = spec["kind"] in ("enum", "bool")
        self.choice.setVisible(use_choice)
        self.value.setVisible(not use_choice)
        self.choice.setCurrentIndex(self.choice.findData(spec["value"]))
        self.value.setPlainText(json.dumps(spec["value"], ensure_ascii=False, indent=2))
        self.update_controls()

    def refresh(self):
        self.run_operation(self.session.snapshot, self.apply_snapshot, "刷新全部参数和可写状态…")

    def mutate(self, operation, message):
        def execute():
            operation()
            return self.session.snapshot()
        self.run_operation(execute, self.apply_snapshot, message)

    def load_group(self):
        name = self.groups.currentText()
        self.mutate(lambda: self.session.select(name), "装载参数组并读取参数…")

    def add_group(self):
        name, ok = QInputDialog.getText(self, "新建参数组", "新参数组名称（创建后会装载并读取实际值）：")
        if ok:
            self.mutate(lambda: self.session.add(name), "创建参数组…")

    def delete_group(self):
        name = self.groups.currentText()
        if protected_group(name):
            return
        if QMessageBox.question(self, "删除参数组", f"删除相机中的参数组“{name}”？") == QMessageBox.Yes:
            self.mutate(lambda: self.session.delete(name), "删除参数组…")

    def apply_parameter(self):
        spec = self.selected_spec()
        text = (json.dumps(self.choice.currentData()) if spec["kind"] in ("enum", "bool")
                else self.value.toPlainText())
        name = self.current_group
        self.mutate(lambda: self.session.write(name, spec, text), "写入、回读并保存参数…")

    def closeEvent(self, event):
        if self.worker:
            self.closing = True
            self.statusBar().showMessage("等待当前操作结束后断开相机并退出…")
            event.ignore()
            return
        if self.session:
            self.session.camera.disconnect()
            self.session = None
        event.accept()


def main():
    app = QApplication(sys.argv)
    window = ParameterWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
