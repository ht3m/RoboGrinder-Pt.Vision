"""Lab-only text widgets: keep source text so switching never rebuilds controls.

Editors translate placeholders only. Combo item data and user/model text are
unchanged. Add UI translations to lab_strings.py, not to pipeline functions.
"""

import re
from PySide6 import QtWidgets as W
from PySide6.QtCore import QObject, Signal, Qt, QSignalBlocker
from ui.lab_strings import EN


class Language(QObject):
    changed = Signal()
    code = "zh"

    def set(self, code):
        code = "en" if code == "en" else "zh"
        if code != self.code:
            self.code = code
            self.changed.emit()


language = Language()
_patterns = []
for source, target in sorted(EN.items(), key=lambda pair: len(re.sub(r"\{\d+\}", "", pair[0])), reverse=True):
    if re.search(r"\{\d+\}", source):
        parts = re.split(r"(\{\d+\})", source)
        pattern = "".join("(.*?)" if re.fullmatch(r"\{\d+\}", p) else re.escape(p) for p in parts)
        _patterns.append((re.compile(pattern, re.DOTALL), target))


def tr(text):
    """Translate known UI messages, preserving interpolated paths and labels."""
    if language.code == "zh" or not text:
        return text
    if text in EN:
        return EN[text]
    if "\n" in text:
        return "\n".join(tr(line) for line in text.split("\n"))
    for pattern, target in _patterns:
        match = pattern.fullmatch(text)
        if match:
            # Only nested validation errors are translated; labels/paths stay literal.
            values = match.groups()
            if "失败" in pattern.pattern or "Parsing failed" in target:
                values = tuple(tr(value) for value in values)
            return target.format(*values)
    return text  # Third-party errors / user data are not machine-translated.


class _Text:
    def __init__(self, text="", *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setText(text)
        language.changed.connect(self._retranslate)

    def setText(self, text):
        self._source_text = text
        super().setText(tr(text))

    def _retranslate(self):
        super().setText(tr(self._source_text))


class QLabel(_Text, W.QLabel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setWordWrap(True)

    def appendText(self, text):
        self.setText((self._source_text or "") + text)

    def clear(self):
        self._source_text = ""
        super().clear()

    def setPixmap(self, pixmap):
        self._source_text = None
        super().setPixmap(pixmap)

    def _retranslate(self):
        if self._source_text is not None:
            super()._retranslate()


class QPushButton(_Text, W.QPushButton):
    pass


class QCheckBox(_Text, W.QCheckBox):
    pass


class _Placeholder:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._source_placeholder = ""
        language.changed.connect(self._retranslate)

    def setPlaceholderText(self, text):
        self._source_placeholder = text
        super().setPlaceholderText(tr(text))

    def _retranslate(self):
        super().setPlaceholderText(tr(self._source_placeholder))


class QLineEdit(_Placeholder, W.QLineEdit):
    pass


class QPlainTextEdit(_Placeholder, W.QPlainTextEdit):
    pass


class QComboBox(W.QComboBox):
    _source_role = int(Qt.UserRole) + 23

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        language.changed.connect(self._retranslate)

    def addItem(self, text, userData=None):
        super().addItem(tr(text), userData)
        self.setItemData(self.count() - 1, text, self._source_role)

    def addItems(self, texts):
        for text in texts:
            self.addItem(text)

    def _retranslate(self):
        with QSignalBlocker(self):
            for i in range(self.count()):
                source = self.itemData(i, self._source_role)
                if source is not None:
                    self.setItemText(i, tr(source))


class QTabWidget(W.QTabWidget):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._source_tabs = []
        language.changed.connect(self._retranslate)

    def addTab(self, widget, text):
        self._source_tabs.append(text)
        return super().addTab(widget, tr(text))

    def _retranslate(self):
        for i, text in enumerate(self._source_tabs):
            self.setTabText(i, tr(text))


class QFormLayout(W.QFormLayout):
    def addRow(self, *args):
        if len(args) == 2 and isinstance(args[0], str):
            args = (QLabel(args[0]), args[1])
        super().addRow(*args)


class QStatusBar(W.QStatusBar):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._source_message = ""
        language.changed.connect(self._retranslate)
        self.messageChanged.connect(self._message_changed)

    def _message_changed(self, text):
        if not text:
            self._source_message = ""

    def showMessage(self, text, timeout=0):
        self._source_message = text
        super().showMessage(tr(text), timeout)

    def _retranslate(self):
        super().showMessage(tr(self._source_message))


class QMainWindow(W.QMainWindow):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._source_title = ""
        self.setStatusBar(QStatusBar(self))
        language.changed.connect(self._retranslate)

    def setWindowTitle(self, text):
        self._source_title = text
        super().setWindowTitle(tr(text))

    def _retranslate(self):
        super().setWindowTitle(tr(self._source_title))


class QMessageBox(W.QMessageBox):
    @staticmethod
    def warning(parent, title, text):
        return W.QMessageBox.warning(parent, tr(title), tr(text))

    @staticmethod
    def information(parent, title, text):
        return W.QMessageBox.information(parent, tr(title), tr(text))

    @staticmethod
    def critical(parent, title, text):
        return W.QMessageBox.critical(parent, tr(title), tr(text))


class QFileDialog(W.QFileDialog):
    @staticmethod
    def getOpenFileNames(parent, caption, directory="", filter=""):
        return W.QFileDialog.getOpenFileNames(parent, tr(caption), directory, tr(filter))

    @staticmethod
    def getExistingDirectory(parent, caption, directory=""):
        return W.QFileDialog.getExistingDirectory(parent, tr(caption), directory)
