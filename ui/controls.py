"""Keep wheel scrolling from changing parameters in a scrollable panel."""
from PySide6.QtCore import QEvent, QObject
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication, QAbstractSpinBox, QComboBox, QSlider, QWidget


class ParameterWheelGuard(QObject):
    def __init__(self, scroll_area):
        super().__init__(scroll_area)
        self.scroll_area = scroll_area
        for control in scroll_area.widget().findChildren(QWidget):
            if isinstance(control, (QAbstractSpinBox, QComboBox, QSlider)):
                control.installEventFilter(self)
                # Spin boxes receive events on their embedded text editor too.
                for child in control.findChildren(QWidget):
                    child.installEventFilter(self)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Wheel:
            viewport = self.scroll_area.viewport()
            forwarded = QWheelEvent(viewport.mapFromGlobal(event.globalPosition().toPoint()),
                                    event.globalPosition(), event.pixelDelta(), event.angleDelta(),
                                    event.buttons(), event.modifiers(), event.phase(), event.inverted())
            QApplication.sendEvent(viewport, forwarded)
            event.accept()
            return True
        return super().eventFilter(watched, event)
