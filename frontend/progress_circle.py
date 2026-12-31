"""A circle that fills up as a download advances, with the percentage inside."""
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QPainter, QPalette, QPen
from PySide6.QtWidgets import QWidget

SIZE, LINE = 44, 4


class ProgressCircle(QWidget):
    def __init__(self):
        super().__init__()
        self.percent = 0
        self.setFixedSize(SIZE, SIZE)
        font = self.font()
        font.setPixelSize(12)
        self.setFont(font)

    def set_percent(self, percent):
        if percent != self.percent:
            self.percent = percent
            self.setAccessibleName(f"{percent}%")
            self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        edge = QRectF(self.rect()).adjusted(LINE, LINE, -LINE, -LINE)
        painter.setPen(QPen(self.palette().color(QPalette.ColorRole.Mid), LINE))
        painter.drawEllipse(edge)
        painter.setPen(QPen(self.palette().color(QPalette.ColorRole.Highlight), LINE, c=Qt.PenCapStyle.RoundCap))
        painter.drawArc(edge, 90 * 16, -round(self.percent * 3.6 * 16))     # clockwise from the top, in 1/16 degrees
        painter.setPen(self.palette().color(QPalette.ColorRole.WindowText))
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, f"{self.percent}%")
