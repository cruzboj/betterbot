"""Runs a slow call outside the window's thread, so the window never freezes."""
from PySide6.QtCore import QThread, Signal


class BackgroundCall(QThread):
    succeeded = Signal(object)
    failed = Signal(object)             # the exception

    def __init__(self, function, *arguments, parent=None):
        super().__init__(parent)
        self._function, self._arguments = function, arguments

    def run(self):
        try:
            result = self._function(*self._arguments)
        except Exception as error:                      # the window decides what to show
            self.failed.emit(error)
        else:
            self.succeeded.emit(result)
