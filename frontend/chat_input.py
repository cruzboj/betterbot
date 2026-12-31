"""Where the user writes a message or drops files. It only reports what happened; it does not read the files."""
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget


class ChatInput(QWidget):
    submitted = Signal(str)
    files_dropped = Signal(list)        # the paths

    def __init__(self):
        super().__init__()
        self._busy = False
        self.box = _MessageBox()
        self.box.setPlaceholderText("Write a message, or drop .txt files here. Enter sends, Shift+Enter adds a line.")
        self.box.enter_pressed.connect(self._submit)
        self.box.files_dropped.connect(self.files_dropped)
        self.send_button = QPushButton("Send")
        self.send_button.clicked.connect(self._submit)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.hint.hide()

        row = QHBoxLayout()
        row.addWidget(self.box, 1)
        row.addWidget(self.send_button, 0, Qt.AlignmentFlag.AlignBottom)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(row, 1)
        layout.addWidget(self.hint)

    def text(self):
        return self.box.toPlainText()

    def add_text(self, text):
        """Adds text after what is already written."""
        written = self.text()
        self.box.setPlainText(f"{written}\n\n{text}" if written.strip() else text)

    def clear(self):
        self.box.clear()
        self.show_hint("")

    def show_hint(self, text):
        self.hint.setText(text)
        self.hint.setVisible(bool(text))

    def set_busy(self, busy):
        """While busy the user can keep writing but not send."""
        self._busy = busy
        self.send_button.setEnabled(not busy)

    def _submit(self):
        if self.text().strip() and not self._busy:
            self.submitted.emit(self.text())


class _MessageBox(QPlainTextEdit):
    enter_pressed = Signal()
    files_dropped = Signal(list)

    def keyPressEvent(self, event):
        enter = event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
        if enter and not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.enter_pressed.emit()
        else:
            super().keyPressEvent(event)

    def dragEnterEvent(self, event):
        if not self._accept_files(event):
            super().dragEnterEvent(event)                   # dragged text: Qt already handles it

    def dragMoveEvent(self, event):
        if not self._accept_files(event):
            super().dragMoveEvent(event)

    def dropEvent(self, event):
        if self._accept_files(event):
            self.files_dropped.emit([url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()])
        else:
            super().dropEvent(event)

    @staticmethod
    def _accept_files(event):
        if not any(url.isLocalFile() for url in event.mimeData().urls()):
            return False
        event.setDropAction(Qt.DropAction.CopyAction)       # never "move": the user's file must stay where it is
        event.accept()
        return True
