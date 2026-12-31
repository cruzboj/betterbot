"""The conversation, read-only. Text in it can be selected, copied and dragged into other programs."""
from PySide6.QtGui import QFont, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import QTextEdit


class ChatOutput(QTextEdit):
    def __init__(self):
        super().__init__()
        self.setReadOnly(True)
        self.setPlaceholderText("The conversation will appear here.")

    def add_message(self, sender, text):
        bold = QTextCharFormat()
        bold.setFontWeight(QFont.Weight.Bold)
        cursor = QTextCursor(self.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(f"{sender}\n" if self.document().isEmpty() else f"\n\n{sender}\n", bold)
        cursor.insertText(text, QTextCharFormat())          # plain text: a message is never read as HTML
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())

    def text(self):
        return self.toPlainText()
