"""The panel that lists the models: the downloaded ones first, then the ones that can be downloaded.
It only shows them and tells which one was picked, or that a download should stop."""
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QLabel, QListWidget, QListWidgetItem, QPushButton, QVBoxLayout


class ModelList(QFrame):
    picked = Signal(object)
    cancelled = Signal()

    def __init__(self, parent):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setAutoFillBackground(True)
        self.download_label = QLabel()
        self.download_label.setWordWrap(True)
        self.cancel_button = QPushButton("Cancel download")
        self.cancel_button.clicked.connect(self.cancelled)
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.list = QListWidget()
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.itemClicked.connect(self._pick)
        self.list.itemActivated.connect(self._pick)         # Enter key
        layout = QVBoxLayout(self)
        layout.addWidget(self.download_label)
        layout.addWidget(self.cancel_button)
        layout.addWidget(self.message)
        layout.addWidget(self.list, 1)
        self.show_message("")
        self.end_download()

    def show_models(self, downloaded, available):
        self.list.clear()
        self._add_group(f"Downloaded ({len(downloaded)})", downloaded, "on this PC")
        self._add_group(f"Available to download ({len(available)})", available, "download {:.1f} GB")

    def show_message(self, text):
        self.message.setText(text)
        self.message.setVisible(bool(text))

    def show_download(self, text):
        """While a model downloads, no other one can be picked."""
        self.download_label.setText(text)
        self.download_label.show()
        self.cancel_button.show()
        self.list.setEnabled(False)

    def end_download(self):
        self.download_label.hide()
        self.cancel_button.hide()
        self.list.setEnabled(True)

    def _add_group(self, title, models, place):
        if not models:
            return
        header = QListWidgetItem(title)
        header.setFlags(Qt.ItemFlag.NoItemFlags)            # a title, can't be picked
        font = header.font()
        font.setBold(True)
        header.setFont(font)
        self.list.addItem(header)
        for model in models:
            item = QListWidgetItem(f"{model.name}\n{model.precision}, ~{model.memory_gib:.1f} GB memory, "
                                   f"{place.format(model.download_gb)}")
            item.setToolTip(f"{model.name}\n{model.parameters / 1e9:.1f} B parameters")
            item.setData(Qt.ItemDataRole.UserRole, model)
            self.list.addItem(item)

    def _pick(self, item):
        model = item.data(Qt.ItemDataRole.UserRole)
        if model is not None and self.isVisible():          # a double click reports the same pick twice
            self.picked.emit(model)
