"""The main window: the chat, and a button with the active model that opens the list to choose from.
All answers come from the backend."""
import os

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMainWindow, QPushButton, QSplitter, QVBoxLayout, QWidget

from frontend.background import BackgroundCall
from frontend.chat_input import ChatInput
from frontend.chat_output import ChatOutput
from frontend.model_list import ModelList
from frontend.progress_circle import ProgressCircle

NO_MODEL = "No model active"
LIST_WIDTH, LIST_HEIGHT = 340, 340
GAP = 8


class MainWindow(QMainWindow):
    _download_progress = Signal(object)                     # a Progress, sent by the download thread

    def __init__(self, backend):
        super().__init__()
        self._backend = backend
        self._call = None
        self._answer_call = None
        self._download_call = None
        self.setWindowTitle("BetterBot")
        self.resize(1000, 720)
        self.setMinimumSize(LIST_WIDTH + 200, LIST_HEIGHT + 100)

        self.specs_label = QLabel()
        self.specs_label.setWordWrap(True)
        self.progress_circle = ProgressCircle()
        self.progress_circle.hide()
        self.model_button = QPushButton()
        self.model_button.setMinimumSize(170, 40)
        self.model_button.setMaximumWidth(LIST_WIDTH)
        self.model_button.clicked.connect(self.toggle_list)

        self.chat_output = ChatOutput()
        self.chat_input = ChatInput()
        self.chat_input.submitted.connect(self._send)
        self.chat_input.files_dropped.connect(self._add_files)
        chat = QSplitter(Qt.Orientation.Vertical)           # the line between the two can be dragged
        chat.setChildrenCollapsible(False)
        chat.addWidget(self.chat_output)
        chat.addWidget(self.chat_input)
        chat.setStretchFactor(0, 1)
        chat.setSizes([500, 130])

        page = QWidget()
        bottom = QHBoxLayout()
        bottom.addWidget(self.specs_label, 1)
        bottom.addWidget(self.progress_circle)
        bottom.addWidget(self.model_button)
        layout = QVBoxLayout(page)
        layout.addWidget(chat, 1)
        layout.addLayout(bottom)
        self.setCentralWidget(page)

        self.model_list = ModelList(page)                   # floats over the page, so opening it moves nothing
        self.model_list.hide()
        self.model_list.picked.connect(self._choose)
        self.model_list.cancelled.connect(self._cancel_download)
        self._download_progress.connect(self._show_progress)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, self.model_list.hide)

        self.chat_input.box.setFocus()
        self._show_active_model()
        self.specs_label.setText("Checking this PC...")
        self.model_button.setEnabled(False)
        self._start(self._backend.system_specs, self._show_specs, self._specs_failed)

    def toggle_list(self):
        if self.model_list.isVisible():
            self.model_list.hide()
            return
        self._open_list()
        if not self._backend.searched and not self._call.isRunning():
            self.model_list.show_message("Searching Hugging Face for more models...")
            self._start(self._backend.search_models, self._show_models, self._models_failed)

    def _open_list(self):
        self._refresh_list()
        self._place_list()
        self.model_list.show()
        self.model_list.raise_()

    def _refresh_list(self):
        self.model_list.show_models(self._backend.downloaded_models(), self._backend.available_models())

    def _start(self, function, when_done, when_failed):
        self._call = BackgroundCall(function, parent=self)
        self._call.succeeded.connect(when_done)
        self._call.failed.connect(when_failed)
        self._call.start()

    def _show_specs(self, specs):
        place = f"{specs.gpu} ({specs.gpu_memory_gib:.1f} GB)" if specs.gpu else f"CPU ({specs.ram_gib:.1f} GB RAM)"
        self.specs_label.setText(f"{place}\nWarning: {specs.warning}" if specs.warning else place)
        self.model_button.setEnabled(True)

    def _specs_failed(self, error):
        self.specs_label.setText(f"Could not check this PC. {_explain(error)}")
        self.model_button.setEnabled(True)                  # opening the list checks again

    def _show_models(self, _result):
        self._refresh_list()
        self.model_list.show_message("")
        self._show_specs(self._backend.system_specs())

    def _models_failed(self, error):
        self.model_list.show_message("Could not search for more models. Close and reopen this list to try again.\n"
                                     f"{_explain(error)}")

    def _choose(self, model):
        if self._download_call is not None:
            return
        self.model_list.hide()
        if not self._backend.is_downloaded(model):
            self.model_button.setText("Starting download...")
            self.model_button.setToolTip(model.name)
            self.progress_circle.set_percent(0)
            self.progress_circle.show()
            self.model_list.show_download(f"Downloading {model.name}")
        self._download_call = BackgroundCall(self._backend.activate_model, model, self._download_progress.emit, parent=self)
        self._download_call.succeeded.connect(lambda _completed: self._download_ended())
        self._download_call.failed.connect(self._download_ended)
        self._download_call.start()

    def _show_progress(self, progress):
        if self._download_call is not None:                 # not a late report of a download that ended
            time_left = _time_left(progress.seconds_left)
            self.progress_circle.set_percent(progress.percent)
            self.model_button.setText(f"Downloading\n{time_left}")
            self.model_list.show_download(f"Downloading {self.model_button.toolTip()}\n{progress.done_gb:.2f} of "
                                          f"{progress.total_gb:.2f} GB, {time_left}")

    def _cancel_download(self):
        self.model_list.show_download("Stopping...")
        self._backend.cancel_download()

    def _download_ended(self, error=None):
        self._download_call.wait()
        self._download_call = None
        self.model_list.end_download()
        self.progress_circle.hide()
        self._show_active_model()
        self._refresh_list()
        if error is not None:
            self._open_list()
            self.model_list.show_message(f"The download stopped. Choose the model again to continue it.\n{_explain(error)}")

    def _show_active_model(self):
        model = self._backend.active_model
        self.model_button.setText(model.name.split("/")[-1] if model else NO_MODEL)
        self.model_button.setToolTip(model.name if model else "Choose a model")

    def _send(self, text):
        self._show_message(self._backend.add_user_message(text))
        self.chat_input.clear()
        self.chat_input.set_busy(True)
        self._answer_call = BackgroundCall(self._backend.answer, parent=self)
        self._answer_call.succeeded.connect(self._show_message)
        self._answer_call.failed.connect(lambda error: self.chat_output.add_message("Error", _explain(error)))
        self._answer_call.finished.connect(lambda: self.chat_input.set_busy(False))
        self._answer_call.start()

    def _show_message(self, message):
        self.chat_output.add_message(message.sender, message.text)

    def _add_files(self, paths):
        problems = []
        for path in paths:
            try:
                self.chat_input.add_text(self._backend.read_text_file(path))
            except ValueError as error:
                problems.append(str(error))
        self.chat_input.show_hint("\n".join(problems))

    def _place_list(self):
        """Right above the button, with their right edges in line."""
        button = self.model_button.geometry()
        self.model_list.setGeometry(button.right() + 1 - LIST_WIDTH, button.top() - GAP - LIST_HEIGHT,
                                    LIST_WIDTH, LIST_HEIGHT)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.centralWidget().layout().activate()
        self._place_list()

    def closeEvent(self, event):
        self.hide()
        self._backend.cancel_download()
        for call in (self._call, self._answer_call, self._download_call):
            if call is not None and not call.wait(5000):    # Qt must not destroy a running thread
                os._exit(0)                                 # stuck on the network; a partial download stays usable
        super().closeEvent(event)


def _time_left(seconds):
    if seconds is None:
        return "estimating time..."
    if seconds < 60:
        return "less than a minute left"
    minutes = round(seconds / 60)
    return f"about {minutes} min left" if minutes < 60 else f"about {minutes // 60} h {minutes % 60} min left"


def _explain(error):
    return f"{type(error).__name__}: {error}"
