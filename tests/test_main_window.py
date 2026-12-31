"""The window with a fake backend, without a screen."""
import os
import threading
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl  # noqa: E402
from PySide6.QtGui import QDragEnterEvent, QDropEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from frontend.main_window import NO_MODEL, MainWindow  # noqa: E402
from src.backend import Backend  # noqa: E402
from src.tools.download_progress import Progress  # noqa: E402
from src.tools.hardware import SystemSpecs  # noqa: E402
from src.tools.model_catalog import CompatibleModel  # noqa: E402

MODELS = [CompatibleModel("org/small", 1_500_000_000, 1234, "16-bit", 3.8, 3.0),
          CompatibleModel("org/medium", 4_000_000_000, 99, "4-bit", 3.6, 8.0)]


class FakeBackend(Backend):             # the real conversation and files, but no hardware check or internet
    def __init__(self):
        super().__init__()
        self.on_disk = []
        self.download_may_finish = threading.Event()
        self.download_may_finish.set()
        self.search_may_finish = threading.Event()
        self.search_may_finish.set()
        self.error = None
        self.searches = 0

    def system_specs(self):
        return SystemSpecs("Some CPU", 8, 16, "Some GPU", 8)

    def search_models(self):
        self.searches += 1
        self.search_may_finish.wait(5)
        if self.error:
            raise self.error
        self._found = MODELS

    def downloaded_models(self):
        return list(self.on_disk)

    def activate_model(self, model, on_progress):
        if model not in self.on_disk:
            on_progress(Progress(2.0, 8.0, 25, 185))
            while not self.download_may_finish.wait(0.01):
                if self._cancelled.is_set():
                    return False
            if self.error:
                raise self.error
            self.on_disk.append(model)
        self.active_model = model
        return True


@pytest.fixture
def window():
    QApplication.instance() or QApplication([])
    window = MainWindow(FakeBackend())
    window.show()
    wait_until(window.model_button.isEnabled)
    yield window
    window._backend.search_may_finish.set()
    window.close()


def wait_until(condition):
    end = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < end, "timed out"
        QApplication.processEvents()
        time.sleep(0.005)


def rows(window):
    items = window.model_list.list
    return [items.item(row).text().split("\n")[0] for row in range(items.count())]


def open_list(window):
    window.model_button.click()
    wait_until(lambda: any("Available" in row for row in rows(window)))


def pick(window, name):
    window.model_list.list.itemClicked.emit(window.model_list.list.item(rows(window).index(name)))


def test_starts_with_no_active_model_and_a_closed_list(window):
    assert window.model_button.text() == NO_MODEL
    assert window.focusWidget() is window.chat_input.box
    assert not window.model_list.isVisible()
    assert "Some GPU" in window.specs_label.text()


def test_choosing_downloads_activates_and_lists_the_model_first(window):
    open_list(window)
    assert rows(window) == ["Available to download (2)", "org/small", "org/medium"]
    window._backend.download_may_finish.clear()
    pick(window, "org/medium")
    assert not window.model_list.isVisible()
    wait_until(lambda: "about 3 min left" in window.model_button.text())
    assert window.progress_circle.isVisible() and window.progress_circle.percent == 25
    window.model_button.click()
    assert "2.00 of 8.00 GB" in window.model_list.download_label.text() and not window.model_list.list.isEnabled()
    window._backend.download_may_finish.set()
    wait_until(lambda: window.model_button.text() == "medium")
    assert window._backend.active_model == MODELS[1] and not window.progress_circle.isVisible()
    assert rows(window) == ["Downloaded (1)", "org/medium", "Available to download (1)", "org/small"]


def test_a_download_can_be_cancelled_and_nothing_changes(window):
    open_list(window)
    window._backend.download_may_finish.clear()
    pick(window, "org/small")
    wait_until(lambda: "Downloading" in window.model_button.text())
    window.model_button.click()
    window.model_list.cancel_button.click()
    wait_until(lambda: window.model_button.text() == NO_MODEL)
    assert window._backend.active_model is None and window.model_list.list.isEnabled()


def test_a_failed_download_opens_the_list_with_the_reason(window):
    open_list(window)
    window._backend.error = OSError("disk full")
    pick(window, "org/small")
    wait_until(lambda: "disk full" in window.model_list.message.text())
    assert window.model_list.isVisible() and window.model_button.text() == NO_MODEL


def test_downloaded_models_are_listed_without_internet(window):
    window._backend.on_disk, window._backend.error = [MODELS[0]], ConnectionError("no internet")
    window.model_button.click()
    wait_until(lambda: "no internet" in window.model_list.message.text())
    assert rows(window) == ["Downloaded (1)", "org/small"]
    pick(window, "org/small")
    wait_until(lambda: window.model_button.text() == "small")


def test_closing_the_window_stops_a_download(window):
    open_list(window)
    window._backend.download_may_finish.clear()
    pick(window, "org/small")
    wait_until(lambda: "Downloading" in window.model_button.text())
    window.close()
    assert window._backend.on_disk == []


def test_the_button_also_closes_the_list_and_the_search_runs_once(window):
    open_list(window)
    window.model_button.click()
    assert not window.model_list.isVisible() and window.model_button.text() == NO_MODEL
    window.model_button.click()
    assert window.model_list.isVisible() and window._backend.searches == 1


def test_reopening_during_a_search_does_not_start_another(window):
    window._backend.search_may_finish.clear()
    for _ in range(3):
        window.model_button.click()
    assert "Searching" in window.model_list.message.text()
    window._backend.search_may_finish.set()
    wait_until(lambda: len(rows(window)) == 3)
    assert window._backend.searches == 1


def test_a_failed_search_is_shown_and_retried_on_reopening(window):
    window._backend.error = ConnectionError("no internet")
    window.model_button.click()
    wait_until(lambda: "no internet" in window.model_list.message.text())
    wait_until(lambda: not window._call.isRunning())
    window._backend.error = None
    window.model_button.click()
    open_list(window)


def test_the_list_sits_above_the_button_after_a_resize(window):
    open_list(window)
    window.resize(1300, 900)
    QApplication.processEvents()
    panel, button = window.model_list.geometry(), window.model_button.geometry()
    assert panel.bottom() < button.top() and panel.right() == button.right()


def drop(window, *paths):
    """Drops files on the input the way Explorer offers them. Returns the drop event."""
    data = QMimeData()
    data.setUrls([QUrl.fromLocalFile(str(path)) for path in paths])
    target = window.chat_input.box.viewport()
    offered = Qt.DropAction.CopyAction | Qt.DropAction.MoveAction
    details = (offered, data, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    enter = QDragEnterEvent(QPointF(5, 5).toPoint(), *details)
    QApplication.sendEvent(target, enter)
    assert enter.isAccepted()
    event = QDropEvent(QPointF(5, 5), *details)
    QApplication.sendEvent(target, event)
    return event


def test_enter_sends_and_shift_enter_adds_a_line(window):
    box = window.chat_input.box
    QTest.keyClicks(box, "first")
    QTest.keyClick(box, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
    QTest.keyClicks(box, "second <b>")
    assert window.chat_input.text() == "first\nsecond <b>"
    QTest.keyClick(box, Qt.Key.Key_Return)
    wait_until(window.chat_input.send_button.isEnabled)
    assert window.chat_input.text() == ""
    assert "first\nsecond <b>" in window.chat_output.text() and "No model is active" in window.chat_output.text()
    assert [message.text for message in window._backend.conversation][0] == "first\nsecond <b>"


def test_empty_messages_and_sending_while_busy_do_nothing(window):
    window.chat_input.send_button.click()
    window.chat_input.add_text("hi")
    window.chat_input.set_busy(True)
    QTest.keyClick(window.chat_input.box, Qt.Key.Key_Return)
    assert window._backend.conversation == [] and window.chat_input.text() == "hi"


def test_a_dropped_text_file_fills_the_input_and_is_copied_not_moved(window, tmp_path):
    story = tmp_path / "my story.txt"
    story.write_text("Once upon a time \u05e9\u05dc\u05d5\u05dd", encoding="utf-8")
    event = drop(window, story, tmp_path / "picture.png")
    assert window.chat_input.text() == "Once upon a time \u05e9\u05dc\u05d5\u05dd"
    assert "picture.png" in window.chat_input.hint.text()
    assert event.dropAction() == Qt.DropAction.CopyAction and story.exists()
