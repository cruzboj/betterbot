import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import backend
from src.tools.hardware import SystemSpecs
from src.tools.model_catalog import HubModel


def searched(app):
    app.search_models()
    return app


def models_on(monkeypatch, specs, folder="no such folder"):
    catalog = [HubModel("1B", 10**9, 1), HubModel("7B", 7 * 10**9, 1), HubModel("70B", 70 * 10**9, 1)]
    monkeypatch.setattr(backend.model_catalog, "fetch_models", lambda limit, min_parameters: catalog)
    monkeypatch.setattr(backend.hardware, "check_system", lambda: specs)
    return {model.name: model.precision for model in searched(backend.Backend(folder)).available_models()}


def test_gpu_memory_decides_when_there_is_a_gpu(monkeypatch):
    assert models_on(monkeypatch, SystemSpecs("cpu", 8, 512, "gpu", 6)) == {"1B": "16-bit"}
    assert models_on(monkeypatch, SystemSpecs("cpu", 8, 512, "gpu", 8)) == {"1B": "16-bit", "7B": "4-bit"}


def test_ram_decides_without_a_gpu_and_4_bit_is_not_offered(monkeypatch):
    assert models_on(monkeypatch, SystemSpecs("cpu", 8, 16)) == {"1B": "16-bit"}
    assert models_on(monkeypatch, SystemSpecs("cpu", 8, 32)) == {"1B": "16-bit", "7B": "16-bit"}


def test_activating_downloads_once_and_moves_the_model_to_the_downloaded_ones(monkeypatch, tmp_path):
    monkeypatch.setattr(backend.hardware, "check_system", lambda: SystemSpecs("cpu", 8, 16, "gpu", 8))
    monkeypatch.setattr(backend.model_catalog, "fetch_models", lambda *_: [HubModel("a", 10**9, 1), HubModel("b", 10**9, 1)])
    asked = []

    def fake_download(folder, name, details, on_progress, is_cancelled):
        asked.append(name)
        (folder / name).mkdir()
        (folder / name / backend.model_store.DETAILS_FILE).write_text(json.dumps(details))

    monkeypatch.setattr(backend.model_store, "download_model", fake_download)
    app = backend.Backend(tmp_path)
    assert not app.searched and app.available_models() == []
    model = searched(app).available_models()[1]
    assert app.active_model is None and app.downloaded_models() == []
    for _ in range(2):
        assert app.activate_model(model, print)
    assert asked == ["b"] and app.active_model == model
    again = backend.Backend(tmp_path)               # the app opened the next time
    assert again.downloaded_models() == [model] and [m.name for m in searched(again).available_models()] == ["a"]


def test_a_failed_download_keeps_the_active_model(monkeypatch, tmp_path):
    monkeypatch.setattr(backend.hardware, "check_system", lambda: SystemSpecs("cpu", 8, 16))
    monkeypatch.setattr(backend.model_store, "download_model", lambda *_: 1 / 0)
    app = backend.Backend(tmp_path)
    app.active_model = "earlier"
    with pytest.raises(ZeroDivisionError):
        app.activate_model(HubModel("a", 1, 1), print)
    assert app.active_model == "earlier"


def test_a_cancelled_download_returns_false_and_keeps_the_active_model(monkeypatch, tmp_path):
    monkeypatch.setattr(backend.hardware, "check_system", lambda: SystemSpecs("cpu", 8, 16))
    app = backend.Backend(tmp_path)

    def cancelled_download(folder, name, details, on_progress, is_cancelled):
        app.cancel_download()
        assert is_cancelled()
        raise backend.model_store.DownloadCancelled()

    monkeypatch.setattr(backend.model_store, "download_model", cancelled_download)
    assert app.activate_model(HubModel("a", 1, 1), print) is False and app.active_model is None


def test_the_conversation_can_be_read_back_in_order():
    app = backend.Backend()
    app.add_user_message("hello")
    assert "No model is active" in app.answer().text
    app.active_model = SimpleNamespace(name="org/model")
    app.add_user_message("again")
    assert "org/model" in app.answer().text
    assert [message.sender for message in app.conversation] == [backend.USER, backend.APP] * 2
    assert app.conversation[0].text == "hello"


def test_backend_loads_neither_the_gui_nor_torch():
    code = "import sys, src.backend; print([m for m in ('PySide6', 'torch', 'frontend') if m in sys.modules])"
    root = Path(__file__).resolve().parents[1]
    assert subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True).stdout.strip() == "[]"


def test_the_window_code_only_uses_the_gui_library_and_the_backend():
    allowed = re.compile(r"(PySide6|frontend)(\..+)?|src\.backend|os|sys")
    for file in (Path(__file__).resolve().parents[1] / "frontend").glob("*.py"):
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            names = [node.module] if isinstance(node, ast.ImportFrom) else \
                [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
            assert all(allowed.fullmatch(name) for name in names), (file.name, names)
