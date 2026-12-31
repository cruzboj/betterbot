"""Downloads from a small web server on this PC that can break the connection."""
import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import huggingface_hub
import pytest

from src.tools import model_store
from src.tools.model_store import DownloadCancelled, download_model, downloaded_models, model_path

WEIGHTS = bytes(range(256)) * 40
FILES = {"config.json": b"{}", "model.safetensors": WEIGHTS, "README.md": b"hello", "onnx/model.safetensors": b"x",
         "consolidated.safetensors": b"x", "model.fp32.safetensors": b"x"}


class Hub:
    def __init__(self):
        self.requests = []              # (file, first byte)
        self.break_after = []           # for the next answers with weights: how many bytes to send before hanging up
        self.supports_ranges = True
        self.sha256 = hashlib.sha256(WEIGHTS).hexdigest()
        self.revision = "a" * 40

    def model_info(self, _api, name, files_metadata):
        siblings = [SimpleNamespace(rfilename=file, size=len(content), lfs=SimpleNamespace(sha256=self.sha256)
                                    if file == "model.safetensors" else None) for file, content in FILES.items()]
        return SimpleNamespace(siblings=siblings, sha=self.revision)


@pytest.fixture
def hub(monkeypatch):
    hub = Hub()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            file = self.path.lstrip("/")
            asked = self.headers.get("Range")
            start = int(asked[len("bytes="):-1]) if asked else 0
            hub.requests.append((file, start))
            content = FILES[file][start if hub.supports_ranges else 0:]
            self.send_response(206 if asked and hub.supports_ranges else 200)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            if file == "model.safetensors" and hub.break_after:
                content = content[:hub.break_after.pop(0)]
            self.wfile.write(content)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", lambda api, name, files_metadata:
                        hub.model_info(api, name, files_metadata))
    monkeypatch.setattr(huggingface_hub, "hf_hub_url", lambda name, file, revision:
                        f"http://127.0.0.1:{server.server_port}/{file}")
    monkeypatch.setattr(model_store, "CHUNK_BYTES", 1000)
    monkeypatch.setattr(model_store, "RETRY_SECONDS", 0)
    yield hub
    server.shutdown()
    server.server_close()


def download(folder, seen=None, cancel_at=None):
    seen = [] if seen is None else seen
    return download_model(folder, "org/model", {"name": "org/model"}, lambda *report: seen.append(report),
                          lambda: cancel_at is not None and bool(seen) and seen[-1][0] >= cancel_at)


def is_complete(folder):
    path = model_path(folder, "org/model")
    return (path / "model.safetensors").read_bytes() == WEIGHTS and downloaded_models(folder) == [{"name": "org/model"}]


def test_downloads_only_the_needed_files_and_then_lists_the_model(hub, tmp_path):
    seen = []
    assert download(tmp_path, seen) == model_path(tmp_path, "org/model")
    assert hub.requests == [("config.json", 0), ("model.safetensors", 0)]
    assert is_complete(tmp_path) and seen[-1] == (len(WEIGHTS) + 2, len(WEIGHTS) + 2)
    assert sorted(file.name for file in model_path(tmp_path, "org/model").iterdir()) == [
        "betterbot.json", "config.json", "model.safetensors"]


def test_a_cancelled_download_is_not_listed_and_continues_where_it_stopped(hub, tmp_path):
    with pytest.raises(DownloadCancelled):
        download(tmp_path, cancel_at=5000)
    assert downloaded_models(tmp_path) == []
    hub.requests.clear()
    seen = []
    download(tmp_path, seen)
    assert hub.requests == [("model.safetensors", 5000)] and is_complete(tmp_path)
    assert all(done >= 5000 for done, _total in seen[1:])


def test_a_dropped_connection_continues_by_itself(hub, tmp_path):
    hub.break_after = [3000, 2000]
    download(tmp_path)
    assert [start for file, start in hub.requests if file == "model.safetensors"] == [0, 3000, 5000]
    assert is_complete(tmp_path)


def test_gives_up_when_the_connection_keeps_failing(hub, tmp_path):
    hub.break_after = [0] * 50
    with pytest.raises((OSError, model_store.http.client.HTTPException)):
        download(tmp_path)
    assert len(hub.requests) == 1 + model_store.TRIES


def test_a_server_that_cannot_continue_sends_the_whole_file(hub, tmp_path):
    hub.break_after, hub.supports_ranges = [3000], False
    download(tmp_path)
    assert is_complete(tmp_path)


def test_damaged_weights_are_not_kept(hub, tmp_path):
    good, hub.sha256 = hub.sha256, "0" * 64
    with pytest.raises(OSError, match="damaged"):
        download(tmp_path)
    assert downloaded_models(tmp_path) == []
    hub.sha256 = good
    download(tmp_path)
    assert is_complete(tmp_path)


def test_parts_of_an_older_version_are_not_mixed_in(hub, tmp_path):
    with pytest.raises(DownloadCancelled):
        download(tmp_path, cancel_at=5000)
    hub.revision = "b" * 40
    hub.requests.clear()
    download(tmp_path)
    assert ("model.safetensors", 0) in hub.requests and [path.name for path in tmp_path.iterdir()] == ["org--model"]


def test_a_full_disk_is_reported_before_downloading(hub, tmp_path, monkeypatch):
    monkeypatch.setattr(model_store.shutil, "disk_usage", lambda path: SimpleNamespace(free=50))
    with pytest.raises(OSError, match="disk space"):
        download(tmp_path)
    assert hub.requests == []


def test_missing_folder_and_damaged_details_are_no_models(tmp_path):
    assert downloaded_models(tmp_path / "nothing") == []
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / model_store.DETAILS_FILE).write_text("{")
    assert downloaded_models(tmp_path) == []
