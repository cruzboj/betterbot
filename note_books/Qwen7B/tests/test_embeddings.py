import huggingface_hub
from huggingface_hub.errors import LocalEntryNotFoundError

from src.tools.embeddings import cached_file


def test_cached_file_reads_the_local_copy_without_asking_the_hub(monkeypatch):
    calls = []

    def fake_download(repo, file_name, local_files_only=False):
        calls.append(local_files_only)
        return "local/path"

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    assert cached_file("some/repo", "weights") == "local/path"
    assert calls == [True]                                    # only the local look-up, no download


def test_cached_file_downloads_when_there_is_no_local_copy(monkeypatch):
    calls = []

    def fake_download(repo, file_name, local_files_only=False):
        calls.append(local_files_only)
        if local_files_only:
            raise LocalEntryNotFoundError("not in the cache")
        return "downloaded/path"

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    assert cached_file("some/repo", "weights") == "downloaded/path"
    assert calls == [True, False]
