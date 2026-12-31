"""The folder of downloaded models: one plain folder per model, which transformers can open by its path.
An unfinished model sits in a folder ending in .partial and gets its real name only once every file is complete."""
import hashlib
import http.client
import json
import re
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

DETAILS_FILE = "betterbot.json"
WEIGHTS = re.compile(r"model(-\d+-of-\d+)?\.safetensors")
OTHER_FILES = {".json", ".txt", ".model", ".jinja", ".tiktoken", ".bpe"}
SPARE_BYTES = 1_000_000_000         # disk space to leave free
CHUNK_BYTES = 1 << 20
TRIES = 5                           # connection failures in a row, without any progress, before giving up
RETRY_SECONDS = 2


class DownloadCancelled(Exception):
    pass


def model_path(folder, name):
    return Path(folder) / name.replace("/", "--")


def downloaded_models(folder):
    """The details dict of every complete model, newest download first."""
    files = [file for file in Path(folder).glob(f"*/{DETAILS_FILE}") if file.parent.suffix != ".partial"]
    found = []
    for file in sorted(files, key=lambda file: file.stat().st_mtime, reverse=True):
        try:
            found.append(json.loads(file.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue                                        # damaged: offered for download again
    return found


def download_model(folder, name, details, on_progress, is_cancelled):
    """Downloads a model, or the rest of it if an earlier download was stopped, and returns its path.
    on_progress(done_bytes, total_bytes) is called along the way; once is_cancelled() is true, DownloadCancelled is raised."""
    from huggingface_hub import HfApi, hf_hub_url

    info = HfApi(token=False).model_info(name, files_metadata=True)
    files = [file for file in info.siblings if _is_needed(file.rfilename)]
    if not any(WEIGHTS.fullmatch(file.rfilename) for file in files):
        raise ValueError(f"{name} has no weights in the format this app uses.")
    target, total = model_path(folder, name), sum(file.size for file in files)
    partial = target.with_name(f"{target.name}.{info.sha[:10]}.partial")
    for old in target.parent.glob(f"{target.name}.*.partial"):
        if old != partial:                                  # an unfinished download of an older version of this model
            shutil.rmtree(old)
    partial.mkdir(parents=True, exist_ok=True)
    already = sum(file.stat().st_size for file in partial.iterdir())
    if shutil.disk_usage(partial).free < total - already + SPARE_BYTES:
        raise OSError(f"Not enough free disk space: {name} needs {total / 1e9:.1f} GB.")

    finished = 0
    for file in files:
        _download_file(hf_hub_url(name, file.rfilename, revision=info.sha), partial / file.rfilename, file.size,
                       file.lfs.sha256 if file.lfs else None,
                       lambda done, before=finished: on_progress(before + done, total), is_cancelled)
        finished += file.size
    (partial / DETAILS_FILE).write_text(json.dumps(details), encoding="utf-8")
    if target.exists():                                     # a damaged copy, or it would not be downloaded again
        shutil.rmtree(target)
    return partial.rename(target)


def _is_needed(file):
    return "/" not in file and (bool(WEIGHTS.fullmatch(file)) or Path(file).suffix in OTHER_FILES)


def _download_file(url, path, size, sha256, on_bytes, is_cancelled):
    """Downloads one file into path, continuing from what an earlier try left in path + ".part"."""
    if path.exists():
        on_bytes(size)
        return
    part = path.with_name(path.name + ".part")
    part.touch()
    tries = 0
    while (done := part.stat().st_size) < size:
        try:
            _fetch_rest(url, part, done, on_bytes, is_cancelled)
            problem = ConnectionError("the connection closed early")
        except urllib.error.HTTPError as error:
            if error.code < 500 and error.code != 429:      # refused: trying again won't help
                raise
            problem = error
        except (OSError, http.client.HTTPException) as error:
            problem = error
        now = part.stat().st_size
        tries = 0 if now > done else tries + 1
        if now < size:
            if tries == TRIES:
                raise problem
            _wait(RETRY_SECONDS, is_cancelled)
    if part.stat().st_size != size or (sha256 and _sha256(part, is_cancelled) != sha256):
        part.unlink()
        raise OSError(f"{path.name} arrived damaged. Please try again.")
    part.rename(path)
    on_bytes(size)


def _fetch_rest(url, part, done, on_bytes, is_cancelled):
    if is_cancelled():
        raise DownloadCancelled()
    request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
    with urllib.request.urlopen(request, timeout=20) as answer:
        if done and answer.status != 206:                   # the server sends the whole file again
            done = 0
        with open(part, "ab" if done else "wb") as file:
            while chunk := answer.read(CHUNK_BYTES):
                file.write(chunk)
                done += len(chunk)
                on_bytes(done)
                if is_cancelled():
                    raise DownloadCancelled()


def _sha256(path, is_cancelled):
    result = hashlib.sha256()
    with open(path, "rb") as file:
        while chunk := file.read(8 * CHUNK_BYTES):
            result.update(chunk)
            if is_cancelled():
                raise DownloadCancelled()
    return result.hexdigest()


def _wait(seconds, is_cancelled):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if is_cancelled():
            raise DownloadCancelled()
        time.sleep(0.05)
