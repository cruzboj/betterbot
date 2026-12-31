"""Reads a text file the user picked."""
from pathlib import Path


def read_text_file(path, max_bytes):
    """The text of a .txt file. Raises ValueError with a message for the user if it can't be used."""
    path = Path(path)
    if path.suffix.lower() != ".txt":
        raise ValueError(f"{path.name}: only .txt files are supported.")
    try:
        if path.stat().st_size > max_bytes:
            raise ValueError(f"{path.name}: the file is larger than {max_bytes / 1e6:.0f} MB.")
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError(f"{path.name}: the file is not saved as UTF-8 text.") from None
    except OSError as error:
        raise ValueError(f"{path.name}: could not be read ({error.strerror}).") from None
    if not text.strip():
        raise ValueError(f"{path.name}: the file is empty.")
    return text
