import pytest

from src.tools.text_files import read_text_file


def test_reads_utf8_with_or_without_a_byte_order_mark(tmp_path):
    for encoding in ("utf-8", "utf-8-sig"):
        path = tmp_path / "story.TXT"
        path.write_text("caf\u00e9 \u05e9\u05dc\u05d5\u05dd", encoding=encoding)
        assert read_text_file(path, 100) == "caf\u00e9 \u05e9\u05dc\u05d5\u05dd"


@pytest.mark.parametrize("name, content, problem", [
    ("a.pdf", b"x", "only .txt"), ("big.txt", b"x" * 101, "larger"), ("old.txt", b"caf\xe9", "UTF-8"),
    ("empty.txt", b" \n", "empty"), ("missing.txt", None, "could not be read")])
def test_unusable_files_are_explained(tmp_path, name, content, problem):
    if content is not None:
        (tmp_path / name).write_bytes(content)
    with pytest.raises(ValueError, match=problem):
        read_text_file(tmp_path / name, 100)
