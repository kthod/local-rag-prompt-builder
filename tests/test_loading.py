"""Focused tests for UTF-8 document loading."""

from pathlib import Path

import pytest

from rag_prompt_builder.loading import load_text_file


def test_loads_unicode_text(tmp_path: Path) -> None:
    source = tmp_path / "notes.txt"
    source.write_bytes("Καλημέρα — project notes".encode("utf-8"))

    assert load_text_file(source) == "Καλημέρα — project notes"


def test_accepts_utf8_byte_order_mark(tmp_path: Path) -> None:
    source = tmp_path / "with-bom.txt"
    source.write_bytes(b"\xef\xbb\xbfFirst paragraph")

    assert load_text_file(source) == "First paragraph"


def test_preserves_line_endings_for_the_chunker(tmp_path: Path) -> None:
    source = tmp_path / "mixed-lines.txt"
    source.write_bytes(b"first\r\nsecond\rthird\n")

    assert load_text_file(source) == "first\r\nsecond\rthird\n"


def test_rejects_invalid_utf8(tmp_path: Path) -> None:
    source = tmp_path / "invalid.txt"
    source.write_bytes(b"valid prefix \xff invalid suffix")

    with pytest.raises(UnicodeDecodeError):
        load_text_file(source)


def test_rejects_missing_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_text_file(tmp_path / "missing.txt")


def test_rejects_directory(tmp_path: Path) -> None:
    with pytest.raises(IsADirectoryError):
        load_text_file(tmp_path)
