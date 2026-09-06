"""Focused tests for UTF-8 text and searchable PDF loading."""

from pathlib import Path

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from rag_prompt_builder.loading import (
    EncryptedPdfError,
    NoExtractablePdfTextError,
    PdfExtractionError,
    load_document,
    load_pdf_file,
    load_text_file,
)


class FakePdfPage:
    def __init__(
        self,
        text: str | None = None,
        error: Exception | None = None,
    ) -> None:
        self._text = text
        self._error = error

    def extract_text(self) -> str | None:
        if self._error is not None:
            raise self._error
        return self._text


class FakePdfReader:
    def __init__(
        self,
        pages: list[FakePdfPage],
        *,
        encrypted: bool = False,
        decryption_result: int = 0,
    ) -> None:
        self.pages = pages
        self.is_encrypted = encrypted
        self._decryption_result = decryption_result
        self.passwords: list[str] = []

    def decrypt(self, password: str) -> int:
        self.passwords.append(password)
        return self._decryption_result


def write_searchable_pdf(path: Path, page_texts: list[str]) -> None:
    """Create a minimal searchable PDF without adding another test dependency."""
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_reference = writer._add_object(font)

    for text in page_texts:
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject(
                    {NameObject("/F1"): font_reference}
                )
            }
        )
        stream = DecodedStreamObject()
        stream.set_data(
            f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("ascii")
        )
        page[NameObject("/Contents")] = writer._add_object(stream)

    with path.open("wb") as output:
        writer.write(output)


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


def test_pdf_extracts_non_empty_pages_with_page_markers(tmp_path: Path) -> None:
    source = tmp_path / "manual.pdf"
    source.write_bytes(b"fake PDF for injected reader")
    reader = FakePdfReader(
        [
            FakePdfPage("First page.\nSecond line."),
            FakePdfPage("  \n"),
            FakePdfPage("Τρίτη σελίδα."),
        ]
    )

    text = load_pdf_file(source, reader_factory=lambda _: reader)

    assert text == (
        "--- PDF PAGE 1 ---\n\nFirst page.\nSecond line.\n\n"
        "--- PDF PAGE 3 ---\n\nΤρίτη σελίδα."
    )


def test_pdf_extracts_text_from_a_real_file(tmp_path: Path) -> None:
    source = tmp_path / "searchable.pdf"
    write_searchable_pdf(source, ["Alpha procedure", "Beta result"])

    text = load_pdf_file(source)

    assert "--- PDF PAGE 1 ---\n\nAlpha procedure" in text
    assert "--- PDF PAGE 2 ---\n\nBeta result" in text


def test_pdf_accepts_encryption_with_an_empty_password(tmp_path: Path) -> None:
    source = tmp_path / "empty-password.pdf"
    source.write_bytes(b"fake PDF for injected reader")
    reader = FakePdfReader(
        [FakePdfPage("Readable text")],
        encrypted=True,
        decryption_result=1,
    )

    assert "Readable text" in load_pdf_file(
        source,
        reader_factory=lambda _: reader,
    )
    assert reader.passwords == [""]


def test_pdf_rejects_password_protection(tmp_path: Path) -> None:
    source = tmp_path / "protected.pdf"
    source.write_bytes(b"fake PDF for injected reader")
    reader = FakePdfReader(
        [FakePdfPage("Hidden text")],
        encrypted=True,
        decryption_result=0,
    )

    with pytest.raises(EncryptedPdfError, match="password-protected"):
        load_pdf_file(source, reader_factory=lambda _: reader)


def test_pdf_rejects_document_without_searchable_text(tmp_path: Path) -> None:
    source = tmp_path / "scan.pdf"
    source.write_bytes(b"fake PDF for injected reader")
    reader = FakePdfReader([FakePdfPage(None), FakePdfPage(" \n")])

    with pytest.raises(NoExtractablePdfTextError, match="Run OCR"):
        load_pdf_file(source, reader_factory=lambda _: reader)


def test_pdf_reports_page_that_failed_extraction(tmp_path: Path) -> None:
    source = tmp_path / "broken.pdf"
    source.write_bytes(b"fake PDF for injected reader")
    reader = FakePdfReader([FakePdfPage(error=ValueError("bad stream"))])

    with pytest.raises(PdfExtractionError, match="PDF page 1"):
        load_pdf_file(source, reader_factory=lambda _: reader)


def test_document_loader_dispatches_pdf_case_insensitively(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "manual.PDF"
    calls: list[Path] = []

    def fake_pdf_loader(path: str | Path) -> str:
        calls.append(Path(path))
        return "PDF text"

    monkeypatch.setattr(
        "rag_prompt_builder.loading.load_pdf_file",
        fake_pdf_loader,
    )

    assert load_document(source) == "PDF text"
    assert calls == [source]


def test_document_loader_keeps_text_compatibility(tmp_path: Path) -> None:
    source = tmp_path / "notes.md"
    source.write_text("Plain UTF-8 text", encoding="utf-8")

    assert load_document(source) == "Plain UTF-8 text"
