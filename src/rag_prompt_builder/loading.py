"""Load text and searchable PDF documents for downstream chunking."""

from collections.abc import Callable
from pathlib import Path
from typing import Any


PdfReaderFactory = Callable[[str], Any]


class PdfExtractionError(RuntimeError):
    """Base error raised when a PDF cannot be converted to text."""


class EncryptedPdfError(PdfExtractionError):
    """Raised when a PDF requires a password."""


class NoExtractablePdfTextError(PdfExtractionError):
    """Raised when a PDF has no searchable text layer."""


def _validated_file(path: str | Path) -> Path:
    """Return a file path after applying the loaders' shared checks."""
    file_path = Path(path)

    if not file_path.exists():
        raise FileNotFoundError(f"File does not exist: {file_path}")

    if not file_path.is_file():
        raise IsADirectoryError(f"Path is not a file: {file_path}")

    return file_path


def load_text_file(path: str | Path) -> str:
    """Read one UTF-8 text file while preserving its original line endings."""
    file_path = _validated_file(path)

    with file_path.open(
        mode="r",
        encoding="utf-8-sig",
        errors="strict",
        newline="",
    ) as file:
        return file.read()


def load_pdf_file(
    path: str | Path,
    *,
    reader_factory: PdfReaderFactory | None = None,
) -> str:
    """Extract searchable text page by page from one PDF document."""
    file_path = _validated_file(path)

    if reader_factory is None:
        from pypdf import PdfReader

        reader_factory = PdfReader

    try:
        reader = reader_factory(str(file_path))
    except Exception as error:
        raise PdfExtractionError(f"Could not open PDF: {file_path}") from error

    try:
        is_encrypted = bool(reader.is_encrypted)
    except Exception as error:
        raise PdfExtractionError(
            f"Could not inspect PDF encryption: {file_path}"
        ) from error

    if is_encrypted:
        try:
            decryption_result = reader.decrypt("")
        except Exception as error:
            raise EncryptedPdfError(
                f"PDF is password-protected and cannot be indexed: {file_path}"
            ) from error

        if not decryption_result:
            raise EncryptedPdfError(
                f"PDF is password-protected and cannot be indexed: {file_path}"
            )

    try:
        page_count = len(reader.pages)
    except Exception as error:
        raise PdfExtractionError(f"Could not read PDF pages: {file_path}") from error

    page_blocks: list[str] = []

    for page_index in range(page_count):
        page_number = page_index + 1

        try:
            page = reader.pages[page_index]
        except Exception as error:
            raise PdfExtractionError(
                f"Could not read PDF page {page_number}: {file_path}"
            ) from error

        try:
            extracted = page.extract_text()
        except Exception as error:
            raise PdfExtractionError(
                f"Could not extract text from PDF page {page_number}: {file_path}"
            ) from error

        page_text = extracted.strip() if extracted else ""
        if not page_text:
            continue

        page_blocks.append(f"--- PDF PAGE {page_number} ---\n\n{page_text}")

    if not page_blocks:
        raise NoExtractablePdfTextError(
            "PDF contains no extractable text and may be scanned. "
            f"Run OCR before indexing it: {file_path}"
        )

    return "\n\n".join(page_blocks)


def load_document(path: str | Path) -> str:
    """Load a supported source document based on its filename extension."""
    if Path(path).suffix.casefold() == ".pdf":
        return load_pdf_file(path)

    return load_text_file(path)
