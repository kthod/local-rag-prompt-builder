"""Load source documents without applying chunking transformations."""

from pathlib import Path


def load_text_file(path: str | Path) -> str:
    """Read one UTF-8 text file while preserving its original line endings."""
    file_path = Path(path)

    if not file_path.exists():
        raise FileNotFoundError(f"File does not exist: {file_path}")

    if not file_path.is_file():
        raise IsADirectoryError(f"Path is not a file: {file_path}")

    with file_path.open(
        mode="r",
        encoding="utf-8-sig",
        errors="strict",
        newline="",
    ) as file:
        return file.read()
