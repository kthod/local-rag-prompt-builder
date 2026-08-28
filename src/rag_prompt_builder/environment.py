"""Checkpoint 1: report whether the local runtime is ready."""

import platform
from importlib.metadata import version


def build_environment_report() -> str:
    """Return a four-line report for Python, Chroma, storage, and cloud use."""
    try:
        import chromadb
    except ImportError as exc:
        raise RuntimeError(
            "ChromaDB is not installed. Install it with: pip install chromadb"
        ) from exc

    if not hasattr(chromadb, "PersistentClient"):
        raise RuntimeError(
            "The installed chromadb version does not expose PersistentClient."
        )

    return "\n".join(
        [
            f"Python: {platform.python_version()}",
            f"Chroma: {version('chromadb')}",
            "Storage: local PersistentClient",
            "Cloud account required: no",
        ]
    )
