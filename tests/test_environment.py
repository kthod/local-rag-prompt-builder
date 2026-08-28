"""Focused test for the first workshop exercise."""

import platform
from importlib.metadata import version

from rag_prompt_builder.environment import build_environment_report


def test_environment_report_describes_local_setup() -> None:
    assert build_environment_report().splitlines() == [
        f"Python: {platform.python_version()}",
        f"Chroma: {version('chromadb')}",
        "Storage: local PersistentClient",
        "Cloud account required: no",
    ]
