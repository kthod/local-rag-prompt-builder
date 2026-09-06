"""Tests for command-line dispatch without loading Chroma or an embedding model."""

from pathlib import Path

import pytest

from rag_prompt_builder.cli import build_parser, main
from rag_prompt_builder.loading import NoExtractablePdfTextError
from rag_prompt_builder.models import RetrievedPassage


class FakePipeline:
    def __init__(self) -> None:
        self.indexed_paths: list[Path] = []
        self.questions: list[str] = []
        self.sources: list[str | None] = []

    def index_file(self, source_path: Path) -> int:
        self.indexed_paths.append(source_path)
        return 7

    def status(self) -> int:
        return 23

    def build_prompt_for_question(
        self,
        question: str,
        source_filename: str | None = None,
    ) -> str:
        self.questions.append(question)
        self.sources.append(source_filename)
        return f"FULL PROMPT FOR: {question}"

    def build_prompt_with_passages(
        self,
        question: str,
        source_filename: str | None = None,
    ) -> tuple[str, list[RetrievedPassage]]:
        self.questions.append(question)
        self.sources.append(source_filename)
        passage = RetrievedPassage(
            "id",
            "Evidence",
            "/documents/report.txt",
            "report.txt",
            2,
            100,
            108,
            0.125,
        )
        return f"FULL PROMPT FOR: {question}", [passage]


def test_index_calls_pipeline_and_reports_chunk_count(
    tmp_path: Path,
    capsys,
) -> None:
    source = tmp_path / "report.txt"
    pipeline = FakePipeline()

    main(["index", str(source)], pipeline_factory=lambda: pipeline)  # type: ignore[arg-type]

    assert pipeline.indexed_paths == [source]
    assert capsys.readouterr().out == f"Indexed 7 chunks from {source}\n"


def test_index_help_mentions_searchable_pdf() -> None:
    assert "searchable PDF" in build_parser().format_help()


def test_status_reports_stored_chunk_count(capsys) -> None:
    pipeline = FakePipeline()

    main(["status"], pipeline_factory=lambda: pipeline)  # type: ignore[arg-type]

    assert capsys.readouterr().out == "Indexed chunks: 23\n"


def test_ask_always_prints_the_complete_prompt(capsys) -> None:
    pipeline = FakePipeline()

    main(
        ["ask", "Why was it cancelled?"],
        pipeline_factory=lambda: pipeline,  # type: ignore[arg-type]
    )

    assert pipeline.questions == ["Why was it cancelled?"]
    assert pipeline.sources == [None]
    assert capsys.readouterr().out == "FULL PROMPT FOR: Why was it cancelled?\n"


def test_ask_can_also_save_the_complete_prompt(
    tmp_path: Path,
    capsys,
) -> None:
    output = tmp_path / "generated_prompt.txt"
    pipeline = FakePipeline()

    main(
        ["ask", "Τι συνέβη;", "--output", str(output)],
        pipeline_factory=lambda: pipeline,  # type: ignore[arg-type]
    )

    expected = "FULL PROMPT FOR: Τι συνέβη;"
    assert capsys.readouterr().out == f"{expected}\n"
    assert output.read_text(encoding="utf-8") == expected


def test_ask_can_filter_source_and_show_retrieval_on_stderr(capsys) -> None:
    pipeline = FakePipeline()

    main(
        [
            "ask",
            "What happened?",
            "--source",
            "report.txt",
            "--show-retrieval",
        ],
        pipeline_factory=lambda: pipeline,  # type: ignore[arg-type]
    )

    captured = capsys.readouterr()
    assert pipeline.sources == ["report.txt"]
    assert captured.out == "FULL PROMPT FOR: What happened?\n"
    assert "report.txt chunk=2 vector_distance=0.1250" in captured.err


def test_pdf_extraction_error_is_reported_without_a_traceback(
    tmp_path: Path,
    capsys,
) -> None:
    class FailingPipeline(FakePipeline):
        def index_file(self, source_path: Path) -> int:
            raise NoExtractablePdfTextError("Run OCR before indexing this PDF")

    with pytest.raises(SystemExit) as raised:
        main(
            ["index", str(tmp_path / "scan.pdf")],
            pipeline_factory=FailingPipeline,  # type: ignore[arg-type]
        )

    assert raised.value.code == 2
    captured = capsys.readouterr()
    assert "Run OCR before indexing this PDF" in captured.err
    assert "Traceback" not in captured.err
