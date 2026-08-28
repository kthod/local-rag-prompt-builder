"""Tests for command-line dispatch without loading Chroma or an embedding model."""

from pathlib import Path

from rag_prompt_builder.cli import main


class FakePipeline:
    def __init__(self) -> None:
        self.indexed_paths: list[Path] = []
        self.questions: list[str] = []

    def index_file(self, source_path: Path) -> int:
        self.indexed_paths.append(source_path)
        return 7

    def status(self) -> int:
        return 23

    def build_prompt_for_question(self, question: str) -> str:
        self.questions.append(question)
        return f"FULL PROMPT FOR: {question}"


def test_index_calls_pipeline_and_reports_chunk_count(
    tmp_path: Path,
    capsys,
) -> None:
    source = tmp_path / "report.txt"
    pipeline = FakePipeline()

    main(["index", str(source)], pipeline_factory=lambda: pipeline)  # type: ignore[arg-type]

    assert pipeline.indexed_paths == [source]
    assert capsys.readouterr().out == f"Indexed 7 chunks from {source}\n"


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
