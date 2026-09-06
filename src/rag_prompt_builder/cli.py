"""Command-line interaction for indexing, status, and prompt generation."""

from argparse import ArgumentParser, Namespace
from collections.abc import Callable, Sequence
from pathlib import Path
import sys

from rag_prompt_builder.config import AppConfig
from rag_prompt_builder.embeddings import BgeM3Embedder
from rag_prompt_builder.loading import PdfExtractionError
from rag_prompt_builder.pipeline import RagPipeline
from rag_prompt_builder.storage import ChromaStore


PipelineFactory = Callable[[], RagPipeline]


def build_parser() -> ArgumentParser:
    """Create the command hierarchy and its argument definitions."""
    parser = ArgumentParser(
        prog="rag-prompt-builder",
        description="Build grounded prompts from locally indexed documents.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    index_help = "Index one UTF-8 text or searchable PDF file."
    index_parser = commands.add_parser(
        "index",
        help=index_help,
        description=index_help,
    )
    index_parser.add_argument(
        "path",
        type=Path,
        help="Path to the text or PDF source file.",
    )

    commands.add_parser("status", help="Show the number of indexed chunks.")

    ask_parser = commands.add_parser("ask", help="Build a prompt for one question.")
    ask_parser.add_argument("question")
    ask_parser.add_argument("-o", "--output", type=Path)
    ask_parser.add_argument(
        "--source",
        help="Restrict retrieval to one indexed source filename.",
    )
    ask_parser.add_argument(
        "--show-retrieval",
        action="store_true",
        help="Print selected source chunks and vector distances to stderr.",
    )

    return parser


def create_default_pipeline() -> RagPipeline:
    """Construct the real local components used by command-line runs."""
    config = AppConfig()
    embedder = BgeM3Embedder()
    store = ChromaStore(
        config.database_path,
        config.collection_name,
        embedder.model_id,
    )
    return RagPipeline(config, embedder, store)


def run_command(args: Namespace, pipeline: RagPipeline) -> None:
    """Execute one parsed command and present its result to the user."""
    if args.command == "index":
        chunk_count = pipeline.index_file(args.path)
        print(f"Indexed {chunk_count} chunks from {args.path}")

    elif args.command == "status":
        chunk_count = pipeline.status()
        print(f"Indexed chunks: {chunk_count}")

    elif args.command == "ask":
        if args.show_retrieval:
            prompt, passages = pipeline.build_prompt_with_passages(
                args.question,
                args.source,
            )
            print("Selected passages:", file=sys.stderr)
            for rank, passage in enumerate(passages, start=1):
                print(
                    f"{rank}. {passage.source_filename} "
                    f"chunk={passage.chunk_number} "
                    f"vector_distance={passage.distance:.4f}",
                    file=sys.stderr,
                )
        else:
            prompt = pipeline.build_prompt_for_question(
                args.question,
                args.source,
            )
        print(prompt)

        if args.output is not None:
            args.output.write_text(prompt, encoding="utf-8")

    else:
        raise ValueError(f"Unknown command: {args.command}")


def main(
    argv: Sequence[str] | None = None,
    *,
    pipeline_factory: PipelineFactory = create_default_pipeline,
) -> None:
    """Parse arguments, build the local pipeline, and execute one command."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        run_command(args, pipeline_factory())
    except PdfExtractionError as error:
        parser.error(str(error))
