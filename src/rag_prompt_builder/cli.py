"""Command-line interaction for indexing, status, and prompt generation."""

from argparse import ArgumentParser, Namespace
from collections.abc import Callable, Sequence
from pathlib import Path

from rag_prompt_builder.config import AppConfig
from rag_prompt_builder.embeddings import MultilingualSentenceTransformerEmbedder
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

    index_parser = commands.add_parser("index", help="Index one UTF-8 text file.")
    index_parser.add_argument("path", type=Path)

    commands.add_parser("status", help="Show the number of indexed chunks.")

    ask_parser = commands.add_parser("ask", help="Build a prompt for one question.")
    ask_parser.add_argument("question")
    ask_parser.add_argument("-o", "--output", type=Path)

    return parser


def create_default_pipeline() -> RagPipeline:
    """Construct the real local components used by command-line runs."""
    config = AppConfig()
    embedder = MultilingualSentenceTransformerEmbedder()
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
        prompt = pipeline.build_prompt_for_question(args.question)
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
    args = build_parser().parse_args(argv)
    run_command(args, pipeline_factory())
