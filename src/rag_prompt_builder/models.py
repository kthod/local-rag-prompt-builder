from dataclasses import dataclass

@dataclass(frozen=True, slots=True)
class Chunk:
    """A source-text segment ready to be embedded and stored."""

    chunk_id: str
    text: str
    source_path: str
    source_filename: str
    chunk_number: int
    start_char: int
    end_char: int


@dataclass(frozen=True, slots=True)
class RetrievedPassage:
    """A stored chunk returned by semantic retrieval."""

    chunk_id: str
    text: str
    source_path: str
    source_filename: str
    chunk_number: int
    start_char: int
    end_char: int
    distance: float