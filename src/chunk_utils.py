"""Chunk source files with Chonkie's syntax-aware chunker."""

from functools import lru_cache
from pathlib import Path
from typing import List, Literal

from chonkie import CodeChunker
from pydantic import BaseModel, ConfigDict, model_validator

DEFAULT_MAX_CHUNK_SIZE = 2000
DEFAULT_CHUNK_OVERLAP = 500

ChunkKind = Literal["python", "markdown", "text"]


class Chunk(BaseModel):
    """A source-file slice with raw character offsets."""

    model_config = ConfigDict(frozen=True)

    file_path: str
    first_character_index: int
    last_character_index: int
    text: str
    chunk_type: ChunkKind = "text"

    @model_validator(mode="after")
    def _validate_span(self) -> "Chunk":
        if self.first_character_index < 0:
            raise ValueError("first_character_index must be non-negative.")
        if self.last_character_index <= self.first_character_index:
            raise ValueError(
                "last_character_index must be greater than "
                "first_character_index."
            )
        if len(self.text) != self.last_character_index - self.first_character_index:
            raise ValueError("Chunk text length must match character span.")
        return self


@lru_cache(maxsize=8)
def _get_chunker(language: str, chunk_size: int, overlap: int) -> CodeChunker:
    return CodeChunker(
        language=language,
        tokenizer="character",
        chunk_size=chunk_size,
        chunk_overlap=overlap,
    )


class ChunkUtils:
    """Dispatch files to Chonkie's language-aware code chunker."""

    def chunk_file(
        self,
        file_path: str,
        raw_text: str,
        max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
        overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> List[Chunk]:
        if max_chunk_size <= 0:
            raise ValueError("max_chunk_size must be above zero.")
        if not raw_text or not raw_text.strip():
            return []

        suffix = Path(file_path).suffix.lower()
        if suffix in {".py", ".pyi"}:
            language = "python"
            chunk_type: ChunkKind = "python"
        elif suffix in {".md", ".mdx", ".markdown"}:
            language = "markdown"
            chunk_type: ChunkKind = "markdown"
        else:
            language = "markdown"
            chunk_type: ChunkKind = "text"

        if overlap < 0:
            safe_overlap = max_chunk_size // 2
        elif overlap >= max_chunk_size:
            safe_overlap = max_chunk_size // 2
        else:
            safe_overlap = overlap

        chonkie_chunks = _get_chunker(
            language,
            max_chunk_size,
            safe_overlap, 
        ).chunk(raw_text)

        return [
            Chunk(
                file_path=file_path,
                first_character_index=chunk.start_index,
                last_character_index=chunk.end_index,
                text=chunk.text,
                chunk_type=chunk_type,
            )
            for chunk in chonkie_chunks
            if chunk.text.strip()
        ]
