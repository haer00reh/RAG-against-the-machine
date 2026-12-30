"""Document chunking strategies for Python source files and Markdown/text."""

import ast
import re
from pathlib import Path
from typing import Any, List, Literal, Optional, Sequence, Tuple


from pydantic import BaseModel, ConfigDict, model_validator

DEFAULT_MAX_CHUNK_SIZE = 2000
DEFAULT_CHUNK_OVERLAP = 200
_HEADING_RE = re.compile(r"^#{1,6}[ \t]+\S")
_FENCE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})")
_NEWLINE_RE = re.compile(r"\r\n|\n|\r")

ChunkKind = Literal["python", "markdown", "text"]


class Chunk(BaseModel):
    """A verbatim slice of a source file with raw character offsets.

    Attributes:
        file_path: Project-relative path matching the ingested corpus.
        first_character_index: Inclusive 0-based start index in the raw file.
        last_character_index: Exclusive 0-based end index in the raw file.
        text: Exact substring ``raw_text[first:last]``.
        chunk_type: Strategy label used to produce this chunk.
    """

    model_config = ConfigDict(frozen=True)

    file_path: str
    first_character_index: int
    last_character_index: int
    text: str
    chunk_type: ChunkKind = "text"


    @model_validator(mode="after")
    def _validate_span(self) -> "Chunk":
        """Ensure offsets are ordered and match the stored text length."""
        if self.first_character_index < 0:
            raise ValueError("first_character_index must be non-negative.")
        if self.last_character_index <= self.first_character_index:
            raise ValueError(
                "last_character_index must be greater than "
                "first_character_index."
            )
        expected_len = self.last_character_index - self.first_character_index
        if len(self.text) != expected_len:
            raise ValueError("Chunk text length must match character span.")
        return self


class ChunkUtils(BaseModel):
    """Utility methods for chunking operations."""


    def _validate_params(self, max_chunk_size: int, overlap: int) -> int:
        """Validate chunk size and clamp overlap to a safe range.

        Args:
            max_chunk_size: Maximum allowed chunk length in characters.
            overlap: Desired character overlap when splitting oversized units.

        Returns:
            Safe overlap value strictly smaller than ``max_chunk_size``.

        Raises:
            ValueError: If ``max_chunk_size`` is not positive.
        """
        if max_chunk_size <= 0:
            raise ValueError("max_chunk_size must be above zero.")
        if overlap <= 0 or max_chunk_size <= 1:
            return 0
        return min(overlap, max_chunk_size // 2)


    def _line_spans(self, text: str) -> List[Tuple[int, int]]:
        """Compute (start, end) character offsets for each line.

        Matches only ``\r\n``, ``\n``, and ``\r`` so line numbers align with
        Python's ``ast`` parser even if form-feeds or Unicode separators appear.

        Args:
            text: Unmodified file content.

        Returns:
            List of ``(start, end)`` pairs covering the entire string.
        """
        if not text:
            return []
        spans: List[Tuple[int, int]] = []
        pos = 0
        for match in _NEWLINE_RE.finditer(text):
            end = match.end()
            spans.append((pos, end))
            pos = end
        if pos < len(text):
            spans.append((pos, len(text)))
        return spans


    def _trim_span(
        self,
        raw_text: str,
        start: int,
        end: int,
        trim_leading_spaces: bool = False,
    ) -> Optional[Tuple[int, int]]:
        """Shrink outer blank lines/trailing whitespace without altering text.

        Args:
            raw_text: Unmodified file content.
            start: Candidate inclusive start offset.
            end: Candidate exclusive end offset.
            trim_leading_spaces: When True, trim all leading whitespace; when
                False, trim only leading blank lines to preserve code indentation.

        Returns:
            Trimmed ``(start, end)`` pair, or ``None`` if the slice is blank.
        """
        start = max(0, start)
        end = min(len(raw_text), end)
        if start >= end:
            return None
        if not raw_text[start:end].strip():
            return None

        while end > start and raw_text[end - 1].isspace():
            end -= 1

        if trim_leading_spaces:
            while start < end and raw_text[start].isspace():
                start += 1
        else:
            while start < end:
                nl_match = _NEWLINE_RE.search(raw_text, start, end)
                if nl_match is None:
                    break
                line_head = raw_text[start:nl_match.start()]
                if line_head and not line_head.isspace():
                    break
                start = nl_match.end()

        if start >= end or not raw_text[start:end].strip():
            return None
        return (start, end)


    def _make_chunk(
        self,
        file_path: str,
        raw_text: str,
        start: int,
        end: int,
        max_chunk_size: int,
        chunk_type: ChunkKind,
        trim_leading_spaces: bool = False,
    ) -> Optional[Chunk]:
        """Build a validated Chunk from raw offsets, returning None if blank.

        Args:
            file_path: Corpus-relative path to the source file.
            raw_text: Unmodified file content.
            start: Inclusive start offset.
            end: Exclusive end offset.
            max_chunk_size: Hard upper bound for chunk length.
            chunk_type: Label identifying the chunking strategy.
            trim_leading_spaces: Whether to strip leading spaces on the first line.

        Returns:
            A ``Chunk`` instance guaranteed to stay within ``max_chunk_size``,
            or ``None`` if the span contains only whitespace.

        Raises:
            RuntimeError: If a chunk would exceed ``max_chunk_size``.
        """
        trimmed = self._trim_span(
            raw_text,
            start,
            end,
            trim_leading_spaces=trim_leading_spaces,
        )
        if trimmed is None:
            return None
        s_idx, e_idx = trimmed
        if e_idx - s_idx > max_chunk_size:
            raise RuntimeError(
                f"Chunk span ({e_idx - s_idx}) exceeds "
                f"max_chunk_size ({max_chunk_size}) in {file_path}."
            )
        return Chunk(
            file_path=file_path,
            first_character_index=s_idx,
            last_character_index=e_idx,
            text=raw_text[s_idx:e_idx],
            chunk_type=chunk_type,
        )


    def _split_long_span(
        self,
        raw_text: str,
        start: int,
        end: int,
        max_chunk_size: int,
        overlap: int,
    ) -> List[Tuple[int, int]]:
        """Split an oversized span along line boundaries, then hard windows.

        Args:
            raw_text: Unmodified file content.
            start: Inclusive start offset of the oversized span.
            end: Exclusive end offset of the oversized span.
            max_chunk_size: Maximum character length per output span.
            overlap: Safe overlap between adjacent spans (``< max_chunk_size``).

        Returns:
            Ordered list of ``(start, end)`` spans, each ``<= max_chunk_size``.
        """
        units: List[Tuple[int, int]] = []
        pos = start
        while pos < end:
            nl_match = _NEWLINE_RE.search(raw_text, pos, end)
            line_end = nl_match.end() if nl_match is not None else end
            if line_end - pos <= max_chunk_size:
                units.append((pos, line_end))
            else:
                step = max(1, max_chunk_size - overlap)
                win = pos
                while win < line_end:
                    win_end = min(line_end, win + max_chunk_size)
                    units.append((win, win_end))
                    if win_end == line_end:
                        break
                    win += step
            pos = line_end

        return self._pack_with_overlap(units, max_chunk_size, overlap)



    def _pack_with_overlap(
        self,
        units: Sequence[Tuple[int, int]],
        max_chunk_size: int,
        overlap: int,
    ) -> List[Tuple[int, int]]:
        """Group contiguous spans into chunks up to ``max_chunk_size``.

        When a chunk overflows, the next chunk rewinds over trailing units that
        fit within ``overlap`` characters to preserve boundary context.

        Args:
            units: Ordered, contiguous ``(start, end)`` spans each
                ``<= max_chunk_size``.
            max_chunk_size: Maximum character length per packed span.
            overlap: Target character overlap across split boundaries.

        Returns:
            Packed list of ``(start, end)`` spans.
        """
        if not units:
            return []

        spans: List[Tuple[int, int]] = []
        idx = 0
        total = len(units)
        while idx < total:
            chunk_start = units[idx][0]
            chunk_end = units[idx][1]
            end_idx = idx
            while (
                end_idx + 1 < total
                and units[end_idx + 1][1] - chunk_start <= max_chunk_size
            ):
                end_idx += 1
                chunk_end = units[end_idx][1]

            spans.append((chunk_start, chunk_end))
            if end_idx + 1 >= total:
                break

            if overlap > 0:
                next_idx = end_idx + 1
                rewind = end_idx
                while (
                    rewind > idx
                    and chunk_end - units[rewind][0] <= overlap
                    and units[end_idx + 1][1] - units[rewind][0] <= max_chunk_size
                ):
                    next_idx = rewind
                    rewind -= 1
                idx = next_idx
            else:
                idx = end_idx + 1

        return spans

    def _pack_spans(
        self,
        units: Sequence[Tuple[int, int]],
        raw_text: str,
        max_chunk_size: int,
        overlap: int,
    ) -> List[Tuple[int, int]]:
        """Pack structural spans up to ``max_chunk_size``, splitting huge ones.

        Args:
            units: Ordered structural ``(start, end)`` spans.
            raw_text: Unmodified file content.
            max_chunk_size: Maximum character length per chunk.
            overlap: Safe overlap used only when splitting oversized units.

        Returns:
            List of ``(start, end)`` spans, each ``<= max_chunk_size``.
        """
        packed: List[Tuple[int, int]] = []
        cur_start: Optional[int] = None
        cur_end: Optional[int] = None

        for u_start, u_end in units:
            if u_start >= u_end:
                continue
            if u_end - u_start > max_chunk_size:
                if cur_start is not None and cur_end is not None:
                    packed.append((cur_start, cur_end))
                    cur_start = None
                    cur_end = None
                packed.extend(
                    self._split_long_span(
                        raw_text,
                        u_start,
                        u_end,
                        max_chunk_size,
                        overlap,
                    )
                )
                continue

            if cur_start is None or cur_end is None:
                cur_start = u_start
                cur_end = u_end
            elif u_end - cur_start <= max_chunk_size:
                cur_end = u_end
            else:
                packed.append((cur_start, cur_end))
                cur_start = u_start
                cur_end = u_end

        if cur_start is not None and cur_end is not None:
            packed.append((cur_start, cur_end))

        return packed


    def _node_line_range(self, node: ast.stmt) -> Tuple[int, int]:
        """Return 1-based inclusive (start_line, end_line) including decorators.

        Args:
            node: AST statement node.

        Returns:
            Tuple of ``(start_line, end_line)``.
        """
        start_line = node.lineno
        if isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
        ):
            if node.decorator_list:
                start_line = min(
                    start_line,
                    min(d.lineno for d in node.decorator_list),
                )
        end_line = node.end_lineno if node.end_lineno is not None else node.lineno
        return (start_line, max(start_line, end_line))


    def chunk_file(
        self,
        file_path: str,
        raw_text: str,
        max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
        overlap: int = DEFAULT_CHUNK_OVERLAP,
        chunk_python: callable = None,
        chunk_markdown: callable = None
    ) -> List[Chunk]:
        """Dispatch a file to the appropriate chunking strategy by extension.

        Args:
            file_path: Project-relative path matching the ingested corpus.
            raw_text: Unmodified file contents.
            max_chunk_size: Maximum allowed chunk length in characters.
            overlap: Character overlap used when splitting oversized units.

        Returns:
            Ordered list of validated ``Chunk`` objects.
        """
        suffix = Path(file_path).suffix.lower()
        if suffix in {".py", ".pyi"}:
            return chunk_python(
                file_path,
                raw_text,
                max_chunk_size,
                overlap
            )
        if suffix in {".md", ".mdx", ".markdown"}:
            return chunk_markdown(
                file_path,
                raw_text,
                max_chunk_size,
                overlap,
                chunk_type="markdown",
            )
        return chunk_markdown(
            file_path,
            raw_text,
            max_chunk_size,
            overlap,
            chunk_type="text",
        )
