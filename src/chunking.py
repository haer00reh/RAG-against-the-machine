"""Document chunking strategies for Python source files and Markdown/text."""

import ast
import re
from pathlib import Path
from typing import List, Literal, Optional, Sequence, Tuple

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


def _validate_params(max_chunk_size: int, overlap: int) -> int:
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
        raise ValueError("max_chunk_size must be a positive integer.")
    if overlap <= 0 or max_chunk_size <= 1:
        return 0
    return min(overlap, max_chunk_size // 2)


def _line_spans(text: str) -> List[Tuple[int, int]]:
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
    trimmed = _trim_span(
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


def _pack_with_overlap(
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


def _split_long_span(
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

    return _pack_with_overlap(units, max_chunk_size, overlap)


def _pack_spans(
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
                _split_long_span(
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


def _node_line_range(node: ast.stmt) -> Tuple[int, int]:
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


def _collect_python_units(
    stmts: Sequence[ast.stmt],
    raw_text: str,
    line_spans: Sequence[Tuple[int, int]],
    region_start: int,
    region_end: int,
    max_chunk_size: int,
) -> List[Tuple[int, int]]:
    """Collect structural spans from a sequence of Python AST statements.

    Preserves inter-statement gaps (such as comments) and recursively splits
    oversized classes into header plus method/body spans.

    Args:
        stmts: Ordered AST statements covering ``[region_start, region_end]``.
        raw_text: Unmodified file content.
        line_spans: Precomputed ``(start, end)`` offset for each file line.
        region_start: Inclusive character start of this block.
        region_end: Exclusive character end of this block.
        max_chunk_size: Maximum desired unit size before splitting classes.

    Returns:
        Ordered list of ``(start, end)`` spans covering the region.
    """
    units: List[Tuple[int, int]] = []
    cursor = region_start
    max_line = len(line_spans)

    for stmt in stmts:
        start_line, end_line = _node_line_range(stmt)
        if start_line < 1 or start_line > max_line:
            continue
        end_line = min(end_line, max_line)
        s_off = max(cursor, line_spans[start_line - 1][0])
        e_off = min(region_end, line_spans[end_line - 1][1])
        if s_off > cursor and raw_text[cursor:s_off].strip():
            units.append((cursor, s_off))
        if e_off <= s_off:
            continue

        if (
            isinstance(stmt, ast.ClassDef)
            and e_off - s_off > max_chunk_size
            and stmt.body
        ):
            first_child_line, _ = _node_line_range(stmt.body[0])
            header_end = line_spans[first_child_line - 1][0]
            if header_end > s_off and raw_text[s_off:header_end].strip():
                units.append((s_off, header_end))
            child_start = max(s_off, header_end)
            units.extend(
                _collect_python_units(
                    stmt.body,
                    raw_text,
                    line_spans,
                    child_start,
                    e_off,
                    max_chunk_size,
                )
            )
        else:
            units.append((s_off, e_off))

        cursor = e_off

    if cursor < region_end and raw_text[cursor:region_end].strip():
        units.append((cursor, region_end))

    return units


def chunk_python(
    file_path: str,
    raw_text: str,
    max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Chunk]:
    """Chunk a Python source file along AST class/function boundaries.

    Falls back to line-based splitting if the file cannot be parsed.

    Args:
        file_path: Project-relative path matching the ingested corpus.
        raw_text: Unmodified contents of the Python file.
        max_chunk_size: Maximum allowed chunk length in characters.
        overlap: Character overlap used when splitting oversized units.

    Returns:
        Ordered list of validated ``Chunk`` objects.
    """
    safe_overlap = _validate_params(max_chunk_size, overlap)
    if not raw_text or not raw_text.strip():
        return []

    line_spans = _line_spans(raw_text)
    try:
        tree = ast.parse(raw_text)
    except (SyntaxError, ValueError, RecursionError):
        raw_spans = _split_long_span(
            raw_text,
            0,
            len(raw_text),
            max_chunk_size,
            safe_overlap,
        )
    else:
        units = _collect_python_units(
            tree.body,
            raw_text,
            line_spans,
            0,
            len(raw_text),
            max_chunk_size,
        )
        raw_spans = _pack_spans(
            units,
            raw_text,
            max_chunk_size,
            safe_overlap,
        )

    chunks: List[Chunk] = []
    for s_idx, e_idx in raw_spans:
        chunk = _make_chunk(
            file_path,
            raw_text,
            s_idx,
            e_idx,
            max_chunk_size,
            chunk_type="python",
            trim_leading_spaces=False,
        )
        if chunk is not None:
            chunks.append(chunk)
    return chunks


def _update_fence_state(
    line: str,
    in_fence: bool,
    fence_char: str,
    fence_len: int,
) -> Tuple[bool, bool, str, int]:
    """Track Markdown fenced code block boundaries (backticks or tildes).

    Args:
        line: Current raw line text.
        in_fence: Whether the parser is currently inside a code fence.
        fence_char: Character opening the active fence (``"`"`` or ``"~"``).
        fence_len: Number of repeated fence characters used to open it.

    Returns:
        Tuple ``(is_fence_line, new_in_fence, new_fence_char, new_fence_len)``.
    """
    match = _FENCE_RE.match(line)
    if match is None:
        return (False, in_fence, fence_char, fence_len)

    marker = match.group(1)
    if not in_fence:
        return (True, True, marker[0], len(marker))
    if marker[0] == fence_char and len(marker) >= fence_len:
        return (True, False, "", 0)
    return (True, in_fence, fence_char, fence_len)


def _split_markdown_sections(
    raw_text: str,
    line_spans: Sequence[Tuple[int, int]],
) -> List[Tuple[int, int]]:
    """Split Markdown text into sections at ATX headings outside code fences.

    Args:
        raw_text: Unmodified Markdown content.
        line_spans: Precomputed ``(start, end)`` offset for each line.

    Returns:
        Ordered list of section ``(start, end)`` spans.
    """
    sections: List[Tuple[int, int]] = []
    section_start = 0
    in_fence = False
    fence_char = ""
    fence_len = 0

    for l_start, l_end in line_spans:
        line = raw_text[l_start:l_end]
        is_fence, in_fence, fence_char, fence_len = _update_fence_state(
            line,
            in_fence,
            fence_char,
            fence_len,
        )
        if is_fence:
            continue

        if (
            not in_fence
            and _HEADING_RE.match(line)
            and l_start > section_start
        ):
            sections.append((section_start, l_start))
            section_start = l_start

    if section_start < len(raw_text):
        sections.append((section_start, len(raw_text)))
    return sections


def _split_markdown_paragraphs(
    raw_text: str,
    start: int,
    end: int,
) -> List[Tuple[int, int]]:
    """Split a Markdown section on blank lines outside fenced code blocks.

    Args:
        raw_text: Unmodified Markdown content.
        start: Inclusive section start offset.
        end: Exclusive section end offset.

    Returns:
        Ordered list of paragraph/block ``(start, end)`` spans.
    """
    sub_spans = _line_spans(raw_text[start:end])
    blocks: List[Tuple[int, int]] = []
    block_start = start
    in_fence = False
    fence_char = ""
    fence_len = 0

    for rel_start, rel_end in sub_spans:
        l_start = start + rel_start
        l_end = start + rel_end
        line = raw_text[l_start:l_end]
        is_fence, in_fence, fence_char, fence_len = _update_fence_state(
            line,
            in_fence,
            fence_char,
            fence_len,
        )
        if is_fence:
            continue

        if not in_fence and not line.strip() and l_end > block_start:
            blocks.append((block_start, l_end))
            block_start = l_end

    if block_start < end:
        blocks.append((block_start, end))
    return blocks


def chunk_markdown(
    file_path: str,
    raw_text: str,
    max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    chunk_type: ChunkKind = "markdown",
) -> List[Chunk]:
    """Chunk Markdown or plain-text documents along headings and paragraphs.

    Respects fenced code blocks so ``#`` comments or blank lines inside fences
    do not trigger premature splits.

    Args:
        file_path: Project-relative path matching the ingested corpus.
        raw_text: Unmodified document content.
        max_chunk_size: Maximum allowed chunk length in characters.
        overlap: Character overlap used when splitting oversized sections.
        chunk_type: Label attached to produced chunks.

    Returns:
        Ordered list of validated ``Chunk`` objects.
    """
    safe_overlap = _validate_params(max_chunk_size, overlap)
    if not raw_text or not raw_text.strip():
        return []

    line_spans = _line_spans(raw_text)
    sections = _split_markdown_sections(raw_text, line_spans)

    units: List[Tuple[int, int]] = []
    for sec_start, sec_end in sections:
        if sec_end - sec_start <= max_chunk_size:
            units.append((sec_start, sec_end))
        else:
            blocks = _split_markdown_paragraphs(raw_text, sec_start, sec_end)
            for blk_start, blk_end in blocks:
                if blk_end - blk_start <= max_chunk_size:
                    units.append((blk_start, blk_end))
                else:
                    units.extend(
                        _split_long_span(
                            raw_text,
                            blk_start,
                            blk_end,
                            max_chunk_size,
                            safe_overlap,
                        )
                    )

    raw_spans = _pack_spans(
        units,
        raw_text,
        max_chunk_size,
        safe_overlap,
    )
    chunks: List[Chunk] = []
    for s_idx, e_idx in raw_spans:
        chunk = _make_chunk(
            file_path,
            raw_text,
            s_idx,
            e_idx,
            max_chunk_size,
            chunk_type=chunk_type,
            trim_leading_spaces=True,
        )
        if chunk is not None:
            chunks.append(chunk)
    return chunks


def chunk_file(
    file_path: str,
    raw_text: str,
    max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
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
        return chunk_python(file_path, raw_text, max_chunk_size, overlap)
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