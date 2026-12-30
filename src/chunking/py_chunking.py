
import ast

from .chunk_utils import DEFAULT_CHUNK_OVERLAP, DEFAULT_MAX_CHUNK_SIZE, Chunk, ChunkUtils
from typing import List, Sequence, Tuple



class PyChunking(ChunkUtils):

    def _collect_python_units(
        self,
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
            start_line, end_line = self._node_line_range(stmt)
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
                first_child_line, _ = self._node_line_range(stmt.body[0])
                header_end = line_spans[first_child_line - 1][0]
                if header_end > s_off and raw_text[s_off:header_end].strip():
                    units.append((s_off, header_end))
                child_start = max(s_off, header_end)
                units.extend(
                    self._collect_python_units(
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
        self,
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
        safe_overlap = self._validate_params(max_chunk_size, overlap)
        if not raw_text or not raw_text.strip():
            return []

        line_spans = self._line_spans(raw_text)
        try:
            tree = ast.parse(raw_text)
        except (SyntaxError, ValueError, RecursionError):
            raw_spans = self._split_long_span(
                raw_text,
                0,
                len(raw_text),
                max_chunk_size,
                safe_overlap,
            )
        else:
            units = self._collect_python_units(
                tree.body,
                raw_text,
                line_spans,
                0,
                len(raw_text),
                max_chunk_size,
            )
            raw_spans = self._pack_spans(
                units,
                raw_text,
                max_chunk_size,
                safe_overlap,
            )

        chunks: List[Chunk] = []
        for s_idx, e_idx in raw_spans:
            chunk = self._make_chunk(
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

