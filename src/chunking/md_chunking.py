from .chunk_utils import _HEADING_RE, DEFAULT_CHUNK_OVERLAP, _FENCE_RE, DEFAULT_MAX_CHUNK_SIZE, Chunk, ChunkUtils, ChunkKind
from typing import List, Sequence, Tuple


class MdChunking(ChunkUtils):
    """Chunk Markdown or plain-text documents along headings and paragraphs.

    Respects fenced code blocks so ``#`` comments or blank lines inside fences
    do not trigger premature splits.
    """

    def _update_fence_state(
        self,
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
        self,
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
            is_fence, in_fence, fence_char, fence_len = self._update_fence_state(
                line,
                in_fence,
                fence_char,
                fence_len,
            )
            if is_fence:
                continue

            if (
                _HEADING_RE.match(line)
                and l_start > section_start
            ):
                sections.append((section_start, l_start))
                section_start = l_start

        if section_start < len(raw_text):
            sections.append((section_start, len(raw_text)))
        return sections


    def chunk_markdown(
        self,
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
        safe_overlap = self._validate_params(max_chunk_size, overlap)
        if not raw_text or not raw_text.strip():
            return []

        line_spans = self._line_spans(raw_text)
        sections = self._split_markdown_sections(raw_text, line_spans)

        units: List[Tuple[int, int]] = []
        for sec_start, sec_end in sections:
            if sec_end - sec_start <= max_chunk_size:
                units.append((sec_start, sec_end))
            else:
                blocks = self._split_markdown_paragraphs(raw_text, sec_start, sec_end)
                for blk_start, blk_end in blocks:
                    if blk_end - blk_start <= max_chunk_size:
                        units.append((blk_start, blk_end))
                    else:
                        units.extend(
                            self._split_long_span(
                                raw_text,
                                blk_start,
                                blk_end,
                                max_chunk_size,
                                safe_overlap,
                            )
                        )

        raw_spans = self._pack_spans(
            self,
            units,
            raw_text,
            max_chunk_size,
            safe_overlap,
        )
        chunks: List[Chunk] = []
        for s_idx, e_idx in raw_spans:
            chunk = self._make_chunk(
                self,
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


    def _split_markdown_paragraphs(
        self,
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
        sub_spans = self._line_spans(raw_text[start:end])
        blocks: List[Tuple[int, int]] = []
        block_start = start
        in_fence = False
        fence_char = ""
        fence_len = 0

        for rel_start, rel_end in sub_spans:
            l_start = start + rel_start
            l_end = start + rel_end
            line = raw_text[l_start:l_end]
            is_fence, in_fence, fence_char, fence_len = self._update_fence_state(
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
