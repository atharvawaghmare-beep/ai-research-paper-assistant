"""Phase 26: structure-aware chunker (v2), side by side with chunking_service.

v1 (chunking_service.chunk_paper_text) cuts fixed ~1,800-char windows that only
break at the chunker's keyword headings, so a chunk can straddle two sections
and mix table rows, captions and prose. v2 cuts at the sections AND subsections
paper_structure_service detects, then at sentences (~700-1,100 chars, one
sentence of overlap), never across a (sub)section boundary, and gives tables
(with their caption), figure captions and the reference list chunks of their
own. Offsets are in the same full-text coordinates as v1 chunks and the
structure's sections (page texts joined by chunking_service's separator).

Nothing here touches v1 chunks, embeddings, FAISS vectors or offsets.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from app.services.chunking_service import _build_full_text, _pages_for_range, page_plain_text
from app.services.paper_structure_service import extract_structure_with_text

CHUNKER_VERSION = "v2"
TARGET_CHARS = 900
MAX_CHARS = 1100
MAX_TABLE_CHARS = 2000
MAX_CAPTION_CHARS = 700
MIN_CHUNK_CHARS = 200
OVERLAP_MAX_CHARS = 300

_SENTENCE_END_RE = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[A-Z0-9(\[“\"])")
# A caption needs punctuation right after its number ("Figure 3.", "Table 2:",
# "Fig. 4."), or is an IEEE "TABLE IV" line on its own — "Fig. 5 shows ..." in
# body text is not a caption.
_CAPTION_RE = re.compile(r"^\s*(?:Table|TABLE|Figure|FIGURE|Fig\.)\s*[0-9IVX]+\s*[.:](?:\s|$)|^\s*TABLE\s+[0-9IVX]+\s*$")
_TABLE_CAPTION_RE = re.compile(r"^\s*(?:Table|TABLE)\s*[0-9IVX]+")
_CAPTION_LINE_RE = re.compile(r"^\s*(?:Table|TABLE|Figure|FIGURE|Fig\.)\s*[0-9IVX]+\s*[.:]|^\s*TABLE\s+[0-9IVX]+\s*$", re.MULTILINE)
MAX_CAPTION_FIELD = 300
_NUMBER_TOKEN_RE = re.compile(r"^[-+±−~]?\d[\d.,%×x/±−-]*\*?[†‡§]?$")
_REFERENCES_RE = re.compile(r"^\s*(?:\d+\.?\s*)?(?:References|REFERENCES|Bibliography|BIBLIOGRAPHY)\s*$", re.MULTILINE)
_APPENDIX_RE = re.compile(
    r"^\s*(?:Appendix|APPENDIX|Appendices|APPENDICES|Supplementary|SUPPLEMENTARY)\b|^\s*[A-H][.]?\s+[A-Z][A-Za-z-]+(?:\s+[A-Za-z-]+){0,8}\s*$",
    re.MULTILINE,
)


@dataclass
class ChunkV2:
    chunk_index: int
    content: str
    character_start: int
    character_end: int
    page_start: int
    page_end: int
    section_index: int | None
    section_title: str | None
    subsection_title: str | None
    chunk_type: str  # text | table | caption | references | appendix
    token_count: int
    # The caption a chunk belongs to: a table chunk's table caption (also for
    # fragments of a long table), a caption chunk's own caption without the
    # figure text extracted before it. Used for embedding/scoring and routing
    # ("In Table 2, ..."); the stored content is unchanged.
    caption: str | None = None


@dataclass
class _Piece:
    start: int
    end: int
    section_index: int | None
    section_title: str | None
    subsection_title: str | None
    kind: str  # body | references | appendix


def _full_text_and_pages(pdf_path: Path) -> tuple[str, list[tuple[int, int, int]]]:
    document = pymupdf.open(pdf_path)
    try:
        pages = [{"page_number": page.number + 1, "text": page_plain_text(page)} for page in document]
    finally:
        document.close()
    return _build_full_text(pages)


def _pieces(structure, full_text: str) -> list[_Piece]:
    """(Sub)section spans of the main text, then the tail after it split into
    appendix-like text and the reference list."""
    pieces: list[_Piece] = []
    main_end = 0
    for index, section in enumerate(structure.sections):
        cuts = [(section.char_start, None)]
        for title, span in zip(section.subsections, section.subsection_spans):
            offset = span[0]
            if section.char_start < offset < section.char_end:
                cuts.append((offset, title))
        cuts.sort(key=lambda c: c[0])
        for i, (start, subtitle) in enumerate(cuts):
            end = cuts[i + 1][0] if i + 1 < len(cuts) else section.char_end
            if end > start:
                pieces.append(_Piece(start, end, index, section.title, subtitle, "body"))
        main_end = max(main_end, section.char_end)

    tail_start, tail_end = main_end, len(full_text.rstrip())
    if tail_end - tail_start > 20:
        tail = full_text[tail_start:tail_end]
        ref = _REFERENCES_RE.search(tail)
        if ref is None:
            # No reference heading found: the tail is the reference list when the
            # main text ended at one (the structure cut it), else appendix text.
            kind = "references" if structure.sections else "appendix"
            pieces.append(_Piece(tail_start, tail_end, None, None, None, kind))
        else:
            ref_start = tail_start + ref.start()
            if ref_start > tail_start:
                pieces.append(_Piece(tail_start, ref_start, None, "Appendix", None, "appendix"))
            after = full_text[tail_start + ref.end() : tail_end]
            appendix = None
            for match in _APPENDIX_RE.finditer(after):
                line_end = after.find("\n", match.start())
                line = after[match.start() : line_end if line_end != -1 else len(after)]
                # An appendix heading is a short line without commas (a reference
                # entry starting "A. Name, ..." has them), past the list's start.
                if "," not in line and len(line.strip()) <= 80 and match.start() > 200:
                    appendix = tail_start + ref.end() + match.start()
                    break
            pieces.append(_Piece(ref_start, appendix or tail_end, None, "References", None, "references"))
            if appendix:
                pieces.append(_Piece(appendix, tail_end, None, "Appendix", None, "appendix"))
    if not pieces:
        pieces.append(_Piece(0, len(full_text), None, None, None, "body"))
    return pieces


def _is_tabular(line: str) -> bool:
    tokens = line.split()
    if not tokens:
        return False
    numeric = sum(bool(_NUMBER_TOKEN_RE.match(t)) or t in ("-", "–", "—", "−") for t in tokens)
    return numeric >= 1 and numeric / len(tokens) >= 0.4


def _lines(full_text: str, start: int, end: int) -> list[tuple[int, int, str]]:
    out, pos = [], start
    for line in full_text[start:end].split("\n"):
        out.append((pos, pos + len(line), line))
        pos += len(line) + 1
    return out


def _segments(full_text: str, piece: _Piece) -> list[tuple[str, int, int]]:
    """Split a piece into ('table' | 'caption' | 'text', start, end) runs."""
    lines = _lines(full_text, piece.start, piece.end)
    kinds = ["caption" if _CAPTION_RE.match(l) else ("tab" if _is_tabular(l) else "text") for _, _, l in lines]

    # Table blocks: runs with >= 3 tabular lines, short label lines allowed inside.
    is_table = [False] * len(lines)
    i = 0
    while i < len(lines):
        if kinds[i] != "tab":
            i += 1
            continue
        j, tab_count, last_tab = i, 0, i
        while j < len(lines):
            text = lines[j][2]
            if kinds[j] == "tab":
                tab_count, last_tab = tab_count + 1, j
            elif kinds[j] == "caption" or len(text.split()) > 5 or text.rstrip().endswith("."):
                break
            elif j - last_tab > 2:
                break
            j += 1
        if tab_count >= 3:
            for k in range(i, last_tab + 1):
                is_table[k] = True
        i = last_tab + 1

    segments: list[tuple[str, int, int]] = []
    i = 0
    while i < len(lines):
        if is_table[i]:
            j = i
            while j + 1 < len(lines) and is_table[j + 1]:
                j += 1
            segments.append(("table", lines[i][0], lines[j][1]))
            i = j + 1
        elif kinds[i] == "caption":
            # A caption runs to the end of a sentence once it has some length,
            # at most MAX_CAPTION_CHARS, and stops at a table or the next caption.
            j, size = i, 0
            while j < len(lines) and not is_table[j] and (j == i or kinds[j] != "caption"):
                size += len(lines[j][2]) + 1
                if size >= 120 and lines[j][2].rstrip().endswith(".") or size >= MAX_CAPTION_CHARS:
                    break
                j += 1
            j = min(j, len(lines) - 1)
            while j > i and is_table[j]:
                j -= 1
            segments.append(("caption", lines[i][0], lines[j][1]))
            i = j + 1
        else:
            j = i
            while j + 1 < len(lines) and not is_table[j + 1] and kinds[j + 1] != "caption":
                j += 1
            segments.append(("text", lines[i][0], lines[j][1]))
            i = j + 1

    # A table caption next to its table travels with it.
    merged: list[tuple[str, int, int]] = []
    for kind, start, end in segments:
        if merged:
            prev_kind, prev_start, prev_end = merged[-1]
            prev_text = full_text[prev_start:prev_end]
            this_text = full_text[start:end]
            if prev_kind == "table" and kind == "caption" and _TABLE_CAPTION_RE.match(this_text):
                merged[-1] = ("table", prev_start, end)
                continue
            if prev_kind == "caption" and kind == "table" and _TABLE_CAPTION_RE.match(prev_text):
                merged[-1] = ("table", prev_start, end)
                continue
        merged.append((kind, start, end))

    # One table split by a few short label lines ("with Dropout", "ResNet [11]")
    # is joined back together, so its rows stay in as few chunks as possible.
    joined: list[tuple[str, int, int]] = []
    i = 0
    while i < len(merged):
        kind, start, end = merged[i]
        while (
            kind == "table"
            and i + 2 < len(merged)
            and merged[i + 1][0] == "text"
            and merged[i + 2][0] == "table"
            and full_text[merged[i + 1][1] : merged[i + 1][2]].count("\n") <= 3
            and merged[i + 1][2] - merged[i + 1][1] <= 120
        ):
            end = merged[i + 2][2]
            i += 2
        joined.append((kind, start, end))
        i += 1
    return joined


def _sentences(full_text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Sentence spans (absolute offsets); an over-long unit is cut at line
    breaks, then at whitespace, to stay under MAX_CHARS."""
    text = full_text[start:end]
    spans, pos = [], 0
    for match in _SENTENCE_END_RE.finditer(text):
        spans.append((start + pos, start + match.start() + 1))
        pos = match.end()
    if pos < len(text):
        spans.append((start + pos, end))
    out: list[tuple[int, int]] = []
    for s, e in spans:
        while e - s > MAX_CHARS:
            window = full_text[s : s + TARGET_CHARS]
            cut = window.rfind("\n")
            if cut < TARGET_CHARS // 3:
                cut = window.rfind(" ")
            if cut <= 0:
                cut = TARGET_CHARS
            out.append((s, s + cut))
            s = s + cut
        out.append((s, e))
    return [(s, e) for s, e in out if full_text[s:e].strip()]


def _pack(full_text: str, sentences: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Group sentences into chunks of ~TARGET_CHARS (never above MAX_CHARS
    unless one sentence is), repeating the previous chunk's last sentence
    (if short) at the start of the next."""
    chunks: list[tuple[int, int]] = []
    i = 0
    while i < len(sentences):
        start = sentences[i][0]
        j = i
        while j + 1 < len(sentences) and sentences[j + 1][1] - start <= MAX_CHARS and sentences[j][1] - start < TARGET_CHARS:
            j += 1
        chunks.append((start, sentences[j][1]))
        if j + 1 >= len(sentences):
            break
        last = sentences[j]
        i = j if (last[1] - last[0] <= OVERLAP_MAX_CHARS and j > i) else j + 1
    # Fold a tiny trailing chunk into the previous one if it still fits.
    if len(chunks) >= 2 and chunks[-1][1] - chunks[-1][0] < 200 and chunks[-1][1] - chunks[-2][0] <= MAX_CHARS + 200:
        chunks[-2] = (chunks[-2][0], chunks[-1][1])
        chunks.pop()
    return chunks


def _split_long(full_text: str, start: int, end: int, limit: int) -> list[tuple[int, int]]:
    """Split a table/reference run at line breaks into pieces <= limit."""
    out, s = [], start
    lines = _lines(full_text, start, end)
    for line_start, line_end, _ in lines:
        if line_end - s > limit and line_start > s:
            out.append((s, line_start - 1))
            s = line_start
    out.append((s, end))
    return out


def _merge_fragments(raw: list[tuple[int, int, _Piece, str]]) -> list[tuple[int, int, _Piece, str]]:
    """Fold fragments under MIN_CHUNK_CHARS (a lone heading line, figure axis
    labels, a few symbols) into the next chunk of the same (sub)section — or the
    previous one at the end of it — so they don't compete as near-empty hits.
    The merged chunk keeps the type of its larger part."""
    out: list[list] = []
    pending: list | None = None
    for s, e, piece, kind in raw:
        if pending is not None and kind == "caption" and out and out[-1][2] is pending[2] and pending[1] - out[-1][0] <= MAX_TABLE_CHARS:
            out[-1][1] = pending[1]  # figure text before a caption joins the previous chunk
            pending = None
        if pending is not None:
            if pending[2] is piece and kind != "references" and e - pending[0] <= MAX_TABLE_CHARS:
                kind = kind if (e - s) >= (pending[1] - pending[0]) else pending[3]
                s = pending[0]
            else:
                out.append(pending)
            pending = None
        if e - s < MIN_CHUNK_CHARS and kind != "references":
            pending = [s, e, piece, kind]
            continue
        out.append([s, e, piece, kind])
    if pending is not None:
        prev = out[-1] if out else None
        if prev is not None and prev[2] is pending[2] and pending[1] - prev[0] <= MAX_TABLE_CHARS:
            prev[1] = pending[1]
        else:
            out.append(pending)
    return [tuple(x) for x in out]


def chunk_paper_v2(pdf_path: Path) -> list[ChunkV2]:
    structure, full_text = extract_structure_with_text(pdf_path)
    rebuilt, page_offsets = _full_text_and_pages(pdf_path)
    if rebuilt != full_text:  # the two must share one coordinate space
        raise RuntimeError("v2 chunker: page text does not match the structure's full text")

    raw: list[tuple[int, int, _Piece, str]] = []
    for piece in _pieces(structure, full_text):
        if piece.kind == "references":
            for s, e in _split_long(full_text, piece.start, piece.end, MAX_CHARS):
                raw.append((s, e, piece, "references"))
            continue
        for kind, s, e in _segments(full_text, piece):
            if kind == "table":
                for ts, te in _split_long(full_text, s, e, MAX_TABLE_CHARS):
                    raw.append((ts, te, piece, "table"))
            elif kind == "caption":
                raw.append((s, e, piece, "caption"))
            else:
                for cs, ce in _pack(full_text, _sentences(full_text, s, e)):
                    raw.append((cs, ce, piece, "appendix" if piece.kind == "appendix" else "text"))

    raw = _merge_fragments(raw)
    chunks: list[ChunkV2] = []
    for s, e, piece, kind in raw:
        segment = full_text[s:e]
        content = segment.strip()
        if len(content) < 2:
            continue
        tight_start = s + (len(segment) - len(segment.lstrip()))
        tight_end = tight_start + len(content)
        page_start, page_end = _pages_for_range(tight_start, tight_end, page_offsets)
        chunks.append(
            ChunkV2(
                chunk_index=len(chunks),
                content=content,
                character_start=tight_start,
                character_end=tight_end,
                page_start=page_start,
                page_end=page_end,
                section_index=piece.section_index,
                section_title=(piece.section_title or None) and piece.section_title[:300],
                subsection_title=(piece.subsection_title or None) and piece.subsection_title[:300],
                chunk_type=kind,
                token_count=len(content.split()),
            )
        )
    _assign_captions(chunks, full_text)
    return chunks


def _caption_at(text: str, start: int) -> str:
    """The caption starting at `start`: through its first sentence, at most
    MAX_CAPTION_FIELD characters, whitespace collapsed."""
    caption = " ".join(text[start : start + 2 * MAX_CAPTION_FIELD].split())
    end = re.search(r"(?<=[a-z0-9)\]%])\.\s", caption[12:])
    if end:
        caption = caption[: 12 + end.start() + 1]
    return caption[:MAX_CAPTION_FIELD]


def _assign_captions(chunks: list[ChunkV2], full_text: str) -> None:
    table_captions: list[tuple[int, str, tuple]] = []  # (offset, caption, piece key)
    for c in chunks:
        match = _CAPTION_LINE_RE.search(c.content)
        if match and c.chunk_type in ("caption", "table"):
            c.caption = _caption_at(c.content, match.start())
            if _TABLE_CAPTION_RE.match(c.caption):
                table_captions.append((c.character_start + match.start(), c.caption, (c.section_index, c.subsection_title)))
    for c in chunks:
        if c.chunk_type != "table" or c.caption:
            continue
        near = [(abs(off - c.character_start), cap) for off, cap, key in table_captions if key == (c.section_index, c.subsection_title)]
        near = [x for x in near if x[0] <= 4000]
        if near:
            c.caption = min(near)[1]


def embedding_text(chunk: ChunkV2 | object, paper_title: str | None, with_header: bool) -> str:
    """What the embedder sees: '<paper title> › <section> › <subsection>: <text>'
    (stored chunk text is unchanged)."""
    content = chunk.content
    caption = getattr(chunk, "caption", None)
    if caption and getattr(chunk, "chunk_type", "") == "table":
        content = f"{caption}\n{content}"
    if not with_header:
        return content
    parts = [p for p in (paper_title, chunk.section_title, chunk.subsection_title) if p]
    return f"{' › '.join(parts)}: {content}" if parts else content
