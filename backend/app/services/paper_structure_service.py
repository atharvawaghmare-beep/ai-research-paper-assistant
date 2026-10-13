from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import median
from typing import Literal

import pymupdf

from app.services.chunking_service import _HEADING_RE, _build_full_text, page_plain_text

# Detects a paper's section structure (its table of contents) for the Phase 17
# structured summary. Strategies, best first:
#   1. the PDF's embedded outline (bookmarks) — present in most arXiv/LaTeX PDFs
#   2. numbered headings set in bold or a larger font ("3 Method", "3.1 Training",
#      "IV. RESULTS", "A. Motivation")
#   3. unnumbered headings in a distinctly larger font (the largest font size
#      used by several short lines)
#   4. the chunker's keyword headings ("Abstract", "Introduction", ...)
#   5. fixed page groups ("Pages 1-3") — or slide groups for slide decks, each
#      labelled with its most prominent line ("Slides 8-11: Bilinear Interpolation")
# Section offsets use the same full-text coordinates as chunking_service, so
# DocumentChunk.character_start places each existing chunk in its section with
# no migration and no reprocessing.

Strategy = Literal[
    "outline", "numbered_headings", "font_headings", "keyword_headings", "slide_groups", "page_groups"
]
SectionKind = Literal["front_matter", "section"]

MAX_SECTIONS = 12
MIN_FRONT_MATTER_CHARS = 300
MIN_NUMBERED_TOP_LEVEL_HEADINGS = 3
MIN_FONT_HEADINGS = 3
TARGET_PAGE_GROUPS = 8

# Same tail list summary_service uses, plus singular/plural spellings. The first
# of these headings marks the end of the main text: it and everything after it
# (references, then usually appendices) is left out of the structured summary.
_TAIL_TITLES = {
    "references",
    "bibliography",
    "acknowledgments",
    "acknowledgements",
    "acknowledgment",
    "acknowledgement",
    "appendix",
    "appendices",
    "supplementary material",
    "supplementary materials",
}

_BOLD_FLAG = 1 << 4
_MAX_HEADING_LINE_LENGTH = 80
_MAX_HEADING_WORDS = 12
_MAX_FONT_HEADING_WORDS = 8
_HEADING_SIZE_RATIO = 1.05
_FONT_HEADING_SIZE_RATIO = 1.15
# A short large-font line repeated on this many pages is a running header or
# footer (journal name, page banner), not a section heading.
_REPEATED_LINE_LIMIT = 3

_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}
_ROMAN_RE = re.compile(r"^[IVXLC]+$")
_NUMBERED_HEADING_RE = re.compile(
    r"^(?P<num>\d+(?:\.\d+)*\.?|[IVXLC]+\.|[A-Z]\.)\s+(?P<title>[A-Za-z][^\n]{1,78})$"
)
_SLIDE_TITLE_RE = re.compile(r"^\s*slide\s*\d+\s*:?\s*(?P<rest>.*)$", re.IGNORECASE)
_LEADING_NUMBERING_RE = re.compile(r"^\s*(?:\d+(?:\.\d+)*\.?|[IVXLC]+\.|[A-Z]\.)\s+")
_NUMBERING_ONLY_RE = re.compile(r"^\s*(?:\d+(?:\.\d+)*\.?|[IVXLC]+\.|[A-Z]\.)?\s*$")
_SENTENCE_END = (".", ",", ";")
_ABSTRACT_LABEL_RE = re.compile(r"^\s*abstract\b", re.IGNORECASE | re.MULTILINE)


@dataclass
class PaperSection:
    title: str
    kind: SectionKind
    page_start: int
    page_end: int
    char_start: int
    char_end: int
    subsections: list[str] = field(default_factory=list)
    # (char offset, page) of each subsection heading, aligned with `subsections`
    # when known (headings found in the text); empty when not (slide titles).
    subsection_spans: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class PaperStructure:
    strategy: Strategy
    page_count: int
    sections: list[PaperSection]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Heading:
    title: str
    level: int
    page_number: int
    offset: int
    number: str = ""


def _normalize_title(title: str) -> str:
    stripped = _LEADING_NUMBERING_RE.sub("", title.strip())
    return re.sub(r"\s+", " ", stripped).strip(" :.").lower()


def _is_tail(title: str) -> bool:
    return _normalize_title(title) in _TAIL_TITLES


def _roman_value(numeral: str) -> int:
    total = 0
    for index, char in enumerate(numeral):
        value = _ROMAN_VALUES[char]
        following = _ROMAN_VALUES[numeral[index + 1]] if index + 1 < len(numeral) else 0
        total += -value if value < following else value
    return total


def _dedupe_preserving_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        key = re.sub(r"\s+", " ", item).strip().lower()
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def _dedupe_subsections(section: PaperSection) -> None:
    """Drop repeated subsection titles, keeping `subsection_spans` aligned (or
    clearing it when it never was)."""
    aligned = len(section.subsection_spans) == len(section.subsections)
    seen: set[str] = set()
    titles: list[str] = []
    spans: list[tuple[int, int]] = []
    for position, title in enumerate(section.subsections):
        key = re.sub(r"\s+", " ", title).strip().lower()
        if key in seen:
            continue
        seen.add(key)
        titles.append(title)
        if aligned:
            spans.append(section.subsection_spans[position])
    section.subsections = titles
    section.subsection_spans = spans if aligned else []


_MAX_SECTION_NUMBER = 30


def _plausible_numbered_heading(number: str, title: str, line: str) -> bool:
    """A bold line that merely starts with a number isn't a heading: a year
    ("2015 classification competition. The extremely deep rep-"), a decimal
    ("0.01 to warm up the training…"), a line broken mid-word, or one whose
    text continues in lowercase are all body text (seen on ResNet)."""
    token = number.rstrip(".")
    if token.replace(".", "").isdigit():
        parts = token.split(".")
        if any(len(part) > 2 or (len(part) > 1 and part.startswith("0")) for part in parts):
            return False
        if not 1 <= int(parts[0]) <= _MAX_SECTION_NUMBER:
            return False
    if line.rstrip().endswith("-") or title[:1].islower():
        return False
    # A heading doesn't end on a function word; a wrapped line of a bold
    # numbered list does ("1. All layers spread their weights over many inputs within").
    last_word = re.sub(r"[^a-z]", "", title.split()[-1].lower()) if title.split() else ""
    if last_word in _DANGLING_WORDS:
        return False
    return True


_DANGLING_WORDS = {
    "a", "an", "the", "of", "on", "in", "within", "to", "for", "and", "or", "with", "by", "from", "at", "as",
    "is", "are", "was", "were", "be", "that", "which", "their", "its", "our", "this", "these", "than", "into",
}


def _drop_out_of_sequence(headings: list[_Heading]) -> list[_Heading]:
    """Arabic-numbered headings run forward: a top-level number lower than or
    equal to the previous one, or a subsection whose first number isn't the
    current section's, is a numbered list inside the text (DenseNet's
    Discussion restarts "1. … 4." after "5. Discussion"), not a heading."""
    kept: list[_Heading] = []
    current_top = 0
    for heading in headings:
        token = heading.number.rstrip(".")
        if not token.replace(".", "").isdigit():
            kept.append(heading)
            continue
        parts = [int(part) for part in token.split(".")]
        if len(parts) == 1:
            if parts[0] <= current_top:
                continue
            current_top = parts[0]
        elif current_top and parts[0] != current_top:
            continue
        kept.append(heading)
    return kept


def _page_lines(page: "pymupdf.Page") -> list[dict]:
    """One entry per visual line with its max font size and bold-ness. Unlike the
    chunker's version, also treats a "Bold" font name as bold: Word-exported
    PDFs (e.g. IEEE-template reports) often don't set the bold flag bit."""
    lines: list[dict] = []
    for block in page.get_text("dict").get("blocks", []):
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            text = "".join(span.get("text", "") for span in spans).replace("\x00", "").strip()
            if not spans or not text:
                continue
            lines.append(
                {
                    "text": text,
                    "size": max(span.get("size", 0.0) for span in spans),
                    "bold": any(
                        int(span.get("flags", 0)) & _BOLD_FLAG or "bold" in str(span.get("font", "")).lower()
                        for span in spans
                    ),
                }
            )
    return lines


def _locate(title: str, page_number: int, pages: list[dict], page_starts: dict[int, int]) -> int | None:
    """Character offset of `title` on its page (or the next page — outline
    targets sometimes point one page early), tolerant of whitespace, case and
    a leading section number that the outline omits."""
    words = [re.escape(word) for word in _normalize_title(title).split()]
    if not words:
        return None
    pattern = re.compile(r"\s+".join(words), re.IGNORECASE)
    for candidate in (page_number, page_number + 1):
        page = next((p for p in pages if p["page_number"] == candidate), None)
        if page is None:
            continue
        match = pattern.search(page["text"])
        if match:
            # Step back over a section number printed before the title ("3.2 Training").
            line_start = page["text"].rfind("\n", 0, match.start()) + 1
            prefix = page["text"][line_start : match.start()]
            start = line_start if _NUMBERING_ONLY_RE.match(prefix) else match.start()
            return page_starts[candidate] + start
    return None


def _outline_headings(toc: list[list], pages: list[dict], page_starts: dict[int, int]) -> list[_Heading]:
    headings: list[_Heading] = []
    for level, title, page_number, *_ in toc:
        title = str(title).strip()
        if not title or page_number < 1:
            continue
        offset = _locate(title, page_number, pages, page_starts)
        if offset is None:
            # Title text not found on the page (ligatures, hyphenation, a heading
            # rendered as an image). Fall back to the top of its page rather than
            # dropping a section the author explicitly listed.
            offset = page_starts.get(page_number)
        if offset is None:
            continue
        headings.append(_Heading(title=title, level=int(level), page_number=page_number, offset=offset))
    return headings


def _assign_numbered_levels(headings: list[_Heading]) -> list[_Heading]:
    """Arabic numbers give the level by depth ("3" -> 1, "3.2" -> 2). Roman
    numerals are level 1 and capital letters level 2 — but I, V, X, L and C are
    both, so a single one is resolved by sequence: after "IV." and "A.", "B.",
    the next "C." is the letter C, because the next numeral would be "V."."""
    last_roman = 0
    last_letter = 0
    for heading in headings:
        token = heading.number.rstrip(".")
        if token.replace(".", "").isdigit():
            heading.level = token.count(".") + 1
            continue

        is_roman = bool(_ROMAN_RE.match(token))
        is_letter = len(token) == 1
        if is_roman and is_letter:
            next_roman = _roman_value(token) == last_roman + 1
            next_letter = ord(token) - ord("A") + 1 == last_letter + 1
            if next_roman != next_letter:
                is_roman = next_roman
            else:
                is_roman = last_roman == 0  # neither/both fit: before any numeral, read it as one

        if is_roman:
            heading.level = 1
            last_roman = _roman_value(token)
            last_letter = 0
        else:
            heading.level = 2
            last_letter = ord(token) - ord("A") + 1
    return headings


def _line_headings(
    page_lines: list[tuple[int, list[dict]]],
    body_size: float,
    pages: list[dict],
    page_starts: dict[int, int],
) -> tuple[list[_Heading], list[_Heading], list[_Heading]]:
    """Return (numbered, font, keyword) heading candidates found from styling."""
    page_text = {page["page_number"]: page["text"] for page in pages}
    search_from: dict[int, int] = {}
    repeats = Counter(line["text"] for _, lines in page_lines for line in lines)

    numbered: list[_Heading] = []
    keyword: list[_Heading] = []
    large: list[tuple[float, _Heading]] = []

    for page_number, lines in page_lines:
        for line in lines:
            text = line["text"]
            larger = line["size"] >= body_size * _HEADING_SIZE_RATIO
            if len(text) > _MAX_HEADING_LINE_LENGTH or len(text.split()) > _MAX_HEADING_WORDS:
                continue
            if not (line["bold"] or larger):
                continue
            local = page_text[page_number].find(text, search_from.get(page_number, 0))
            if local == -1:
                continue
            search_from[page_number] = local + len(text)
            heading = _Heading(title=text, level=1, page_number=page_number, offset=page_starts[page_number] + local)

            match = _NUMBERED_HEADING_RE.match(text)
            if (
                match
                and not text.endswith(_SENTENCE_END)
                and _plausible_numbered_heading(match.group("num"), match.group("title"), text)
            ):
                heading.number = match.group("num")
                numbered.append(heading)
            elif _HEADING_RE.match(text):
                keyword.append(heading)
            if (
                line["size"] >= body_size * _FONT_HEADING_SIZE_RATIO
                and len(text.split()) <= _MAX_FONT_HEADING_WORDS
                and not text.endswith(_SENTENCE_END)
                and repeats[text] < _REPEATED_LINE_LIMIT
                and any(char.isalpha() for char in text)
            ):
                large.append((round(line["size"] * 2) / 2, heading))

    # Font headings: the largest size used by at least MIN_FONT_HEADINGS lines —
    # the paper title is usually larger still but appears once.
    size_counts = Counter(size for size, _ in large)
    heading_sizes = [size for size, count in size_counts.items() if count >= MIN_FONT_HEADINGS]
    font = [h for size, h in large if heading_sizes and size == max(heading_sizes)]

    return (
        _assign_numbered_levels(_drop_out_of_sequence(_dedupe_keep_last(numbered))),
        _dedupe_keep_last(font),
        _dedupe_keep_last(keyword),
    )


def _dedupe_keep_last(headings: list[_Heading]) -> list[_Heading]:
    """A thesis-style contents page lists every heading once before the body
    does: for an identical heading line, keep the last occurrence (the real one)."""
    last_by_text = {h.title: h for h in headings}
    return sorted(last_by_text.values(), key=lambda h: h.offset)


def _page_for_offset(offset: int, page_offsets: list[tuple[int, int, int]]) -> int:
    for number, _, end in page_offsets:
        if offset < end:
            return number
    return page_offsets[-1][0] if page_offsets else 1


def _page_range(start: int, end: int, page_offsets: list[tuple[int, int, int]]) -> tuple[int, int]:
    covering = [number for number, p_start, p_end in page_offsets if p_start < end and p_end > start]
    if not covering:
        page = _page_for_offset(start, page_offsets)
        return page, page
    return min(covering), max(covering)


def _main_text_end(headings: list[_Heading], tail_candidates: list[_Heading], doc_length: int) -> int:
    """Offset where the main text ends: the first tail heading (References,
    Appendix, Acknowledgements...) after the first body heading."""
    first_body = min(h.offset for h in headings)
    tails = [h.offset for h in [*headings, *tail_candidates] if _is_tail(h.title) and h.offset > first_body]
    return min(tails) if tails else doc_length


def _sections_from_headings(
    headings: list[_Heading],
    tail_candidates: list[_Heading],
    full_text: str,
    page_offsets: list[tuple[int, int, int]],
) -> list[PaperSection]:
    """Turn headings into contiguous top-level sections. Subsections are folded
    into their parent (their titles kept for the contents list); text before the
    first heading becomes a front-matter section (or joins the first section if
    it is just a title line); everything from the first tail heading on is cut."""
    headings = sorted(headings, key=lambda h: h.offset)
    end = _main_text_end(headings, tail_candidates, len(full_text.rstrip()))
    headings = [h for h in headings if h.offset < end]
    if not headings:
        return []
    top_level = min(h.level for h in headings)

    sections: list[PaperSection] = []
    first_offset = headings[0].offset
    opening = full_text[:first_offset]
    if len(opening.strip()) >= MIN_FRONT_MATTER_CHARS:
        # Start an abstract at its own label, skipping the title block (and, in
        # a report, the cover/certificate pages) that precede it.
        abstract = _ABSTRACT_LABEL_RE.search(opening)
        if abstract:
            sections.append(PaperSection("Abstract", "front_matter", 1, 1, abstract.start(), first_offset))
        else:
            sections.append(PaperSection("Opening pages", "front_matter", 1, 1, 0, first_offset))

    for heading in headings:
        if heading.level > top_level and sections and sections[-1].kind == "section":
            sections[-1].subsections.append(heading.title)
            sections[-1].subsection_spans.append((heading.offset, heading.page_number))
            continue
        sections.append(PaperSection(heading.title, "section", 1, 1, heading.offset, heading.offset))

    if sections[0].kind == "section":
        sections[0].char_start = 0  # a short title line before the first heading belongs to it
    for index, section in enumerate(sections):
        section.char_end = sections[index + 1].char_start if index + 1 < len(sections) else end
        section.page_start, section.page_end = _page_range(section.char_start, section.char_end, page_offsets)
        _dedupe_subsections(section)

    return [section for section in sections if section.char_end > section.char_start]


def _cap_sections(sections: list[PaperSection]) -> list[PaperSection]:
    """Bound the number of LLM calls: merge the shortest body section into its
    previous neighbour until at most MAX_SECTIONS remain."""
    sections = list(sections)
    while len(sections) > MAX_SECTIONS:
        candidates = [i for i, s in enumerate(sections) if s.kind == "section" and i > 0]
        if not candidates:
            break
        index = min(candidates, key=lambda i: sections[i].char_end - sections[i].char_start)
        previous, merged = sections[index - 1], sections.pop(index)
        aligned = len(previous.subsection_spans) == len(previous.subsections) and len(merged.subsection_spans) == len(
            merged.subsections
        )
        previous.char_end = merged.char_end
        previous.page_end = merged.page_end
        previous.subsections = [*previous.subsections, merged.title, *merged.subsections]
        previous.subsection_spans = (
            [*previous.subsection_spans, (merged.char_start, merged.page_start), *merged.subsection_spans] if aligned else []
        )
        _dedupe_subsections(previous)
    return sections


_PAGE_NUMBER_LINE_RE = re.compile(r"^\s*(?:page\s*)?\d+(?:\s*(?:/|of)\s*\d+)?\s*$", re.IGNORECASE)
_MAX_TOPIC_WORDS = 8


def _group_topic(page_lines: dict[int, list[dict]], pages: range, repeats: Counter) -> str | None:
    """The most prominent line on a group of slides — largest font, at most
    eight words — skipping "Slide N" / page-number lines and lines repeated on
    several slides (deck title, footer). Earliest wins a tie."""
    best: tuple[float, str] | None = None
    for page_number in pages:
        for line in page_lines.get(page_number, []):
            text = line["text"].strip()
            if not 1 <= len(text.split()) <= _MAX_TOPIC_WORDS or not any(char.isalpha() for char in text):
                continue
            if _SLIDE_TITLE_RE.match(text) or _PAGE_NUMBER_LINE_RE.match(text) or repeats[text] >= _REPEATED_LINE_LIMIT:
                continue
            if best is None or line["size"] > best[0] + 0.1:
                best = (line["size"], text)
    return best[1] if best else None


def _grouped_sections(
    page_offsets: list[tuple[int, int, int]],
    label: str,
    subtitles: dict[int, str] | None = None,
    page_lines: dict[int, list[dict]] | None = None,
) -> list[PaperSection]:
    """Fixed groups of pages ("Pages 1-3"). For slide decks (`page_lines`
    given) each group is labelled with its topic — "Slides 8-11: Bilinear
    Interpolation" — from the most prominent line, else the deck outline's own
    slide title, else just the slide range."""
    page_count = len(page_offsets)
    per_group = max(1, math.ceil(page_count / TARGET_PAGE_GROUPS))
    repeats = Counter(line["text"].strip() for lines in (page_lines or {}).values() for line in lines)
    sections: list[PaperSection] = []
    for first in range(0, page_count, per_group):
        group = page_offsets[first : first + per_group]
        start_page, end_page = group[0][0], group[-1][0]
        title = f"{label} {start_page}-{end_page}" if end_page != start_page else f"{label[:-1]} {start_page}"
        names = [" ".join(subtitles[p].split()) for p in range(start_page, end_page + 1) if subtitles and subtitles.get(p)]
        if page_lines is not None:
            topic = _group_topic(page_lines, range(start_page, end_page + 1), repeats) or (names[0] if names else None)
            if topic:
                topic = " ".join(topic.split())
                title = f"{title}: {topic}"
                names = [name for name in names if name.lower() != topic.lower()]
        sections.append(
            PaperSection(title, "section", start_page, end_page, group[0][1], group[-1][2], _dedupe_preserving_order(names))
        )
    return sections


def _slide_titles(toc: list[list]) -> dict[int, str] | None:
    """If the outline is a slide deck's ("Slide 1: Title", "Slide 2", ...), return
    {page: slide title}; otherwise None."""
    entries = [entry for entry in toc if len(entry) >= 3]
    if not entries:
        return None
    matches = [(_SLIDE_TITLE_RE.match(str(title)), page) for _, title, page, *_ in entries]
    if sum(1 for match, _ in matches if match) < 0.7 * len(entries):
        return None
    return {page: match.group("rest").strip() for match, page in matches if match and match.group("rest").strip()}


def extract_structure(pdf_path: Path) -> PaperStructure:
    return extract_structure_with_text(pdf_path)[0]


def section_text(full_text: str, section: PaperSection) -> str:
    """The exact text of one section. Summaries use this rather than whole
    chunks: chunks only split at the chunker's keyword headings, so a chunk can
    start in one detected section and run through the next one entirely."""
    return full_text[section.char_start : section.char_end].strip()


def extract_structure_with_text(pdf_path: Path) -> tuple[PaperStructure, str]:
    """Like extract_structure, but also returns the full text the section
    offsets index into (for section_text)."""
    document = pymupdf.open(pdf_path)
    try:
        toc = document.get_toc()
        pages: list[dict] = []
        page_lines: list[tuple[int, list[dict]]] = []
        sizes: list[float] = []
        for page in document:
            page_number = page.number + 1
            pages.append({"page_number": page_number, "text": page_plain_text(page)})
            lines = _page_lines(page)
            page_lines.append((page_number, lines))
            sizes.extend(line["size"] for line in lines)
    finally:
        document.close()

    full_text, page_offsets = _build_full_text(pages)
    page_starts = {number: start for number, start, _ in page_offsets}
    page_count = len(pages)

    slide_titles = _slide_titles(toc)
    if slide_titles is not None:
        groups = _grouped_sections(page_offsets, "Slides", slide_titles, dict(page_lines))
        return PaperStructure("slide_groups", page_count, groups), full_text

    body_size = median(sizes) if sizes else 10.0
    numbered, font, keyword = _line_headings(page_lines, body_size, pages, page_starts)

    candidates: list[tuple[Strategy, list[_Heading]]] = [
        ("outline", _outline_headings(toc, pages, page_starts) if len(toc) >= 2 else []),
        ("numbered_headings", numbered if sum(h.level == 1 for h in numbered) >= MIN_NUMBERED_TOP_LEVEL_HEADINGS else []),
        ("font_headings", font if len(font) >= MIN_FONT_HEADINGS else []),
        ("keyword_headings", keyword if len(keyword) >= 2 else []),
    ]
    for strategy, headings in candidates:
        if len(headings) < 2:
            continue
        sections = _sections_from_headings(headings, keyword, full_text, page_offsets)
        if len([s for s in sections if s.kind == "section"]) >= 2:
            return PaperStructure(strategy, page_count, _cap_sections(sections)), full_text

    return PaperStructure("page_groups", page_count, _grouped_sections(page_offsets, "Pages")), full_text


def section_index_for_offset(structure: PaperStructure, offset: int) -> int | None:
    """Index of the section containing a character offset (e.g. a chunk's
    character_start), or None if it falls after the main text (references,
    appendices)."""
    for index, section in enumerate(structure.sections):
        if section.char_start <= offset < section.char_end:
            return index
    return None
