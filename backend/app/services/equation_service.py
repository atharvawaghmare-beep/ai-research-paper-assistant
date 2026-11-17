from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import pymupdf

from app.config.settings import get_settings
from app.models.uploaded_paper import UploadedPaper
from app.services.chunking_service import _build_full_text, page_plain_text
from app.services.paper_structure_service import PaperStructure, section_index_for_offset

# Key equations for the Phase 17 structured summary. Equation text extracts
# garbled (sub/superscripts flattened, symbols out of order), but numbered
# display equations are easy to find: the tag "(n)" is a line of its own at the
# right edge of the column. The equation is cropped from the PDF as an image for
# display, and the garbled text plus the surrounding sentences go to the LLM for
# a plain-language explanation.

settings = get_settings()

MAX_KEY_EQUATIONS = 5
RENDER_ZOOM = 2.0
_TAG_RE = re.compile(r"^\((\d{1,3})\)$")
_MAX_EQUATION_HEIGHT = 160  # points; a taller region has swallowed surrounding text
_PADDING = 4  # points around the equation
_CONTEXT_ABOVE = 140  # points of text above / below the equation sent as context
_CONTEXT_BELOW = 90
_CONTEXT_CHARS = 700
# Equations in these sections are what a reader most needs explained.
_METHOD_TITLE_RE = re.compile(
    r"method|approach|model|architecture|framework|training|algorithm|formulation|"
    r"problem|proposed|system|design|objective|loss|preliminar|background|theory",
    re.IGNORECASE,
)

EXPLAIN_SYSTEM_PROMPT = (
    "You explain one numbered equation from a research paper to a student. The equation "
    "was extracted from the PDF as plain text, so sub/superscripts may be flattened and "
    "symbols may be out of order — use the surrounding text to understand it. The "
    "surrounding text can contain other numbered equations: explain only the requested "
    "one. Use only what the given text supports. Reply with a JSON object with exactly "
    "these keys:\n"
    '{"computes": "one or two sentences on what this equation computes or defines", '
    '"symbols": [{"symbol": "a symbol written in this equation", "meaning": "its meaning '
    'from the surrounding text, or: not defined nearby"}], '
    '"why": "one sentence on its role in the paper"}\n'
    "List at most 6 symbols, only ones that appear in the equation itself, copied as they "
    "appear in the extracted equation text. When sentences defining the symbols are given, "
    "take each symbol's meaning from the sentence that names that exact symbol — never give "
    "one symbol the meaning of another (e.g. a weight on the shortcut vs. weights inside a block)."
)
MAX_SYMBOLS = 6

# For checking that a symbol the model lists really occurs in the equation:
# LaTeX-ish spellings ("\gamma_1", "M_{rc}", "\hat{X}") are reduced to the
# letters/digits the PDF text actually contains ("γ1", "mrc", "x").
_GREEK = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ϵ", "zeta": "ζ", "eta": "η",
    "theta": "θ", "iota": "ι", "kappa": "κ", "lambda": "λ", "mu": "µ", "nu": "ν", "xi": "ξ", "pi": "π",
    "rho": "ρ", "sigma": "σ", "tau": "τ", "phi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω", "ell": "ℓ",
}
_LATEX_DECORATIONS_RE = re.compile(
    r"\\?(?:hat|tilde|bar|widehat|widetilde|overline|mathcal|mathbb|mathbf|mathrm|operatorname|text|boldsymbol)\b"
)
_SAME_LOOKING = str.maketrans({"μ": "µ", "ε": "ϵ", "ϕ": "φ"})


def _symbol_key(text: str, *, lower: bool = True) -> str:
    text = _LATEX_DECORATIONS_RE.sub("", text).translate(_SAME_LOOKING)
    for name in sorted(_GREEK, key=len, reverse=True):
        text = re.sub(rf"\\?{name}(?![a-z])", _GREEK[name], text, flags=re.IGNORECASE)
    text = re.sub(r"[\W_]", "", text)
    return text.lower() if lower else text


def symbol_in_equation(symbol: str, equation_text: str) -> bool:
    key = _symbol_key(symbol)
    if not key:
        return False
    if len(key) == 1:
        # A one-letter symbol is case-sensitive: "R" must not match the "r" in "Mrc".
        return _symbol_key(symbol, lower=False) in _symbol_key(equation_text, lower=False)
    return key in _symbol_key(equation_text)


def parse_explanation(raw: str, equation_text: str) -> dict | None:
    """Validate the model's JSON explanation; None if unusable. Symbols that
    don't occur in the equation's own text (borrowed from a neighbouring
    equation or the surrounding prose) are dropped."""
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    computes = " ".join(str(data.get("computes") or "").split())
    why = " ".join(str(data.get("why") or "").split())
    if not computes or not why:
        return None
    symbols: list[dict[str, str]] = []
    dropped = 0
    for item in data.get("symbols") or []:
        if not isinstance(item, dict):
            continue
        symbol = " ".join(str(item.get("symbol") or "").split())
        meaning = " ".join(str(item.get("meaning") or "").split())
        if not symbol or not meaning:
            continue
        if symbol_in_equation(symbol, equation_text) and len(symbols) < MAX_SYMBOLS:
            symbols.append({"symbol": symbol, "meaning": meaning})
        else:
            dropped += 1
    return {"computes": computes, "symbols": symbols, "why": why, "dropped_symbols": dropped}


def format_explanation(parts: dict) -> str:
    symbols = "; ".join(f"{item['symbol']} — {item['meaning']}" for item in parts["symbols"]) or "none identified"
    return f"What it computes: {parts['computes']}\nSymbols: {symbols}\nWhy it matters: {parts['why']}"


@dataclass
class DetectedEquation:
    number: int
    page: int  # 1-based
    clip: tuple[float, float, float, float]  # x0, y0, x1, y1 in PDF points
    text: str
    context_before: str
    context_after: str
    offset: int | None  # full-text offset (same coordinates as chunks/sections)


def equation_image_dir(paper: UploadedPaper) -> Path:
    return Path(settings.paper_upload_dir) / f"user-{paper.user_id}" / "structured" / f"paper-{paper.id}"


def equation_image_path(paper: UploadedPaper, number: int) -> Path:
    return equation_image_dir(paper) / f"eq-{number}.png"


def remove_equation_images(paper: UploadedPaper) -> None:
    shutil.rmtree(equation_image_dir(paper), ignore_errors=True)


def _page_lines(page: "pymupdf.Page") -> list[dict]:
    lines: list[dict] = []
    for block in page.get_text("dict").get("blocks", []):
        for line in block.get("lines", []):
            text = "".join(span.get("text", "") for span in line.get("spans", [])).replace("\x00", "").strip()
            if text:
                lines.append({"text": text, "bbox": pymupdf.Rect(line["bbox"])})
    return lines


def _is_prose(line: dict, column_left: float, column_width: float) -> bool:
    """A line of running text rather than part of a display equation: many
    words, or mostly letters and starting at the column's left edge (the short
    last line of the paragraph that introduces the equation — "...matrix:")."""
    text = line["text"]
    words = re.findall(r"[A-Za-z]{3,}", text)
    if len(words) >= 6:
        return True
    letters = sum(char.isalpha() for char in text)
    left_aligned = line["bbox"].x0 - column_left < 0.03 * column_width
    return left_aligned and bool(words) and letters / max(len(text.replace(" ", "")), 1) > 0.6


def _column_left(lines: list[dict], tag: pymupdf.Rect, page_width: float) -> float:
    middle = page_width / 2
    wide = [line for line in lines if line["bbox"].width > 0.3 * middle]
    left_column_lines = sum(1 for line in wide if line["bbox"].x1 < middle - 5)
    if tag.x0 > middle and left_column_lines > 10:
        return middle  # tag in the right column of a two-column page
    return min((line["bbox"].x0 for line in wide), default=0.0)


def _equation_region(
    lines: list[dict], tag_line: dict, tags: list[dict], page: "pymupdf.Page", drawings: list[pymupdf.Rect]
) -> tuple[pymupdf.Rect, list[dict]] | None:
    tag = tag_line["bbox"]
    column_left = _column_left(lines, tag, page.rect.width)
    column_width = tag.x1 - column_left
    other_tags = [t["bbox"] for t in tags if t is not tag_line]
    line_height = median(line["bbox"].height for line in lines)

    def left_of_tag(line: dict) -> bool:
        box = line["bbox"]
        return box.x0 >= column_left - 2 and box.x1 <= tag.x0 + 1 and not _TAG_RE.match(line["text"])

    def belongs_to_other_tag(box: pymupdf.Rect) -> bool:
        return any(min(box.y1, other.y1) - max(box.y0, other.y0) > 1 for other in other_tags)

    region = [
        line for line in lines
        if left_of_tag(line) and min(line["bbox"].y1, tag.y1 + 3) - max(line["bbox"].y0, tag.y0 - 3) > 0
    ]
    if not region:
        return None
    rect = pymupdf.Rect(region[0]["bbox"])
    for line in region:
        rect |= line["bbox"]

    # Grow up/down through adjacent equation lines (multi-line and aligned
    # equations, numerators/denominators), stopping at prose or another equation.
    grew = True
    while grew:
        grew = False
        for line in lines:
            box = line["bbox"]
            if line in region or not left_of_tag(line) or belongs_to_other_tag(box):
                continue
            if _is_prose(line, column_left, column_width):
                continue
            gap = max(rect.y0 - box.y1, box.y0 - rect.y1)
            if gap < 0.6 * line_height and (rect | box).height < _MAX_EQUATION_HEIGHT:
                region.append(line)
                rect |= box
                grew = True

    # Fraction bars, roots and brackets are vector drawings, not text.
    for box in drawings:
        if box.x0 >= column_left - 2 and box.x1 <= tag.x0 + 1 and box.y0 >= rect.y0 - 6 and box.y1 <= rect.y1 + 6:
            rect |= box

    # Pad, but never past halfway to the nearest text line above/below that
    # isn't part of the equation — otherwise a sliver of it shows in the image.
    # Line boxes include the font's full ascent/descent, so a tall glyph (a
    # tilde, a big operator) can make the equation's box overlap the next line's;
    # classify neighbours by their centre and, on overlap, stop at their edge.
    top = rect.y0 - _PADDING
    bottom = rect.y1 + _PADDING
    for line in lines:
        box = line["bbox"]
        if line in region or line is tag_line or box.x1 < column_left or box.x0 > tag.x1:
            continue
        centre = (box.y0 + box.y1) / 2
        if centre <= rect.y0 + 2:
            top = max(top, box.y1 if box.y1 > rect.y0 else (box.y1 + rect.y0) / 2)
        elif centre >= rect.y1 - 2:
            bottom = min(bottom, box.y0 if box.y0 < rect.y1 else (rect.y1 + box.y0) / 2)
    clip = pymupdf.Rect(rect.x0 - _PADDING, top, tag.x1 + _PADDING, bottom) & page.rect
    return clip, region


def _context(page: "pymupdf.Page", left: float, right: float, top: float, bottom: float) -> str:
    text = " ".join(page.get_textbox(pymupdf.Rect(left, max(0, top), right, min(page.rect.height, bottom))).split())
    return text


def detect_equations(pdf_path: Path) -> list[DetectedEquation]:
    """Every numbered display equation in the PDF, in page order."""
    document = pymupdf.open(pdf_path)
    try:
        pages = [{"page_number": page.number + 1, "text": page_plain_text(page)} for page in document]
        _, page_offsets = _build_full_text(pages)
        page_starts = {number: start for number, start, _ in page_offsets}

        equations: list[DetectedEquation] = []
        seen: set[int] = set()
        for page in document:
            lines = _page_lines(page)
            tags = [line for line in lines if _TAG_RE.match(line["text"])]
            if not tags:
                continue
            # Once per page: on a page full of plots this is the slow call.
            drawings = [drawing["rect"] for drawing in page.get_drawings()]
            for tag_line in tags:
                number = int(_TAG_RE.match(tag_line["text"]).group(1))
                if number in seen:
                    continue  # "(3)" reused, e.g. a list item; keep the first
                found = _equation_region(lines, tag_line, tags, page, drawings)
                if found is None:
                    continue
                clip, region = found
                seen.add(number)
                page_number = page.number + 1
                # Word-exported PDFs leave a trailing space on the tag's line.
                tag_match = re.search(rf"(?m)^[ \t]*\({number}\)[ \t]*$", pages[page.number]["text"])
                text = " ".join(line["text"] for line in sorted(region, key=lambda l: (l["bbox"].y0, l["bbox"].x0)))
                equations.append(
                    DetectedEquation(
                        number=number,
                        page=page_number,
                        clip=(clip.x0, clip.y0, clip.x1, clip.y1),
                        text=text,
                        context_before=_context(page, clip.x0 - 400, clip.x1, clip.y0 - _CONTEXT_ABOVE, clip.y0)[-_CONTEXT_CHARS:],
                        context_after=_context(page, clip.x0 - 400, clip.x1, clip.y1, clip.y1 + _CONTEXT_BELOW)[:_CONTEXT_CHARS],
                        offset=page_starts[page_number] + tag_match.start() if tag_match else None,
                    )
                )
        return equations
    finally:
        document.close()


def select_key_equations(equations: list[DetectedEquation], structure: PaperStructure) -> list[tuple[DetectedEquation, int]]:
    """Up to MAX_KEY_EQUATIONS (equation, section_index) pairs from the main
    text (appendix equations dropped), method-like sections first, returned in
    equation order."""
    in_main_text: list[tuple[DetectedEquation, int]] = []
    for equation in equations:
        if equation.offset is None:
            continue
        index = section_index_for_offset(structure, equation.offset)
        if index is not None:
            in_main_text.append((equation, index))

    preferred = [pair for pair in in_main_text if _METHOD_TITLE_RE.search(structure.sections[pair[1]].title)]
    others = [pair for pair in in_main_text if pair not in preferred]
    chosen = (preferred + others)[:MAX_KEY_EQUATIONS]
    return sorted(chosen, key=lambda pair: pair[0].number)


def render_equation_image(pdf_path: Path, equation: DetectedEquation, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    document = pymupdf.open(pdf_path)
    try:
        page = document[equation.page - 1]
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(RENDER_ZOOM, RENDER_ZOOM), clip=pymupdf.Rect(equation.clip))
        pixmap.save(destination)
    finally:
        document.close()


_SYMBOL_TOKEN_RE = re.compile(r"[A-Za-zα-ωΑ-Ωϵℓ][A-Za-z0-9α-ωΑ-Ωϵℓ]{0,3}")
_NOT_SYMBOLS = {"and", "for", "the", "exp", "log", "max", "min", "sum", "arg", "with", "where", "if", "of", "to", "in", "is"}
_DEFINITION_CUE_RE = re.compile(
    r"\b(?:is|are|denotes?|represents?|refers? to|means?|defined|stands? for|where|here|let|we use|called|"
    r"projection|weights?|parameters?|matrix|vector|function|input|output)\b",
    re.IGNORECASE,
)
_MAX_DEFINITIONS = 6
_MAX_DEFINITION_CHARS = 1_400


def symbol_definitions(equation_text: str, section_text: str) -> str:
    """Sentences of the equation's section that mention its symbols — so a
    symbol defined next to an earlier equation (ResNet's {Wi}, defined at
    eq. 1 but reused in eq. 2) is explained from its own definition, not
    guessed from whatever text happens to sit around this equation.
    Multi-character symbols (Wi, Ws) match any sentence naming them; single
    letters only sentences that read like a definition."""
    tokens = []
    for token in _SYMBOL_TOKEN_RE.findall(equation_text):
        if token.lower() not in _NOT_SYMBOLS and token not in tokens:
            tokens.append(token)
    if not tokens:
        return ""
    flat = " ".join(section_text.split())
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", flat) if 20 <= len(s.strip()) <= 400]
    chosen: list[int] = []
    for token in tokens:
        pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(token)}(?![A-Za-z0-9])")
        # The first mentions of a symbol are where it's defined; a named symbol
        # (Wi) gets two, since its first mention is often the equation itself.
        wanted = 1 if len(token) == 1 else 2
        for position, sentence in enumerate(sentences):
            if wanted == 0 or len(chosen) >= _MAX_DEFINITIONS:
                break
            if position in chosen or not pattern.search(sentence):
                continue
            if len(token) == 1 and not _DEFINITION_CUE_RE.search(sentence):
                continue
            chosen.append(position)
            wanted -= 1
        if len(chosen) >= _MAX_DEFINITIONS:
            break
    text = "\n".join(f"- {sentences[position]}" for position in sorted(chosen))
    return text[:_MAX_DEFINITION_CHARS]


def explanation_messages(
    paper_title: str, section_title: str, equation: DetectedEquation, definitions: str = ""
) -> list[dict[str, str]]:
    definitions_block = f"\n\nSentences in this section that mention its symbols:\n{definitions}" if definitions else ""
    return [
        {"role": "system", "content": EXPLAIN_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f'Paper: "{paper_title}"\nSection: "{section_title}" (page {equation.page})\n\n'
                f"Text just before the equation:\n{equation.context_before or '(none)'}\n\n"
                f"Equation ({equation.number}), as extracted:\n{equation.text}\n\n"
                f"Text just after the equation:\n{equation.context_after or '(none)'}"
                f"{definitions_block}"
            ),
        },
    ]
