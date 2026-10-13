from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.config.database import SessionLocal
from app.models.uploaded_paper import UploadedPaper
from app.services import equation_service, visual_map_service
from app.services.equation_service import DetectedEquation
from app.services.llm_service import LLMGenerationError, generate_chat_completion
from app.services.paper_structure_service import PaperSection, PaperStructure, extract_structure_with_text, section_text

logger = logging.getLogger("app.summary")

# Bumped whenever the structured_summary JSON shape changes. A cached summary
# whose format_version doesn't match this is treated as a cache miss and
# regenerated in the new shape rather than served stale. 4 = Phase 19: sections
# come from paper_structure_service (exact section text, not page-overlapping
# chunks), with per-section progress written while the job runs, and equations
# are cropped PDF images with validated JSON explanations (equation_service).
# 5 = Phase 20: adds visual_maps (mind map, research flow, method flowchart).
SUMMARY_FORMAT_VERSION = 5

MAX_METHODS = 12

# A section longer than this is sampled evenly (start, middle and end) so one
# prompt stays well inside OLLAMA_NUM_CTX: ~14k chars is ~3.8k tokens at the
# ~3.7 chars/token measured on a math-heavy paper.
MAX_SECTION_PROMPT_CHARS = 14_000
SAMPLE_WINDOW_CHARS = 1_400
# Asked for "2-4 sentences" about a few lines of text, a small model pads the
# answer with details that aren't there. Sections this short (slide groups, tiny
# fixtures) are shown verbatim instead of summarized.
VERBATIM_MAX_CHARS = 300
_EMPTY_SECTION_CHARS = 40

SECTION_SYSTEM_PROMPT = (
    "You are a research paper assistant. Write a concise 2-4 sentence summary of "
    "the following section of a research paper, covering only what this section "
    "itself says — do not reference other sections or guess at content you "
    "haven't been shown. Do not use citation markers like [S1]. Start directly "
    "with the content — no preamble such as 'Here is a summary'."
)

OVERALL_SYSTEM_PROMPT = (
    "You are a research paper assistant. Using only the section summaries provided "
    "below (not outside knowledge of the paper), write a clear, standalone 3-5 "
    "paragraph summary of the whole paper for someone who hasn't read it: the "
    "problem it addresses, its core approach, and its key result or contribution. "
    "Do not use citation markers like [S1]. Start directly with the content — no "
    "preamble such as 'Here is a summary'."
)

METHODS_SYSTEM_PROMPT = (
    "List the key methods, algorithms, models, and datasets this paper uses, "
    "based only on the text provided. "
    'Respond with JSON only: {"methods": ["short name 1", "short name 2", ...]}. '
    "Only include things explicitly named in the text — do not invent or "
    "generalize. An empty list is fine if nothing is clearly named."
)

# Llama 3 often opens with "Here is a summary of the section:" even when told
# not to; a leading line like that is dropped.
_PREAMBLE_RE = re.compile(r"^\s*(?:here (?:is|are)|sure|certainly)\b[^\n]{0,120}?:\s*", re.IGNORECASE)


def _strip_preamble(text: str) -> str:
    return _PREAMBLE_RE.sub("", text.strip(), count=1).strip()


# --- Equation candidate detection --------------------------------------------
# PyMuPDF's plain-text extraction of math is lossy: a rendered fraction's
# numerator/operator/denominator often land on separate lines, and a numbered
# equation's "(3)" frequently ends up alone on its own line rather than at the
# end of the equation's text. Both patterns below account for that — a
# standalone or trailing number-in-parens is the strongest signal (the
# standard LaTeX-compiled convention), backed up by a short backward window to
# recover the equation body that preceded it.
_EQUATION_NUMBER_ONLY_RE = re.compile(r"^\(\s*\d{1,3}(?:\.\d+)?\s*\)$")
_EQUATION_NUMBER_TRAILING_RE = re.compile(r"\(\s*\d{1,3}(?:\.\d+)?\s*\)\s*$")
_MATH_SYMBOL_RE = re.compile(
    r"[=≈≠≤≥±×÷∑∏∫√"
    r"∂∇∞∈∉⊂⊆∪∩→⇒∀∃]|"
    r"[α-ωΑ-Ω]"  # Greek letters, upper and lower
)
_MATH_SYMBOL_THRESHOLD = 2
_MAX_EQUATION_BLOCK_LINES = 5
_MAX_EQUATION_LINE_LENGTH = 200


def _find_candidate_equations(pages: list[dict]) -> list[tuple[int, str, str]]:
    """Returns (page_number, raw_text, confidence) for lines that look like
    equations: "numbered" (a standalone or trailing "(3)"/"(3.1)" marker — the
    standard convention, high confidence) or "heuristic" (dense in math
    symbols/Greek letters with no sentence-ending punctuation — lower
    confidence, since plain text can't distinguish a true equation from a
    symbol-heavy prose line)."""
    candidates: list[tuple[int, str, str]] = []
    for page in pages:
        lines = page["text"].splitlines()
        for index, line in enumerate(lines):
            stripped = line.strip()
            if not stripped or len(stripped) > _MAX_EQUATION_LINE_LENGTH:
                continue

            is_number_only = bool(_EQUATION_NUMBER_ONLY_RE.match(stripped))
            has_trailing_number = bool(_EQUATION_NUMBER_TRAILING_RE.search(stripped)) and not is_number_only

            if is_number_only or has_trailing_number:
                block_lines: list[str] = []
                cursor = index - 1
                while cursor >= 0 and len(block_lines) < _MAX_EQUATION_BLOCK_LINES:
                    previous = lines[cursor].strip()
                    if not previous:
                        break
                    # A line ending in sentence-final punctuation is prose
                    # introducing the equation ("the matrix of outputs as:"),
                    # not part of it — stop backing up regardless of length.
                    # The old check only caught *long* lines ending in a
                    # period, so a short lead-in like "as follows:" or "then:"
                    # was still getting pulled into the equation body and fed
                    # to the LLM as if it were math, visibly degrading the
                    # reconstructed LaTeX and explanation.
                    if previous.endswith((".", ":", "!", "?")):
                        break
                    block_lines.insert(0, previous)
                    cursor -= 1

                if has_trailing_number:
                    main_text = _EQUATION_NUMBER_TRAILING_RE.sub("", stripped).strip()
                    if main_text:
                        block_lines.append(main_text)

                block_text = " ".join(block_lines).strip()
                # A trailing "(N)" isn't unique to equation numbering — a
                # multi-panel figure caption ("(a) Goldfish (1) (b) Bald
                # eagle (22) ...") matches the exact same shape and, without
                # this check, got slurped in (and re-slurped, once per
                # sub-label) as a growing "equation" containing no math at
                # all. A real equation always has an operator/relation
                # symbol or a Greek letter; a caption never does.
                if block_text and _MATH_SYMBOL_RE.search(block_text):
                    candidates.append((page["page_number"], block_text, "numbered"))
            elif len(_MATH_SYMBOL_RE.findall(stripped)) >= _MATH_SYMBOL_THRESHOLD and not stripped.endswith(
                (".", "?", "!")
            ):
                candidates.append((page["page_number"], stripped, "heuristic"))

    return candidates


def find_equation_candidates(pages: list[dict]) -> list[tuple[int, str, str]]:
    """Public wrapper around `_find_candidate_equations` — Phase 17's format-review
    "equations not numbered consistently" check reuses this exact detection logic
    rather than reimplementing it, so this exists purely to avoid a cross-module
    import of a underscore-prefixed function."""
    return _find_candidate_equations(pages)


# --- Key equations (equation_service) ----------------------------------------
# The summary shows each key numbered equation as a crop of the PDF itself, so
# the equation never depends on the model; the model only writes the
# explanation next to it, and a failed explanation just says so.
_EXPLANATION_UNAVAILABLE = "Explanation unavailable — the AI model could not be reached. The equation image above is from the PDF itself."


def _prepare_equations(
    paper: UploadedPaper, structure: PaperStructure
) -> tuple[list[DetectedEquation], list[dict], str | None]:
    """Detect, choose and crop the key equations (no LLM). Best-effort: a
    detection failure leaves the rest of the summary intact and is reported in
    `equations_error` instead of failing the job."""
    equation_service.remove_equation_images(paper)  # a regenerate starts clean
    pdf_path = Path(paper.storage_path)
    try:
        chosen = equation_service.select_key_equations(equation_service.detect_equations(pdf_path), structure)
    except Exception as error:
        logger.exception("equation_detection_failed paper_id=%s", paper.id)
        return [], [], f"Equation detection failed: {error}"

    detected: list[DetectedEquation] = []
    entries: list[dict] = []
    for equation, section_index in chosen:
        image_available = True
        try:
            equation_service.render_equation_image(
                pdf_path, equation, equation_service.equation_image_path(paper, equation.number)
            )
        except Exception:
            logger.exception("equation_render_failed paper_id=%s number=%s", paper.id, equation.number)
            image_available = False
        detected.append(equation)
        entries.append(
            {
                "number": equation.number,
                "page": equation.page,
                "section_index": section_index,
                "section_title": structure.sections[section_index].title,
                "extracted_text": equation.text,
                "image_available": image_available,
                "explanation": None,
                "explanation_parts": None,
                "explanation_error": None,
            }
        )
    return detected, entries, None


def _explain_equation(paper_title: str, equation: DetectedEquation, entry: dict) -> None:
    """JSON explanation `{computes, symbols: [{symbol, meaning}], why}`, validated
    (symbols that don't occur in the equation's own text are dropped); one retry
    if the reply is unusable. Never raises: if the model can't be reached or
    never gives a usable answer, the entry carries `explanation_error` and the
    image is still shown."""
    messages = equation_service.explanation_messages(paper_title, entry["section_title"], equation)
    try:
        for _ in range(2):
            raw = generate_chat_completion(messages, json_mode=True, temperature=0.1)
            parts = equation_service.parse_explanation(raw.strip(), equation.text)
            if parts is not None:
                entry["explanation_parts"] = parts
                entry["explanation"] = equation_service.format_explanation(parts)
                return
        entry["explanation_error"] = "The model's explanation for this equation couldn't be read — try Regenerate."
    except LLMGenerationError as error:
        logger.warning("equation_explanation_failed number=%s error=%s", entry["number"], error)
        entry["explanation_error"] = _EXPLANATION_UNAVAILABLE


def _extract_methods(paper_title: str, section_summaries: list[dict]) -> list[str]:
    combined = "\n\n".join(
        f'{s["heading"]}: {s["summary"]}' for s in section_summaries if s.get("summary_source") != "empty"
    )
    try:
        raw_response = generate_chat_completion(
            [
                {"role": "system", "content": METHODS_SYSTEM_PROMPT},
                {"role": "user", "content": f'Paper title: "{paper_title}"\n\n{combined}'},
            ],
            json_mode=True,
        )
        parsed = json.loads(raw_response)
        methods = parsed.get("methods") or []
    except (LLMGenerationError, ValueError, TypeError) as error:
        logger.warning("methods_extraction_failed error=%s", error)
        return []

    return [m.strip() for m in methods if isinstance(m, str) and m.strip()][:MAX_METHODS]


# --- Sections ----------------------------------------------------------------
def _sample_evenly(text: str) -> str:
    """Evenly spaced windows covering the start, middle and end of a long
    section, cut at whitespace, joined with an elision marker."""
    if len(text) <= MAX_SECTION_PROMPT_CHARS:
        return text
    windows = MAX_SECTION_PROMPT_CHARS // SAMPLE_WINDOW_CHARS
    step = (len(text) - SAMPLE_WINDOW_CHARS) / (windows - 1)
    parts: list[str] = []
    for index in range(windows):
        start = int(index * step)
        end = min(len(text), start + SAMPLE_WINDOW_CHARS)
        if start > 0:
            space = text.find(" ", start)
            start = space + 1 if 0 <= space < start + 80 else start
        if end < len(text):
            space = text.rfind(" ", start, end)
            end = space if space > start + SAMPLE_WINDOW_CHARS // 2 else end
        parts.append(text[start:end].strip())
    return "\n[...]\n".join(parts)


def _without_heading(text: str, title: str) -> str:
    """Section text starts at its own heading (and the first section also holds
    the paper's title line); shown verbatim under that heading, both are noise."""
    words = [re.escape(word) for word in title.split()]
    match = re.search(r"\s+".join(words), text[:200], re.IGNORECASE) if words else None
    if match:
        rest = text[match.end() :].lstrip(" \n:.-—")
        if rest:
            return rest
    return text


def _page_label(page_start: int, page_end: int) -> str:
    return f"page {page_start}" if page_start == page_end else f"pages {page_start}-{page_end}"


def _summarize_section(index: int, section: PaperSection, text: str) -> dict:
    """One section's entry. `summary_source` is "llm", "verbatim" (too short to
    summarize — shown as written), "empty" (no extractable text) or "failed"
    (the model call failed; the rest of the summary still goes ahead)."""
    entry = {
        "index": index,
        "heading": section.title,
        "page_start": section.page_start,
        "page_end": section.page_end,
        "char_count": len(text),
        "summary": None,
        "summary_source": None,
    }
    if len(text) < _EMPTY_SECTION_CHARS:
        return {**entry, "summary": "No extractable text in this section.", "summary_source": "empty"}
    if len(text) <= VERBATIM_MAX_CHARS:
        return {**entry, "summary": " ".join(_without_heading(text, section.title).split()), "summary_source": "verbatim"}

    summary_text = _strip_preamble(
        generate_chat_completion(
            [
                {"role": "system", "content": SECTION_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f'Section: "{section.title}" ({_page_label(section.page_start, section.page_end)})\n\n{_sample_evenly(text)}',
                },
            ]
        )
    )
    return {**entry, "summary": summary_text or None, "summary_source": "llm" if summary_text else "failed"}


DIAGRAM_KEYS = ("mind_map", "research_flow", "method_flow")
_DIAGRAM_UNAVAILABLE = "This diagram couldn't be drawn because the AI model could not be reached, so the sections are listed in order instead."


def _diagram_sections(payload: dict) -> list[dict]:
    """The section dicts visual_map_service works on (its keys: title, summary,
    kind, subsections), from the outline + finished section summaries."""
    summaries = {s["index"]: s for s in payload["section_summaries"]}
    return [
        {
            "index": item["index"],
            "title": item["heading"],
            "kind": item["kind"],
            "page_start": item["page_start"],
            "page_end": item["page_end"],
            "subsections": item["subsections"],
            "summary": summaries.get(item["index"], {}).get("summary"),
            "summary_source": summaries.get(item["index"], {}).get("summary_source"),
        }
        for item in payload["outline"]
    ]


def _build_diagram(key: str, paper_title: str, page_count: int, sections: list[dict], texts: list[str]) -> dict:
    """One diagram. visual_map_service already turns any unusable reply into a
    fallback; this also covers the model being unreachable, so a diagram can
    never fail the summary — the sections are listed instead."""

    def call_json(messages: list[dict[str, str]]) -> str:
        # Default temperature, as on the branch where the diagram reliability was measured.
        return generate_chat_completion(messages, json_mode=True).strip()

    try:
        if key == "mind_map":
            return visual_map_service.build_mind_map(paper_title, page_count, sections, call_json)
        if key == "research_flow":
            return visual_map_service.build_research_flow(paper_title, page_count, sections, call_json)
        return visual_map_service.build_method_flow(paper_title, sections, dict(enumerate(texts)), call_json)
    except LLMGenerationError as error:
        logger.warning("diagram_failed type=%s error=%s", key, error)
        usable = [s for s in sections if s.get("summary") and s.get("summary_source") != "empty"]
        return {
            "type": key,
            "status": "fallback",
            "nodes": [],
            "edges": [],
            "items": [
                {"label": s["title"], "section_index": s["index"], "page_start": s["page_start"], "page_end": s["page_end"]}
                for s in usable
            ],
            "error": _DIAGRAM_UNAVAILABLE,
        }


def is_summary_current(structured: dict | None) -> bool:
    """A cached summary is served only if it's in the current format and the
    job that wrote it finished — sections are written progressively, so a
    partial payload from a running (or failed) job is never treated as cached."""
    return bool(structured) and structured.get("format_version") == SUMMARY_FORMAT_VERSION and bool(structured.get("complete"))


ProgressCallback = Callable[[dict], None]


def _generate_structured_summary(db: Session, paper: UploadedPaper, on_progress: ProgressCallback | None = None) -> dict:
    """Map-reduce over the paper's detected sections: one LLM call per section
    over its exact text (map), one call combining the section summaries into
    the overall summary (reduce), then equations and the methods list. When
    `on_progress` is given, the partial payload (complete=False, progress
    done/total, finished sections) is handed to it after every step."""
    pdf_path = Path(paper.storage_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"Stored PDF not found for paper {paper.id}: {pdf_path}")

    structure, full_text = extract_structure_with_text(pdf_path)
    if not structure.sections:
        raise ValueError(f"Paper {paper.id} has no extractable text")

    # Cropped before any LLM call, so the first progress write already has the
    # equation images — they show even if the model then turns out to be down.
    equations, equation_entries, equations_error = _prepare_equations(paper, structure)

    texts = [section_text(full_text, section) for section in structure.sections]
    payload: dict = {
        "format_version": SUMMARY_FORMAT_VERSION,
        "complete": False,
        "strategy": structure.strategy,
        # sections, overall summary, one explanation per equation, methods, three diagrams
        "progress": {"done": 0, "total": len(structure.sections) + 2 + len(equations) + len(DIAGRAM_KEYS)},
        "outline": [
            {
                "index": index,
                "heading": section.title,
                "kind": section.kind,
                "page_start": section.page_start,
                "page_end": section.page_end,
                "subsections": section.subsections,
            }
            for index, section in enumerate(structure.sections)
        ],
        "section_summaries": [],
        "overall_summary": None,
        "equations": equation_entries,
        "equations_error": equations_error,
        "methods": [],
        "visual_maps": None,
    }

    def advance() -> None:
        payload["progress"]["done"] += 1
        if on_progress:
            on_progress(payload)

    if on_progress:
        on_progress(payload)

    last_llm_error: LLMGenerationError | None = None
    for index, (section, text) in enumerate(zip(structure.sections, texts)):
        try:
            entry = _summarize_section(index, section, text)
        except LLMGenerationError as error:
            logger.warning("section_summary_failed heading=%r error=%s", section.title, error)
            last_llm_error = error
            entry = {
                "index": index,
                "heading": section.title,
                "page_start": section.page_start,
                "page_end": section.page_end,
                "char_count": len(text),
                "summary": None,
                "summary_source": "failed",
            }
        payload["section_summaries"].append(entry)
        advance()

    summarized = [s for s in payload["section_summaries"] if s["summary"] and s["summary_source"] != "empty"]
    if not summarized:
        if last_llm_error is not None:
            raise last_llm_error  # e.g. Ollama is down: report that, not a generic message
        raise ValueError(f"Could not summarize any section of paper {paper.id}")

    combined = "\n\n".join(
        f'{s["heading"]} ({_page_label(s["page_start"], s["page_end"])}): {s["summary"]}' for s in summarized
    )
    overall_summary = _strip_preamble(
        generate_chat_completion(
            [
                {"role": "system", "content": OVERALL_SYSTEM_PROMPT},
                {"role": "user", "content": f'Paper title: "{paper.title}"\n\nSection summaries:\n\n{combined}'},
            ]
        )
    )
    if not overall_summary:
        raise ValueError(f"LLM returned an empty overall summary for paper {paper.id}")
    payload["overall_summary"] = overall_summary
    advance()

    for equation, entry in zip(equations, equation_entries):
        _explain_equation(paper.title, equation, entry)
        advance()

    payload["methods"] = _extract_methods(paper.title, summarized)
    advance()

    # Drawn last, from the finished section summaries; each one appears as soon as it's done.
    payload["visual_maps"] = {}
    diagram_sections = _diagram_sections(payload)
    for key in DIAGRAM_KEYS:
        payload["visual_maps"][key] = _build_diagram(key, paper.title, structure.page_count, diagram_sections, texts)
        advance()

    payload["complete"] = True
    return payload


def start_summary_generation(paper_id: int) -> None:
    """Runs the full structured-summary pipeline for one paper and writes the
    result (or failure) back to the DB. Intended as a FastAPI BackgroundTask
    (many LLM calls per paper — one per section, one overall, one per equation,
    one for methods — so this must never block a request), same pattern as
    `processing_service.process_uploaded_paper`: the request-scoped DB session
    is gone by the time a background task runs, so this opens its own.

    The partial payload is written after every section, so the frontend's poll
    shows progress and sections as they finish; on failure, whatever finished
    stays in place next to the error.
    """
    db = SessionLocal()
    try:
        paper = db.get(UploadedPaper, paper_id)
        if paper is None:
            logger.warning("start_summary_generation: paper %s not found", paper_id)
            return

        def write_progress(payload: dict) -> None:
            # Reassign a copy so SQLAlchemy sees the JSONB change.
            paper.structured_summary = json.loads(json.dumps(payload))
            db.commit()

        try:
            structured = _generate_structured_summary(db, paper, on_progress=write_progress)
            paper.structured_summary = structured
            paper.summary_status = "ready"
            paper.summary_error = None
            paper.summary_generated_at = datetime.now(timezone.utc)
            db.commit()
        except Exception as error:
            logger.exception("summary_generation_failed paper_id=%s", paper_id)
            db.rollback()
            failed_paper = db.get(UploadedPaper, paper_id)
            if failed_paper is not None:
                failed_paper.summary_status = "failed"
                failed_paper.summary_error = (
                    f"The AI model is unavailable right now (is Ollama running?): {error}"
                    if isinstance(error, LLMGenerationError)
                    else str(error)
                )
                # The partial payload keeps the equation images; say plainly that
                # their explanations weren't written rather than leave them blank.
                partial = failed_paper.structured_summary or {}
                if partial.get("equations"):
                    failed_paper.structured_summary = {
                        **partial,
                        "equations": [
                            entry
                            if entry.get("explanation_parts") or entry.get("explanation_error")
                            else {**entry, "explanation_error": _EXPLANATION_UNAVAILABLE}
                            for entry in partial["equations"]
                        ],
                    }
                db.commit()
    finally:
        db.close()


def get_or_generate_summary(db: Session, paper: UploadedPaper, force: bool = False) -> tuple[str, bool]:
    """Back-compat shim for Phase 10's Compare mode, which calls this directly
    and synchronously (no background-task polling) and only needs the plain
    overall-summary text — `/papers/compare` keeps working against the new
    structured shape with zero changes on its side.

    Returns (overall_summary, was_cached). On a cache miss this runs the full
    structured pipeline synchronously rather than just the overall-summary
    step — slower than the old single-LLM-call Phase 3 version the first time,
    but the full result (outline, equations, methods included) gets cached, so
    a later visit to the paper's own Summary tab doesn't redo any of this work.
    """
    current = paper.structured_summary
    if is_summary_current(current) and not force:
        return current["overall_summary"], True

    if paper.processing_status != "ready":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Paper is not ready for summarization yet (status: {paper.processing_status})",
        )

    try:
        structured = _generate_structured_summary(db, paper)
    except LLMGenerationError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"The AI assistant is unavailable right now: {error}",
        ) from error

    paper.structured_summary = structured
    paper.summary_status = "ready"
    paper.summary_error = None
    paper.summary_generated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(paper)
    return structured["overall_summary"], False
