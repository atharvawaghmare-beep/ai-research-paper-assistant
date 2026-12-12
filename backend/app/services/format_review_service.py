from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy.orm import Session

from app.config.database import SessionLocal
from app.models.uploaded_paper import UploadedPaper
from app.services import chunking_service, summary_service
from app.services.format_templates import FORMAT_REVIEW_VERSION, FORMAT_TEMPLATES, FormatTemplate, TemplateSection, get_template
from app.services.llm_service import LLMGenerationError, generate_chat_completion
from app.config.settings import get_settings

logger = logging.getLogger("app.format_review")
settings = get_settings()

# FORMAT_REVIEW_BETTER_SECTIONS (2026-11-26): a cached review records which
# section detector produced it, so switching re-runs the review once.
if settings.format_review_better_sections:
    FORMAT_REVIEW_VERSION = FORMAT_REVIEW_VERSION + 100

# A matched section's own word_range (currently only Abstract) already covers
# "too short"; Index Terms/Keywords is expected to be short by nature. Every
# other present section gets the generic near-empty check below.
_SKIP_NEAR_EMPTY_CHECK = {"abstract", "keywords"}
_MIN_SECTION_WORDS = 40

# A page-1 section (almost always the Abstract) is routinely followed, on that
# same page, by footnote-marker text (author-contribution notes, "Work done
# while at ...", the venue/arXiv line) rather than another detected heading —
# nothing in the plain-text extraction marks a paragraph boundary there, but a
# line starting with one of these footnote glyphs reliably marks where the
# actual section prose ends.
_FOOTNOTE_START_RE = re.compile(r"(?m)^\s*[∗†‡*]")

_CAPTION_RE = re.compile(r"(?m)^(Figure|Fig\.?|Table)\s+(\d+)\b", re.IGNORECASE)
_MAX_FIGURE_TABLE_FINDINGS = 5

# Only attempted when the reference list actually uses numbered-bracket style
# ("[12] Vaswani et al. ...") — an author-year paper ("(Smith et al., 2020)")
# has no reliable way to cross-check this way, so it's skipped silently rather
# than producing noisy false positives.
_REFERENCE_ENTRY_RE = re.compile(r"(?m)^\s*\[?(\d{1,3})\]?[.)]\s+\S")
_IN_TEXT_CITATION_RE = re.compile(r"\[(\d{1,3}(?:\s*,\s*\d{1,3})*)\]")
_MIN_REFERENCE_ENTRIES_FOR_CROSSCHECK = 3
_MAX_CITATION_FINDINGS = 5

FORMAT_FINDING_SYSTEM_PROMPT = (
    "You are reviewing one section of a research paper for a structural/quality "
    "check — NOT a missing-section or length check, those are already handled "
    "separately. Base your judgment only on the text provided; do not assume "
    "anything about sections you have not been shown, and do not invent a "
    "problem that isn't genuinely there just to have something to say. "
    "{question} "
    'Respond with JSON only: {{"issue": true or false, "message": "a specific, '
    'one-sentence description of the problem, or null if issue is false", '
    '"fix": "a concrete one-sentence suggestion to address it, or null if issue '
    'is false"}}.'
)

QUALITATIVE_QUESTIONS: dict[str, str] = {
    "abstract": (
        "Does this abstract state the paper's problem, its approach, AND a concrete "
        "result or contribution? Flag it only if one of these three is genuinely "
        "absent, not just brief."
    ),
    "introduction": (
        "Does the introduction state a clear problem statement or motivation — why "
        "this work matters? Flag it only if that's genuinely missing or so generic "
        "it could apply to almost any paper."
    ),
    "methodology": (
        "Is this methodology description detailed enough that another researcher "
        "could understand the actual approach taken (not necessarily reproduce "
        "every implementation detail)? Flag it only if key steps are vague or "
        "simply asserted with no explanation."
    ),
    "conclusion": (
        "Compare this conclusion against the paper's abstract, given as context. "
        "Does the conclusion introduce any new claim, result, or number that isn't "
        "already established by the abstract/rest of the paper? Flag it only if "
        "there's a genuinely new, unsupported claim — restating or elaborating on "
        "existing claims is fine."
    ),
}


def _match_sections(outline: list[dict], template: FormatTemplate) -> dict[str, dict | None]:
    """Greedily matches each template section to the first (in document order)
    outline heading whose text contains one of its aliases, consuming that
    outline entry so it can't also satisfy a different template section.
    Returns {section_id: {"heading", "page_start", "page_end"} | None}.
    """
    remaining: dict[str, TemplateSection] = {section.id: section for section in template.sections}
    matches: dict[str, dict | None] = {section.id: None for section in template.sections}

    for entry in outline:
        heading_lower = entry["heading"].strip().lower()
        matched_id = next(
            (section_id for section_id, section in remaining.items() if any(alias in heading_lower for alias in section.aliases)),
            None,
        )
        if matched_id:
            matches[matched_id] = {
                "heading": entry["heading"],
                "page_start": entry["page_start"],
                "page_end": entry["page_end"],
                # Exact section text, present only with the better section
                # detector (see _structure_outline); slice_section_text uses it.
                **({"text": entry["text"]} if "text" in entry else {}),
            }
            del remaining[matched_id]

    return matches


def _build_checklist(template: FormatTemplate, matches: dict[str, dict | None]) -> list[dict]:
    checklist = []
    for section in template.sections:
        match = matches.get(section.id)
        checklist.append(
            {
                "id": section.id,
                "name": section.name,
                "required": section.required,
                "present": match is not None,
                "heading": match["heading"] if match else None,
                "page_start": match["page_start"] if match else None,
                "page_end": match["page_end"] if match else None,
            }
        )
    return checklist


def _ordered_matches(matches: dict[str, dict | None]) -> list[dict]:
    """Matched sections in actual document order (by page_start) — used to find
    what immediately follows a given section, for trimming its text."""
    return sorted((match for match in matches.values() if match is not None), key=lambda match: match["page_start"])


def _next_match_after(match: dict, ordered: list[dict]) -> dict | None:
    index = ordered.index(match)
    return ordered[index + 1] if index + 1 < len(ordered) else None


def slice_section_text(pages_by_number: dict[int, str], match: dict, next_match: dict | None) -> str:
    """The section's own text, trimmed to start at its heading (so a page-1
    section doesn't pull in the title/author/affiliation block that precedes
    "Abstract" on the same page) and, when the following section starts on
    that same last page, to end before that next heading. Pages fully inside
    the range (not the first or last) are used whole — there's nothing else
    on them to trim around.
    """
    if "text" in match:
        return match["text"]  # exact text from paper_structure_service (better section detector)
    start_page, end_page = match["page_start"], match["page_end"]
    parts = []
    for page_number in range(start_page, end_page + 1):
        text = pages_by_number.get(page_number, "")
        if page_number == start_page:
            heading_index = text.find(match["heading"])
            if heading_index != -1:
                text = text[heading_index + len(match["heading"]) :]
        if page_number == end_page and next_match is not None and next_match["page_start"] == end_page:
            next_heading_index = text.find(next_match["heading"])
            if next_heading_index != -1:
                text = text[:next_heading_index]
        if page_number == end_page:
            footnote_match = _FOOTNOTE_START_RE.search(text)
            if footnote_match:
                text = text[: footnote_match.start()]
        parts.append(text)
    return "\n\n".join(parts).strip()


def _section_word_count(pages_by_number: dict[int, str], match: dict, next_match: dict | None) -> int:
    return len(slice_section_text(pages_by_number, match, next_match).split())


def _section_text(pages_by_number: dict[int, str], match: dict, next_match: dict | None, max_chars: int = 6000) -> str:
    return slice_section_text(pages_by_number, match, next_match)[:max_chars]


def _check_missing_and_order(template: FormatTemplate, matches: dict[str, dict | None]) -> list[dict]:
    findings = []
    for section in template.sections:
        if section.required and matches.get(section.id) is None:
            findings.append(
                {
                    "severity": "missing",
                    "section": section.name,
                    "page": None,
                    "message": f"Required section \"{section.name}\" was not found in the paper.",
                    "fix": f"Add a clearly labeled \"{section.name}\" section.",
                }
            )

    # Document order of the sections that WERE matched, by page position —
    # compared against the template's declared order_index to catch inversions.
    present = [(section, matches[section.id]) for section in template.sections if matches.get(section.id) is not None]
    present.sort(key=lambda pair: pair[1]["page_start"])
    for previous, current in zip(present, present[1:]):
        if current[0].order_index < previous[0].order_index:
            findings.append(
                {
                    "severity": "issue",
                    "section": current[0].name,
                    "page": current[1]["page_start"],
                    "message": f"\"{current[0].name}\" appears after \"{previous[0].name}\", but is conventionally expected before it.",
                    "fix": f"Consider moving \"{current[0].name}\" earlier, before \"{previous[0].name}\".",
                }
            )
    return findings


def _check_word_ranges(
    template: FormatTemplate, matches: dict[str, dict | None], pages_by_number: dict[int, str], ordered: list[dict]
) -> list[dict]:
    findings = []
    for section in template.sections:
        if section.word_range is None:
            continue
        match = matches.get(section.id)
        if match is None:
            continue
        min_words, max_words = section.word_range
        word_count = _section_word_count(pages_by_number, match, _next_match_after(match, ordered))
        if word_count < min_words:
            findings.append(
                {
                    "severity": "issue",
                    "section": section.name,
                    "page": match["page_start"],
                    "message": f"\"{section.name}\" is {word_count} words, shorter than the typical {min_words}-{max_words} word range.",
                    "fix": f"Expand \"{section.name}\" to cover the problem, approach, and result more fully.",
                }
            )
        elif word_count > max_words:
            findings.append(
                {
                    "severity": "issue",
                    "section": section.name,
                    "page": match["page_start"],
                    "message": f"\"{section.name}\" is {word_count} words, longer than the typical {min_words}-{max_words} word range.",
                    "fix": f"Tighten \"{section.name}\" to the essential problem, approach, and result.",
                }
            )
    return findings


def _check_near_empty_sections(
    template: FormatTemplate, matches: dict[str, dict | None], pages_by_number: dict[int, str], ordered: list[dict]
) -> list[dict]:
    findings = []
    for section in template.sections:
        if section.id in _SKIP_NEAR_EMPTY_CHECK:
            continue
        match = matches.get(section.id)
        if match is None:
            continue
        word_count = _section_word_count(pages_by_number, match, _next_match_after(match, ordered))
        if word_count < _MIN_SECTION_WORDS:
            findings.append(
                {
                    "severity": "issue",
                    "section": section.name,
                    "page": match["page_start"],
                    "message": f"\"{section.name}\" appears to be very short (~{word_count} words) for its role.",
                    "fix": f"Expand \"{section.name}\" with more detail, or confirm the heading was detected correctly.",
                }
            )
    return findings


def _check_figures_and_tables(pages: list[dict]) -> list[dict]:
    findings = []
    seen: set[tuple[str, str]] = set()
    full_text = "\n".join(page["text"] for page in pages)

    for page in pages:
        for match in _CAPTION_RE.finditer(page["text"]):
            label = "Figure" if match.group(1).lower().startswith("fig") else "Table"
            number = match.group(2)
            key = (label, number)
            if key in seen:
                continue
            seen.add(key)

            mention_pattern = rf"\b(?:Figure|Fig\.?)\s*{number}\b" if label == "Figure" else rf"\bTable\s*{number}\b"
            mention_count = len(re.findall(mention_pattern, full_text, re.IGNORECASE))
            if mention_count <= 1:  # only the caption itself
                findings.append(
                    {
                        "severity": "issue",
                        "section": label,
                        "page": page["page_number"],
                        "message": f"{label} {number} is captioned but never referenced elsewhere in the text.",
                        "fix": f'Reference it explicitly in the body (e.g. "as shown in {label} {number}"), or remove it if unused.',
                    }
                )
            if len(findings) >= _MAX_FIGURE_TABLE_FINDINGS:
                return findings
    return findings


def _check_citations(
    matches: dict[str, dict | None], pages_by_number: dict[int, str], pages: list[dict], ordered: list[dict]
) -> list[dict]:
    references_match = matches.get("references")
    if references_match is None:
        return []  # can't cross-check without a located reference list

    reference_text = _section_text(
        pages_by_number, references_match, _next_match_after(references_match, ordered), max_chars=50_000
    )
    reference_numbers = {int(n) for n in _REFERENCE_ENTRY_RE.findall(reference_text)}
    if len(reference_numbers) < _MIN_REFERENCE_ENTRIES_FOR_CROSSCHECK:
        return []  # not a numbered-bracket reference style (or too few to be confident) — skip rather than guess

    body_pages = [page for page in pages if not (references_match["page_start"] <= page["page_number"] <= references_match["page_end"])]
    body_text = "\n".join(page["text"] for page in body_pages)
    cited_numbers: set[int] = set()
    for match in _IN_TEXT_CITATION_RE.finditer(body_text):
        for part in match.group(1).split(","):
            part = part.strip()
            if part.isdigit():
                cited_numbers.add(int(part))

    findings = []
    for number in sorted(cited_numbers - reference_numbers)[:_MAX_CITATION_FINDINGS]:
        findings.append(
            {
                "severity": "issue",
                "section": "Citations",
                "page": None,
                "message": f"In-text citation [{number}] has no matching entry in the reference list.",
                "fix": "Add the missing reference entry, or correct the citation number if it's a typo.",
            }
        )
    for number in sorted(reference_numbers - cited_numbers)[:_MAX_CITATION_FINDINGS]:
        findings.append(
            {
                "severity": "suggestion",
                "section": "References",
                "page": references_match["page_start"],
                "message": f"Reference [{number}] is listed but never cited in the body text.",
                "fix": "Cite it where relevant, or remove it if it isn't actually used.",
            }
        )
    return findings


def _check_equation_numbering(pages: list[dict]) -> list[dict]:
    candidates = summary_service.find_equation_candidates(pages)
    numbered = [c for c in candidates if c[2] == "numbered"]
    heuristic = [c for c in candidates if c[2] == "heuristic"]
    if not numbered or not heuristic:
        return []  # either none detected, or every detected equation agrees on style — nothing inconsistent to report

    return [
        {
            "severity": "suggestion",
            "section": "Equations",
            "page": heuristic[0][0],
            "message": f"Equations are not consistently numbered — {len(heuristic)} equation(s) have no visible numbering while {len(numbered)} do.",
            "fix": "Number every displayed equation consistently (e.g. with a trailing \"(N)\"), or confirm this is intentional for inline expressions.",
        }
    ]


def _run_llm_checks(
    template: FormatTemplate, matches: dict[str, dict | None], pages_by_number: dict[int, str], ordered: list[dict]
) -> list[dict]:
    findings: list[dict] = []
    abstract_match = matches.get("abstract")
    abstract_text = (
        _section_text(pages_by_number, abstract_match, _next_match_after(abstract_match, ordered)) if abstract_match else ""
    )

    for section_id, question in QUALITATIVE_QUESTIONS.items():
        match = matches.get(section_id)
        if match is None:
            continue  # already flagged as missing by the deterministic check

        section_text = _section_text(pages_by_number, match, _next_match_after(match, ordered))
        if not section_text.strip():
            continue

        user_content = f"Section text:\n\n{section_text}"
        if section_id == "conclusion" and abstract_text:
            user_content = f"Abstract (context):\n\n{abstract_text}\n\n---\n\nConclusion:\n\n{section_text}"

        try:
            raw_response = generate_chat_completion(
                [
                    {"role": "system", "content": FORMAT_FINDING_SYSTEM_PROMPT.format(question=question)},
                    {"role": "user", "content": user_content},
                ],
                json_mode=True,
                temperature=0.2,
            )
            parsed = json.loads(raw_response)
            if not parsed.get("issue"):
                continue
            message = str(parsed.get("message") or "").strip()
            if not message:
                continue
            fix = parsed.get("fix")
            fix = str(fix).strip() if fix else None
        except (LLMGenerationError, ValueError, TypeError) as error:
            logger.warning("format_review_llm_check_failed section=%s error=%s", section_id, error)
            continue

        template_section = next(section for section in template.sections if section.id == section_id)
        findings.append(
            {
                "severity": "suggestion",
                "section": template_section.name,
                "page": match["page_start"],
                "message": message,
                "fix": fix,
            }
        )

    return findings


_SEVERITY_RANK = {"missing": 0, "issue": 1, "suggestion": 2}


# --- Better section detection (switch: FORMAT_REVIEW_BETTER_SECTIONS) --------
# The older outline detector (chunking_service.extract_outline_and_pages) missed
# numbered chapters in Word/IEEE-style reports — the team report's chapters II,
# III, V and VI, so "Related Work"/"Results"/"Conclusion" were reported missing
# — and listed body sentences as sections on ResNet/DenseNet. The summary's
# detector (paper_structure_service) finds them correctly, with each section's
# exact text. It deliberately leaves out the reference list, so References are
# located separately below. Slide decks and papers without detected headings
# keep the old detector.

_REFERENCES_LINE_RE = re.compile(r"(?im)^[ \t]*(?:[IVXLC]+\.?|\d+\.?)?[ \t]*(references|bibliography)[ \t]*$")
_APPENDIX_LINE_RE = re.compile(r"(?im)^[ \t]*(?:[A-Z]\.?|[IVXLC]+\.?|\d+\.?)?[ \t]*(appendix|appendices)\b")


_FRONT_MATTER_TAIL_RE = re.compile(r"(?im)^[ \t]*(index terms|keywords|key words|impact statement|ccs concepts)[ \t]*[—–:\-]")
_KEYWORDS_LABEL_RE = re.compile(r"(?im)^[ \t]*(index terms|keywords|key words)[ \t]*[—–:\-]")


def _letters(text: str) -> str:
    return re.sub(r"[^a-z]", "", text.lower())


def _without_heading(text: str, title: str) -> str:
    """Section text after its own heading. Section text can start a few lines
    before the heading (a paper's title line before "Abstract"), and IEEE puts
    the heading inline ("Abstract—Students and ...")."""
    letters = _letters(title)
    if not letters:
        return text
    lines = text.split("\n")
    for index, line in enumerate(lines[:6]):
        if _letters(line) == letters:
            return "\n".join(lines[index + 1:]).strip()
        inline = re.match(rf"^\s*{re.escape(title.strip())}\s*[—–:.\-]\s*", line, re.IGNORECASE)
        if inline and line[inline.end():].strip():
            return "\n".join([line[inline.end():], *lines[index + 1:]]).strip()
    return text


def _find_references(pages: list[dict], from_page: int) -> dict | None:
    """The reference list: its heading line (on or after the last body section's
    first page), its pages and its text, up to an appendix heading if one follows."""
    for index, page in enumerate(pages):
        if page["page_number"] < from_page:
            continue
        heading = _REFERENCES_LINE_RE.search(page["text"])
        if heading is None:
            continue
        parts = [page["text"][heading.end():]]
        page_end = page["page_number"]
        for later in pages[index + 1:]:
            appendix = _APPENDIX_LINE_RE.search(later["text"])
            if appendix:
                if appendix.start() > 0:
                    parts.append(later["text"][: appendix.start()])
                    page_end = later["page_number"]
                break
            parts.append(later["text"])
            page_end = later["page_number"]
        appendix_same_page = _APPENDIX_LINE_RE.search(parts[0])
        if appendix_same_page:
            parts = [parts[0][: appendix_same_page.start()]]
            page_end = page["page_number"]
        return {
            "heading": heading.group(0).strip(),
            "page_start": page["page_number"],
            "page_end": page_end,
            "text": "\n\n".join(parts).strip(),
        }
    return None


def _structure_outline(pdf_path: Path, pages: list[dict]) -> list[dict] | None:
    """Outline entries (heading, pages, exact text) from paper_structure_service,
    plus the reference list; None means "use the old detector"."""
    from app.services.paper_structure_service import extract_structure_with_text, section_text

    try:
        structure, full_text = extract_structure_with_text(pdf_path)
    except Exception:  # never fail a review over the detector — fall back
        logger.exception("format_review_structure_failed path=%s", pdf_path)
        return None
    if not structure.sections or structure.strategy in ("slide_groups", "page_groups"):
        return None

    first_page = structure.sections[0].page_start
    outline = []
    for section in structure.sections:
        raw = _without_heading(section_text(full_text, section), section.title)
        text = raw
        if section.page_start == first_page:
            # Same trim as slice_section_text: on the first page, footnote text
            # (author notes, "Work done while at ...") follows the prose.
            footnote = _FOOTNOTE_START_RE.search(text)
            if footnote:
                text = text[: footnote.start()].strip()
        keywords = None
        if _letters(section.title) == "abstract":
            # IEEE front matter: the abstract is followed (with no heading the
            # detector treats as a section) by "Index Terms—"/"Keywords:" and
            # sometimes an "Impact Statement—" paragraph — not part of the
            # abstract. Index Terms/Keywords become their own entry, so the IEEE
            # template's "Index Terms / Keywords" section is found.
            tail = _FRONT_MATTER_TAIL_RE.search(text)
            if tail:
                text = text[: tail.start()].strip()
            label = _KEYWORDS_LABEL_RE.search(raw)
            if label:
                after = raw[label.end():]
                following = _FRONT_MATTER_TAIL_RE.search(after)
                keywords = {
                    "heading": label.group(1),
                    "page_start": section.page_end,
                    "page_end": section.page_end,
                    "text": (after[: following.start()] if following else after).strip(),
                }
        outline.append({"heading": section.title, "page_start": section.page_start, "page_end": section.page_end, "text": text})
        if keywords is not None:
            outline.append(keywords)

    references = _find_references(pages, structure.sections[-1].page_start)
    if references is not None:
        outline.append(references)
    return outline


_EXTRA_ALIASES = {"related_work": ("literature",)}  # "II. LITERATURE WORK", "Literature Survey"


def _with_extra_aliases(template: FormatTemplate) -> FormatTemplate:
    """Same template with a few more accepted heading names (better-sections switch only)."""
    from dataclasses import replace

    sections = tuple(
        replace(section, aliases=section.aliases + _EXTRA_ALIASES.get(section.id, ())) for section in template.sections
    )
    return replace(template, sections=sections)


def _infer_methodology(matches: dict[str, dict | None], outline: list[dict]) -> None:
    """Better-sections switch only. Many papers title their method chapter by
    the method's own name ("3. Deep Residual Learning", "3. DenseNets"), so no
    alias matches. When Methodology is unmatched but the sections around it are
    found, the first unmatched chapter after Introduction/Related Work and
    before Results is taken as the Methodology (the checklist shows which)."""
    if "methodology" not in matches or matches["methodology"] is not None:
        return

    def position(match: dict | None) -> int | None:
        if match is None:
            return None
        return next(
            (i for i, entry in enumerate(outline) if entry["heading"] == match["heading"] and entry["page_start"] == match["page_start"]),
            None,
        )

    before = [p for p in (position(matches.get("introduction")), position(matches.get("related_work"))) if p is not None]
    after = position(matches.get("results"))
    if not before or after is None:
        return
    taken = {position(match) for match in matches.values() if match is not None}
    for index in range(max(before) + 1, after):
        if index not in taken:
            entry = outline[index]
            matches["methodology"] = {
                "heading": entry["heading"],
                "page_start": entry["page_start"],
                "page_end": entry["page_end"],
                **({"text": entry["text"]} if "text" in entry else {}),
            }
            return


def _run_review(db: Session, paper: UploadedPaper, template_id: str) -> dict:
    template = get_template(template_id)
    if settings.format_review_better_sections:
        template = _with_extra_aliases(template)
    pdf_path = Path(paper.storage_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"Stored PDF not found for paper {paper.id}: {pdf_path}")

    outline, pages = chunking_service.extract_outline_and_pages(pdf_path)
    if not pages:
        raise ValueError(f"Paper {paper.id} has no extractable pages")

    outline_dicts = _structure_outline(pdf_path, pages) if settings.format_review_better_sections else None
    if outline_dicts is None:
        outline_dicts = [{"heading": section.heading, "page_start": section.page_start, "page_end": section.page_end} for section in outline]
    matches = _match_sections(outline_dicts, template)
    if settings.format_review_better_sections and "text" in (outline_dicts[0] if outline_dicts else {}):
        _infer_methodology(matches, outline_dicts)
    pages_by_number = {page["page_number"]: page["text"] for page in pages}
    ordered = _ordered_matches(matches)

    findings: list[dict] = []
    findings += _check_missing_and_order(template, matches)
    findings += _check_word_ranges(template, matches, pages_by_number, ordered)
    findings += _check_near_empty_sections(template, matches, pages_by_number, ordered)
    findings += _check_figures_and_tables(pages)
    findings += _check_citations(matches, pages_by_number, pages, ordered)
    findings += _check_equation_numbering(pages)
    findings += _run_llm_checks(template, matches, pages_by_number, ordered)

    findings.sort(key=lambda finding: _SEVERITY_RANK.get(finding["severity"], 3))

    return {
        "format_version": FORMAT_REVIEW_VERSION,
        "template_id": template.id,
        "template_name": template.name,
        "checklist": _build_checklist(template, matches),
        "findings": findings,
    }


def get_review_entry(paper: UploadedPaper, template_id: str) -> dict:
    metadata = paper.paper_metadata or {}
    reviews = metadata.get("format_review") or {}
    return reviews.get(template_id) or {}


def is_review_current(entry: dict) -> bool:
    return bool(entry) and entry.get("format_version") == FORMAT_REVIEW_VERSION and entry.get("status") == "ready"


def mark_review_generating(db: Session, paper: UploadedPaper, template_id: str) -> None:
    metadata = paper.paper_metadata or {}
    reviews = dict(metadata.get("format_review") or {})
    reviews[template_id] = {**(reviews.get(template_id) or {}), "status": "generating", "error": None}
    paper.paper_metadata = {**metadata, "format_review": reviews}
    db.commit()


def _translate_review_now(paper_id: int, template_id: str, lang: str, force: bool) -> None:
    """Translate a finished review's findings right away (fast path). Skipped
    when the review isn't ready, the translation is already current, or —
    unless `force` — another job is already translating it."""
    from app.services import translation_service  # translation_service imports this module

    db = SessionLocal()
    try:
        paper = db.get(UploadedPaper, paper_id)
        if paper is None:
            return
        entry = get_review_entry(paper, template_id)
        if not is_review_current(entry):
            return
        translation_entry = translation_service.get_review_translation_entry(paper, template_id, lang)
        if translation_service.is_review_translation_current(entry, translation_entry):
            return
        if translation_entry.get("status") == "generating" and not force:
            return
        translation_service.mark_translation_generating(db, paper, translation_service.review_translation_path(template_id, lang))
    finally:
        db.close()
    translation_service.start_review_translation_auto(paper_id, template_id, lang)


def start_format_review_generation_fast(paper_id: int, template_id: str, lang: str | None = None) -> None:
    """FAST_FORMAT_REVIEW (default on): runs the requested review exactly as
    start_format_review_generation() does, then (1) translates its findings
    immediately when a language was requested, instead of waiting for the
    panel's next poll to start that job, and (2) checks the paper against the
    other templates too (each only a few seconds), translating them as well
    when a language was requested — so switching templates in the panel finds
    a ready result. Set FAST_FORMAT_REVIEW=false to get only the requested
    review, as before."""
    start_format_review_generation(paper_id, template_id)
    if lang:
        _translate_review_now(paper_id, template_id, lang, force=True)

    for other_id in FORMAT_TEMPLATES:
        if other_id == template_id:
            continue
        db = SessionLocal()
        try:
            paper = db.get(UploadedPaper, paper_id)
            if paper is None:
                return
            entry = get_review_entry(paper, other_id)
            needs_review = not is_review_current(entry) and entry.get("status") != "generating"
            if needs_review:
                mark_review_generating(db, paper, other_id)
        finally:
            db.close()
        if needs_review:
            logger.info("format_review_prefetch paper_id=%s template=%s", paper_id, other_id)
            start_format_review_generation(paper_id, other_id)
        if lang:
            _translate_review_now(paper_id, other_id, lang, force=False)


def start_format_review_generation(paper_id: int, template_id: str) -> None:
    """Runs the full format-review pipeline for one (paper, template) pair and
    writes the result back to `paper_metadata['format_review'][template_id]`.
    Intended as a FastAPI BackgroundTask (several LLM calls), same pattern as
    `summary_service.start_summary_generation` — opens its own DB session since
    the request-scoped one is gone by the time a background task runs.
    """
    db = SessionLocal()
    try:
        paper = db.get(UploadedPaper, paper_id)
        if paper is None:
            logger.warning("start_format_review_generation: paper %s not found", paper_id)
            return

        try:
            result = _run_review(db, paper, template_id)
            metadata = paper.paper_metadata or {}
            reviews = dict(metadata.get("format_review") or {})
            reviews[template_id] = {
                **result,
                "status": "ready",
                "error": None,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            }
            paper.paper_metadata = {**metadata, "format_review": reviews}
            db.commit()
        except Exception as error:
            logger.exception("format_review_generation_failed paper_id=%s template=%s", paper_id, template_id)
            db.rollback()
            failed_paper = db.get(UploadedPaper, paper_id)
            if failed_paper is not None:
                metadata = failed_paper.paper_metadata or {}
                reviews = dict(metadata.get("format_review") or {})
                reviews[template_id] = {
                    **(reviews.get(template_id) or {}),
                    "status": "failed",
                    "error": str(error),
                }
                failed_paper.paper_metadata = {**metadata, "format_review": reviews}
                db.commit()
    finally:
        db.close()
