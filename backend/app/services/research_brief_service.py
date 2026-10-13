from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable

from app.services.paper_structure_service import PaperSection

logger = logging.getLogger("app.research_brief")

# The "research brief" at the top of a structured summary: what an examiner
# reads first — a one-line TL;DR, problem, gap, method, contributions, datasets
# and metrics, the headline results with their numbers, and limitations — each
# tied to the section (and pages) it comes from.
#
# Section summaries are too short to carry headline numbers (ResNet's summaries
# never mentioned its 3.57% top-5 error), so the brief is written from the
# paper's own text: the abstract, the end of the introduction (where
# contributions are usually listed), the conclusion, and every sentence in the
# results sections that reports a number. Everything the model returns is
# checked in code: a result is kept only if its number occurs verbatim in the
# paper, a dataset/metric only if it is named in the paper, and a limitation is
# labelled "stated by the authors" only if the paper itself says so.

MAX_CONTRIBUTIONS = 4
MAX_RESULTS = 4
MAX_LIMITATIONS = 3
MAX_NAMES = 8
MAX_TEXT_WORDS = 45
MAX_TLDR_WORDS = 50
MAX_RESULT_DESCRIPTION_WORDS = 18

_ABSTRACT_CHARS = 2_500
_INTRO_TAIL_CHARS = 2_500
_CONCLUSION_CHARS = 2_500
_RESULT_SENTENCES = 22
_RESULT_SENTENCE_CHARS = 3_800
_SUMMARY_CHARS = 450

BRIEF_SYSTEM_PROMPT = (
    "You write a research brief of one paper for an examiner, using ONLY the evidence given: "
    "numbered section summaries and excerpts quoted from the paper. Reply with a JSON object "
    "with exactly these keys:\n"
    '{"tldr": "one sentence (at most 35 words): what the paper does and its main result", '
    '"problem": {"text": "the problem the paper tackles, one sentence", "section": <number>}, '
    '"gap": {"text": "what existing work lacks, one sentence, or Not stated", "section": <number or null>}, '
    '"method": {"text": "the proposed approach, one sentence", "section": <number>}, '
    '"contributions": [{"text": "one contribution, one sentence", "section": <number>}], '
    '"datasets": ["dataset names exactly as written in the evidence"], '
    '"metrics": ["evaluation metric names exactly as written in the evidence"], '
    '"key_results": [{"value": "the number exactly as written, e.g. 3.57%", '
    '"description": "what that number measures, at most 15 words", "section": <number>}], '
    '"limitations": [{"text": "one limitation, one sentence", "section": <number>}]}\n'
    "Rules: section numbers refer to the numbered section list. key_results are the paper's "
    "headline findings (1-4), not motivating observations, and every value must be copied "
    "exactly from the evidence — never compute, round or invent a number. 2-4 contributions. "
    "0-3 limitations: prefer ones the authors state; an empty list is fine. Use only names "
    "and facts that appear in the evidence."
)

_INTRO_RE = re.compile(r"introduction|motivation|overview", re.IGNORECASE)
_CONCLUSION_RE = re.compile(r"conclu|discussion|summary|future|limitation", re.IGNORECASE)
_RESULTS_RE = re.compile(r"result|experiment|evaluation|benchmark|ablation|analysis|performance|comparison", re.IGNORECASE)
_NUMBER_RE = re.compile(r"\d")
_RESULT_CUE_RE = re.compile(
    r"%|×|\b\d+(?:\.\d+)?x\b|\b(?:accuracy|error|f1|bleu|rouge|map|auc|precision|recall|top-[15]|speed-?up|faster|"
    r"improv\w*|outperform\w*|reduc\w*|gain|lower|higher|state-of-the-art|sota|win|won|1st|first place|layers|"
    r"parameters|latency|throughput|score|rmse|mae|perplexity)\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")
_LIMITATION_CUE_RE = re.compile(
    r"limitation|limited|future work|drawback|shortcoming|fail|cannot|does not|do not|remain|challenge|"
    r"however|weakness|restrict|not yet|left for|open question|overfit\w*|worse|poor\w*|expensive|costly|"
    r"slower|sensitive|unclear|unstable",
    re.IGNORECASE,
)
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "their", "they", "which", "using", "used", "paper",
    "approach", "method", "results", "result", "show", "shows", "based", "more", "than", "such", "these", "have",
    "been", "also", "while", "when", "where", "only", "other", "between", "each", "both", "over", "under",
}


class BriefInvalid(ValueError):
    """The model's JSON doesn't describe a usable research brief."""


def _words(text: str) -> list[str]:
    return text.split()


def _clean(value: object) -> str:
    return " ".join(str(value or "").split()).strip(" ;")


def _limit_words(text: str, max_words: int) -> str:
    words = _words(text)
    return text if len(words) <= max_words else " ".join(words[:max_words]).rstrip(",;:") + "…"


def _normalize_for_match(text: str) -> str:
    """For checking that a value/name occurs in the paper: ligatures expanded,
    dashes/minus and multiplication signs unified, whitespace removed, lowercased."""
    replacements = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "−": "-", "–": "-", "—": "-", "×": "x"}
    for old, new in replacements.items():
        text = text.replace(old, new)
    return re.sub(r"\s+", "", text).lower()


def _content_words(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z0-9]{4,}", text.lower()) if word not in _STOPWORDS}


def _sentences(text: str) -> list[str]:
    flat = " ".join(text.split())
    return [sentence.strip() for sentence in _SENTENCE_SPLIT_RE.split(flat) if sentence.strip()]


def _evidence(sections: list[PaperSection], texts: list[str], summaries: dict[int, str]) -> str:
    """Numbered section list with summaries, then quoted excerpts: abstract,
    end of the introduction, conclusion, and sentences that report numbers."""
    listing = "\n".join(
        f"{position + 1}. {section.title} (pages {section.page_start}-{section.page_end})"
        + (f": {summaries[position][:_SUMMARY_CHARS]}" if summaries.get(position) else "")
        for position, section in enumerate(sections)
    )
    parts = [f"SECTIONS\n{listing}"]

    def first_matching(pattern: re.Pattern[str]) -> int | None:
        return next((i for i, s in enumerate(sections) if s.kind == "section" and pattern.search(s.title)), None)

    abstract = next((i for i, s in enumerate(sections) if s.kind == "front_matter" or "abstract" in s.title.lower()), None)
    if abstract is not None:
        parts.append(f"ABSTRACT (section {abstract + 1})\n{texts[abstract][:_ABSTRACT_CHARS]}")
    intro = first_matching(_INTRO_RE)
    if intro is not None:
        parts.append(f"END OF THE INTRODUCTION (section {intro + 1})\n{texts[intro][-_INTRO_TAIL_CHARS:]}")
    conclusions = [i for i, s in enumerate(sections) if s.kind == "section" and _CONCLUSION_RE.search(s.title)]
    if conclusions:
        last = conclusions[-1]
        parts.append(f"CONCLUSION (section {last + 1})\n{texts[last][:_CONCLUSION_CHARS]}")

    result_sections = [i for i, s in enumerate(sections) if s.kind == "section" and _RESULTS_RE.search(s.title)]
    if not result_sections:
        result_sections = [i for i, s in enumerate(sections) if s.kind == "section"]
    picked: list[str] = []
    seen: set[str] = set()
    total = 0
    for index in result_sections:
        for sentence in _sentences(texts[index]):
            if len(picked) >= _RESULT_SENTENCES or total >= _RESULT_SENTENCE_CHARS:
                break
            if not (_NUMBER_RE.search(sentence) and _RESULT_CUE_RE.search(sentence)) or not 30 <= len(sentence) <= 400:
                continue
            key = sentence[:80].lower()
            if key in seen:
                continue
            seen.add(key)
            picked.append(f"[section {index + 1}] {sentence}")
            total += len(sentence)
    if picked:
        parts.append("SENTENCES REPORTING NUMBERS\n" + "\n".join(picked))
    return "\n\n".join(parts)


def _section_ref(value: object, text: str, sections: list[PaperSection], texts: list[str]) -> dict:
    """{section_index, page_start, page_end} for a 1-based section number from
    the model; when it is missing/invalid, the section sharing the most content
    words with `text`; the whole paper (section_index None) if none does."""
    try:
        number = int(value)  # type: ignore[arg-type]
        if 1 <= number <= len(sections):
            section = sections[number - 1]
            return {"section_index": number - 1, "page_start": section.page_start, "page_end": section.page_end}
    except (TypeError, ValueError):
        pass
    words = _content_words(text)
    scores = [len(words & _content_words(f"{s.title} {t[:4000]}")) for s, t in zip(sections, texts)]
    best = max(range(len(sections)), key=lambda i: scores[i], default=None)
    if best is not None and scores[best] > 0:
        return {"section_index": best, "page_start": sections[best].page_start, "page_end": sections[best].page_end}
    last_page = sections[-1].page_end if sections else 1
    return {"section_index": None, "page_start": 1, "page_end": last_page}


def _statement(raw: object, sections: list[PaperSection], texts: list[str], required: bool) -> dict | None:
    if not isinstance(raw, dict):
        if required:
            raise BriefInvalid("problem/method must be objects with text and section")
        return None
    text = _clean(raw.get("text"))
    if not text or text.lower().rstrip(".") == "not stated":
        if required:
            raise BriefInvalid("problem/method text is empty")
        return None
    return {"text": _limit_words(text, MAX_TEXT_WORDS), **_section_ref(raw.get("section"), text, sections, texts)}


def _names(raw: object, paper_text: str) -> list[str]:
    """Dataset/metric names the paper actually mentions."""
    if not isinstance(raw, list):
        return []
    names: list[str] = []
    seen: set[str] = set()
    for item in raw:
        name = _clean(item)
        key = _normalize_for_match(name)
        if not name or len(name) > 60 or key in seen or key not in paper_text:
            continue
        seen.add(key)
        names.append(name)
    return names[:MAX_NAMES]


def _stated_by_authors(text: str, paper_sentences: list[str]) -> bool:
    """True when some sentence of the paper raises this limitation itself: it
    carries a limitation cue word and shares at least two content words."""
    words = _content_words(text)
    return any(
        _LIMITATION_CUE_RE.search(sentence) and len(words & _content_words(sentence)) >= 2 for sentence in paper_sentences
    )


def build_brief(data: dict, sections: list[PaperSection], texts: list[str], full_text: str) -> dict:
    """Validate the model's JSON into the stored brief (raises BriefInvalid)."""
    tldr = _clean(data.get("tldr"))
    if not tldr:
        raise BriefInvalid('"tldr" is empty')
    paper_text = _normalize_for_match(full_text)
    paper_sentences = _sentences(full_text)

    contributions: list[dict] = []
    for raw in data.get("contributions") or []:
        item = _statement(raw, sections, texts, required=False)
        if item and all(item["text"] != c["text"] for c in contributions):
            contributions.append(item)
    results: list[dict] = []
    dropped_results = 0
    for raw in data.get("key_results") or []:
        if not isinstance(raw, dict):
            continue
        value = _clean(raw.get("value"))
        description = _limit_words(_clean(raw.get("description")), MAX_RESULT_DESCRIPTION_WORDS)
        if not value or not description or not _NUMBER_RE.search(value):
            dropped_results += 1
            continue
        if _normalize_for_match(value) not in paper_text:
            # Not in the paper verbatim: computed, rounded or invented — dropped.
            dropped_results += 1
            continue
        if any(_normalize_for_match(value) == _normalize_for_match(r["value"]) for r in results):
            continue
        results.append({"value": value, "description": description, **_section_ref(raw.get("section"), f"{value} {description}", sections, texts)})
    limitations: list[dict] = []
    for raw in data.get("limitations") or []:
        item = _statement(raw, sections, texts, required=False)
        if item:
            limitations.append({**item, "stated_by_authors": _stated_by_authors(item["text"], paper_sentences)})

    return {
        "status": "ok",
        "tldr": _limit_words(tldr, MAX_TLDR_WORDS),
        "problem": _statement(data.get("problem"), sections, texts, required=True),
        "gap": _statement(data.get("gap"), sections, texts, required=False),
        "method": _statement(data.get("method"), sections, texts, required=True),
        "contributions": contributions[:MAX_CONTRIBUTIONS],
        "datasets": _names(data.get("datasets"), paper_text),
        "metrics": _names(data.get("metrics"), paper_text),
        "key_results": results[:MAX_RESULTS],
        "limitations": limitations[:MAX_LIMITATIONS],
        "dropped_results": dropped_results,
        "error": None,
    }


def generate_brief(
    paper_title: str,
    sections: list[PaperSection],
    texts: list[str],
    full_text: str,
    summaries: dict[int, str],
    call_json: Callable[[list[dict[str, str]]], str],
) -> dict:
    """One JSON call (one retry that says what was wrong). Never raises for a bad
    reply: returns a `status: "failed"` brief with the reason instead. Model
    connection errors (LLMGenerationError) propagate to the caller."""
    messages = [
        {"role": "system", "content": BRIEF_SYSTEM_PROMPT},
        {"role": "user", "content": f'Paper: "{paper_title}"\n\n{_evidence(sections, texts, summaries)}'},
    ]
    error = "no reply"
    for _ in range(2):
        raw = call_json(messages)
        try:
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise BriefInvalid("the reply is not a JSON object")
            return build_brief(data, sections, texts, full_text)
        except (ValueError, TypeError, KeyError) as problem:
            error = str(problem)
            messages = [
                *messages,
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"That reply can't be used: {error}. Reply again with corrected JSON only."},
            ]
    logger.info("research_brief_failed reason=%s", error)
    return failed_brief("The research brief couldn't be written reliably for this paper — try Regenerate.")


def failed_brief(message: str) -> dict:
    return {
        "status": "failed",
        "tldr": None,
        "problem": None,
        "gap": None,
        "method": None,
        "contributions": [],
        "datasets": [],
        "metrics": [],
        "key_results": [],
        "limitations": [],
        "dropped_results": 0,
        "error": message,
    }
