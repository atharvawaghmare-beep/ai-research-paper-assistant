from __future__ import annotations

import difflib
import json
import logging
import re
import threading
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.chat_message import ChatMessage
from app.models.chat_session import ChatSession
from app.models.document_chunk import DocumentChunk
from app.models.uploaded_paper import UploadedPaper
from app.services.citation_utils import extract_citations, format_context_excerpts
from app.services.concept_service import DIFFICULTY_INSTRUCTIONS
from app.services.llm_service import LLMGenerationError, generate_chat_completion, stream_chat_completion
from app.services.paper_structure_service import PaperStructure, extract_structure_with_text, section_text
from app.services.rag_service import MULTI_PAPER_INSTRUCTION, NO_CONTEXT_ANSWER
from app.services.research_brief_service import _normalize_for_match
from app.services.retrieval_service import RetrievedChunk, _sentence_windows, get_cross_encoder, retrieve_for_chat
from app.services.summary_service import SUMMARY_FORMAT_VERSION
from app.config.database import SessionLocal
from app.config.settings import get_settings
from app.services import retrieval_service

# Phase 23: the chat assistant. One orchestrator around the existing pieces —
# understand the question (one small JSON call), retrieve with the rewritten
# queries (retrieve_for_chat), add a "paper card" built from the app's own
# structured summary (no LLM), answer with an intent-specific prompt, then check
# in code that every number about the paper actually occurs in it. rag_service,
# concept_service and retrieve_chunks are untouched and keep serving their own
# callers; this module only imports from them.

logger = logging.getLogger("app.assistant")

INTENTS = ("paper_qa", "overview", "section", "concept", "equation", "results", "comparison", "chitchat")
LEVELS = ("beginner", "intermediate", "expert")
GENERAL_BACKGROUND_LABEL = "General background (not from this paper):"
MAX_QUERIES = 2
REMOVED_FIGURE_NOTE = "(a figure was removed because it isn't in the paper)"
NOT_COVERED_ANSWER = "The paper doesn't mention this."
# ms-marco cross-encoder score below which a "closest" passage is unrelated
# (measured on ResNet: its 8-GPU training passage scores +0.6 for "GPU used
# for training"; the best window for "programming language", a table of layer
# sizes, scores -8.5).
CLOSEST_PASSAGE_MIN_SCORE = -2.0

UNDERSTAND_PROMPT = (
    "You route questions for a research-paper chat assistant. Given the paper title(s), the paper's "
    "contents, the last turns of the conversation and the user's new message, reply with JSON only:\n"
    '{"intent": one of "paper_qa" (a specific question about the paper), "overview" (what the paper is '
    'about / summarize the whole paper), "section" (summarize or explain one section), "concept" (explain '
    'a concept or term, e.g. "explain X simply"), "equation" (what an equation means), "results" (results, '
    'datasets, metrics, numbers, limitations), "comparison" (compare with other work or papers), "chitchat" '
    '(greeting or thanks, nothing to look up),\n'
    '"queries": 1-3 search queries for finding the answer in the paper: fix typos, expand abbreviations, '
    'replace "our/this/the paper" with what is meant, and make a follow-up question standalone using the '
    "conversation,\n"
    '"section_ref": the section number or name the user refers to, or null,\n'
    '"equation_ref": the equation number the user refers to, or null,\n'
    '"level": "beginner", "intermediate" or "expert" — how simply to explain (default "intermediate")}'
)

SYSTEM_PROMPT = (
    "You are a research assistant answering questions about the paper(s) named below, using numbered sources: "
    "passages from the paper, tagged [S1], [S2], ..., and facts from the app's summary of the paper, tagged "
    "[P1], [P2], ....\n"
    "Rules:\n"
    "1. End every sentence about the paper with the tag of its source, e.g. [S2] or [P1][S3]. Never cite the "
    "paper's own reference numbers such as [12].\n"
    "2. Only state numbers, results, names and claims about the paper that are in the sources. Do not guess "
    "(no \"likely\" or \"probably\").\n"
    "3. If the sources don't answer the question, say \"The paper doesn't mention ...\" in one sentence; if a "
    "source is closely related, add what it says.\n"
    "4. Read the question generously: if the sources describe what the user most likely means, even under a "
    "different name, answer with that.\n"
    "5. Write the answer directly. Don't mention \"sources\", \"passages\", \"excerpts\" or \"context\", and "
    "don't explain how you answered."
)

GENERAL_BACKGROUND_RULE = (
    "6. You may add general background (definitions, intuition, a simple analogy) that is not from the paper. "
    f'If you do, put it at the end, after a line that says exactly "{GENERAL_BACKGROUND_LABEL}". Never put '
    "claims about this paper there."
)
NO_GENERAL_RULE = "6. Use only the sources; do not add outside knowledge."

INTENT_INSTRUCTIONS = {
    "paper_qa": "Answer the question from the passages and the summary facts.",
    "results": (
        "Answer exactly what is asked (only the limitations when asked about limitations, only the datasets "
        "when asked about datasets). Give numbers exactly as written, each with its own description from the "
        "source, and prefer the verified results in the summary facts. For a limitation, say whether the "
        "authors state it or it is only inferred."
    ),
    "overview": (
        "Give a short, clear overview of the paper: the problem, the approach, and the main results. Start "
        "from the summary facts and add passage details where useful."
    ),
    "section": (
        "Summarize the requested section clearly: its main points, then any subsection details and numbers. "
        "Use the section summary facts and the section's passages."
    ),
    "equation": (
        "Explain the equation: what it computes, what each symbol means and why it matters in the paper. "
        "Use the equation facts and passages; keep the symbols exactly as written."
    ),
    "comparison": (
        "Answer what the sources support. If the user wants a side-by-side comparison with another paper, "
        "mention that they can open the Compare page or start a chat with several papers."
    ),
}


BALANCED_COMPARISON_INSTRUCTION = (
    "Several papers are being compared; every source is labeled with the paper it comes from. Write the answer "
    "in exactly this shape, papers in the order listed:\n"
    '**"<exact title of paper 1>"**\n<2-4 sentences: what paper 1 itself says about the question>\n\n'
    '**"<exact title of paper 2>"**\n<2-4 sentences: what paper 2 itself says>\n\n'
    "**Key differences:**\n- <difference>\n- <difference>\n"
    "Write 'Key differences' only once, after all the papers. When the question is about results, errors, "
    "accuracy or performance, give each paper's own headline numbers from its 'Verified result' facts. "
    "In a paper's paragraph use only that paper's own "
    "sources: a number or dataset for a paper must come from that paper's 'Verified result' facts or its own "
    "passages. When one paper describes another paper (for example the DenseNet paper discussing ResNets), write "
    "'according to the <that> paper' instead of presenting it as the other paper's own result. If a paper's "
    "sources don't cover the question, say so for that paper in one sentence."
)
COMPARISON_REMOVED_NOTE = "(a statement was removed because it isn't in that paper)"
# Dataset/benchmark-like names checked per paper: acronyms (PASCAL, VOC, SVHN),
# names with a number (CIFAR-100) and CamelCase names (ImageNet). Model names
# ending in "Net"/"Nets" are not checked — papers name each other's models.
_COMPARE_TERM_RE = re.compile(r"\b(?:[A-Z]{3,}[A-Za-z0-9\-]*|[A-Za-z]+-\d+[A-Za-z0-9\-]*|[A-Z][a-z]+[A-Z][A-Za-z0-9\-]*)\b")
_COMPARE_HEADER_RE = re.compile(r'^\s*\*\*\s*"?(?P<name>[^*"]+?)"?\s*:?\s*\*\*\s*:?\s*$')
_TAG_RANGE_RE = re.compile(r"\[\s*([SP])(\d+)\s*[-–]\s*\1?(\d+)\s*\]")
_HERE_ARE_RE = re.compile(r"^\s*here (?:are|is) (?:the |my )?(?:answers?|comparison)[^:\n]*:\s*\n", re.I)


def _expand_tag_range(match: re.Match) -> str:
    kind, start, end = match.group(1), int(match.group(2)), int(match.group(3))
    if not 0 < end - start <= 10:
        return match.group(0)
    return "".join(f"[{kind}{n}]" for n in range(start, end + 1))


# A paper-title line that the tag repair gave a source tag ('**"Title"** [S5]').
_TAGGED_HEADER_RE = re.compile(r'^(\s*\*\*[^*\n]+\*\*\s*:?)\s*(?:\[[SP]\d+\]\s*)+$', re.M)
# Passages per paper in a balanced comparison (prompt stays within the context window).
_PER_PAPER_PASSAGES = {2: 4, 3: 3}


_HOW_MUCH_RE = re.compile(r"\bhow (much|many|large|big|fast|well)\b|\bby how\b|\bwhat (percentage|percent|fraction|ratio)\b", re.I)
HOW_MUCH_INSTRUCTION = (
    "The question asks for an amount: give every figure the sources state for it — the headline number "
    "(often a percentage, as in the abstract or the summary facts) first, then absolute values."
)
_LIMITATION_RE = re.compile(r"\blimitations?\b|\bweakness(es)?\b|\bdrawbacks?\b|\bshortcomings?\b", re.I)
LIMITATION_INSTRUCTION = (
    "The question asks about limitations: name each one explicitly as a limitation and say whether the "
    "authors state it or it is only inferred; if the paper states none, say so."
)


@dataclass
class Understanding:
    intent: str = "paper_qa"
    queries: list[str] = field(default_factory=list)
    section_ref: str | None = None
    equation_ref: int | None = None
    level: str = "intermediate"


@dataclass
class CardItem:
    text: str
    paper_id: int
    paper_title: str
    page_start: int
    page_end: int
    section_index: int | None = None


@dataclass
class AssistantResult:
    answer: str
    citations: list[dict]
    intent: str
    used_general_knowledge: bool
    suggested_questions: list[str]

    def metadata(self) -> dict:
        return {
            "intent": self.intent,
            "used_general_knowledge": self.used_general_knowledge,
            "suggested_questions": self.suggested_questions,
        }


# --- Per-user answer memory ------------------------------------------------------
# A user who asks a question they already asked about the same paper(s) gets
# their own earlier answer back instantly instead of a new model run. The
# memory is simply that user's chat history (no separate store): an earlier
# assistant message is reused only if it belongs to the same user, was written
# for the same papers in the same state (processing and summary timestamps),
# by the same assistant version, within MEMORY_MAX_AGE. Nothing is shared
# between users, and a first question always gets a fresh answer. Bump
# ASSISTANT_VERSION whenever prompts or checks change, so remembered answers
# are regenerated.
ASSISTANT_VERSION = "23.2"
if get_settings().chat_balanced_comparison:
    ASSISTANT_VERSION = "25.1"  # balanced multi-paper comparison prompt (switch off = "23.2", as before)
if get_settings().chat_search_question_scoring:
    ASSISTANT_VERSION += "+q"  # passages ranked against the user's question (different answers, so new memory)
MEMORY_MAX_AGE = timedelta(days=7)
_FOLLOW_UP_MAX_WORDS = 8


def _normalize_question(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def memory_key(question: str, history: list[tuple[str, str]]) -> str:
    """The question in normalised form; a short follow-up ("and its
    limitations?") is keyed together with the user question before it, so it is
    only reused in the same context."""
    key = _normalize_question(question)
    if history and len(question.split()) <= _FOLLOW_UP_MAX_WORDS:
        previous = next((content for role, content in reversed(history) if role == "user"), "")
        if previous:
            key = f"{_normalize_question(previous)} -> {key}"
    return key


def papers_fingerprint(papers: list[UploadedPaper]) -> str:
    """Changes whenever a paper is re-processed or its summary regenerated —
    both change what an answer can say."""
    parts = []
    for paper in sorted(papers, key=lambda p: p.id):
        processed = paper.processed_at.isoformat() if paper.processed_at else "-"
        summarized = paper.summary_generated_at.isoformat() if paper.summary_generated_at else "-"
        parts.append(f"{paper.id}:{processed}:{summarized}")
    return "|".join(parts)


def recall_answer(db: Session, user_id: int, papers: list[UploadedPaper], key: str) -> ChatMessage | None:
    """This user's most recent still-valid answer to the same question, if any."""
    meta = ChatMessage.message_metadata["assistant"]
    statement = (
        select(ChatMessage)
        .join(ChatSession, ChatMessage.session_id == ChatSession.id)
        .where(
            ChatSession.user_id == user_id,
            ChatMessage.role == "assistant",
            meta["memory_key"].astext == key,
            meta["fingerprint"].astext == papers_fingerprint(papers),
            meta["version"].astext == ASSISTANT_VERSION,
            ChatMessage.created_at >= datetime.now(timezone.utc) - MEMORY_MAX_AGE,
        )
        .order_by(ChatMessage.created_at.desc())
        .limit(1)
    )
    return db.scalar(statement)


def memory_metadata(papers: list[UploadedPaper], key: str) -> dict:
    return {"memory_key": key, "fingerprint": papers_fingerprint(papers), "version": ASSISTANT_VERSION}


# --- Paper knowledge (no LLM) -------------------------------------------------

_structure_cache: dict[tuple[int, str], tuple[PaperStructure, str]] = {}
_structure_lock = threading.Lock()


def _structure(paper: UploadedPaper) -> tuple[PaperStructure, str] | None:
    """The paper's detected sections + full text, cached per stored file (a
    paper's PDF never changes once uploaded)."""
    key = (paper.id, paper.storage_path)
    with _structure_lock:
        if key in _structure_cache:
            return _structure_cache[key]
    path = Path(paper.storage_path)
    if not path.exists():
        return None
    try:
        result = extract_structure_with_text(path)
    except Exception:  # a structure problem must never break chat
        logger.exception("assistant_structure_failed paper_id=%s", paper.id)
        return None
    with _structure_lock:
        _structure_cache[key] = result
    return result


def _current_summary(paper: UploadedPaper) -> dict | None:
    structured = paper.structured_summary or {}
    if structured.get("format_version") == SUMMARY_FORMAT_VERSION and structured.get("complete"):
        return structured
    return None


def _outline(paper: UploadedPaper) -> list[dict]:
    summary = _current_summary(paper)
    if summary:
        return summary.get("outline", [])
    structure = _structure(paper)
    if structure is None:
        return []
    return [
        {"index": i, "heading": s.title, "page_start": s.page_start, "page_end": s.page_end, "subsections": s.subsections}
        for i, s in enumerate(structure[0].sections)
    ]


def _pages(ref: dict | None, fallback: tuple[int, int]) -> tuple[int, int]:
    if ref and ref.get("page_start"):
        return ref["page_start"], ref.get("page_end") or ref["page_start"]
    return fallback


def _contents_line(outline: list[dict]) -> str:
    return "Contents: " + "; ".join(
        f'{o["heading"]} (p. {o["page_start"]}' + (f'-{o["page_end"]})' if o["page_end"] != o["page_start"] else ")")
        for o in outline
    )


def _paper_card(paper: UploadedPaper, compact: bool, comparison: bool = False) -> list[CardItem]:
    """What the app already knows about the paper, as citable facts: from the
    structured summary when it is current (research-brief results are already
    verified against the paper text), otherwise the abstract and contents."""
    outline = _outline(paper)
    last_page = max((o["page_end"] for o in outline), default=1)
    whole = (1, last_page)
    items: list[CardItem] = []

    def add(text: str, pages: tuple[int, int], section_index: int | None = None) -> None:
        text = " ".join(text.split())
        if text:
            items.append(CardItem(text, paper.id, paper.title, pages[0], pages[1], section_index))

    summary = _current_summary(paper)
    if summary is None:
        structure = _structure(paper)
        if structure is not None and structure[0].sections:
            first = structure[0].sections[0]
            add(f"Opening of the paper ({first.title}): {section_text(structure[1], first)[:1200]}", (first.page_start, first.page_end), 0)
        if outline and not compact:
            add(_contents_line(outline), whole)
        return items

    brief = summary.get("research_brief") or {}
    if brief.get("status") == "ok":
        abstract = next((o for o in outline if o["index"] == 0), None)
        add(f'TL;DR: {brief.get("tldr") or ""}', _pages(abstract, whole), 0 if abstract else None)
        for key, label in (("problem", "Problem"), ("gap", "Gap in prior work"), ("method", "Method")):
            ref = brief.get(key)
            if ref and ref.get("text"):
                add(f"{label}: {ref['text']}", _pages(ref, whole), ref.get("section_index"))
        for result in brief.get("key_results", []):
            add(f'Verified result: {result.get("description", "")} = {result["value"]}', _pages(result, whole), result.get("section_index"))
        if compact and comparison:
            # Balanced comparison (CHAT_BALANCED_COMPARISON): each paper's own
            # datasets and limitations too, so "which datasets / limitations of
            # each paper" is answered from each paper's own facts.
            if brief.get("datasets") or brief.get("metrics"):
                add(
                    f'Datasets: {", ".join(brief.get("datasets") or []) or "not named"}. Metrics: {", ".join(brief.get("metrics") or []) or "not named"}.',
                    whole,
                )
            for limitation in brief.get("limitations", []):
                origin = "stated by the authors" if limitation.get("stated_by_authors") else "inferred, not stated by the authors"
                add(f"Limitation ({origin}): {limitation['text']}", _pages(limitation, whole), limitation.get("section_index"))
        if compact:
            return items
        for contribution in brief.get("contributions", []):
            add(f"Contribution: {contribution['text']}", _pages(contribution, whole), contribution.get("section_index"))
        if brief.get("datasets") or brief.get("metrics"):
            add(
                f'Datasets: {", ".join(brief.get("datasets") or []) or "not named"}. Metrics: {", ".join(brief.get("metrics") or []) or "not named"}.',
                whole,
            )
        for limitation in brief.get("limitations", []):
            origin = "stated by the authors" if limitation.get("stated_by_authors") else "inferred, not stated by the authors"
            add(f"Limitation ({origin}): {limitation['text']}", _pages(limitation, whole), limitation.get("section_index"))
    elif summary.get("overall_summary"):
        add(f'Overview: {summary["overall_summary"][:1200]}', whole)
    if compact:
        return items
    if outline:
        add(_contents_line(outline), whole)
    if summary.get("methods"):
        add("Methods, models and datasets used: " + ", ".join(summary["methods"]), whole)
    for equation in summary.get("equations", [])[:5]:
        add(
            f'Equation ({equation["number"]}) on p. {equation["page"]}, in "{equation.get("section_title", "")}": {equation.get("extracted_text", "")}',
            (equation["page"], equation["page"]),
            equation.get("section_index"),
        )
    return items


def _find_section(outline: list[dict], ref: str | None, question: str) -> dict | None:
    candidates = [ref] if ref else []
    match = re.search(r"\bsection\s+([0-9]+(?:\.[0-9]+)?|[ivxlc]+\b|[a-z][\w\- ]{2,40})", question, re.IGNORECASE)
    if match:
        candidates.append(match.group(1))
    for candidate in candidates:
        candidate = str(candidate).strip().rstrip(".?!").lower()
        if not candidate:
            continue
        if re.fullmatch(r"[0-9]+|[ivxlc]+", candidate):
            for item in outline:
                if re.match(rf"\s*{re.escape(candidate)}(?:[.\s:)]|$)", item["heading"].lower()):
                    return item
            continue
        for item in outline:
            heading = re.sub(r"^\s*[\dIVXLC]+[.)]?\s*", "", item["heading"]).lower()
            if candidate in heading or (heading and heading in candidate):
                return item
    return None


def _section_items(paper: UploadedPaper, section: dict) -> list[CardItem]:
    summary = _current_summary(paper) or {}
    entry = next((s for s in summary.get("section_summaries", []) if s["index"] == section["index"]), None)
    pages = (section["page_start"], section["page_end"])
    items: list[CardItem] = []
    if entry and entry.get("summary"):
        items.append(CardItem(f'Summary of "{section["heading"]}": {entry["summary"]}', paper.id, paper.title, *pages, section["index"]))
    for sub in (entry or {}).get("subsections") or []:
        if sub.get("summary"):
            sub_pages = (sub.get("page_start") or pages[0], sub.get("page_end") or pages[1])
            items.append(CardItem(f'Summary of subsection "{sub["heading"]}": {sub["summary"]}', paper.id, paper.title, *sub_pages, section["index"]))
    return items


def _section_passages(db: Session, paper: UploadedPaper, section: dict, limit: int = 6) -> list[RetrievedChunk]:
    """Chunks inside the section's character range (same full-text
    coordinates chunking uses), spread over its start, middle and end."""
    structure = _structure(paper)
    if structure is None or section["index"] >= len(structure[0].sections):
        return []
    span = structure[0].sections[section["index"]]
    chunks = list(
        db.scalars(
            select(DocumentChunk)
            .where(
                DocumentChunk.paper_id == paper.id,
                DocumentChunk.character_start.is_not(None),
                DocumentChunk.character_start < span.char_end,
                DocumentChunk.character_end > span.char_start,
            )
            .order_by(DocumentChunk.chunk_index)
        )
    )
    if len(chunks) > limit:
        step = (len(chunks) - 1) / (limit - 1)
        chunks = [chunks[round(i * step)] for i in range(limit)]
    return [
        RetrievedChunk(c.id, c.paper_id, paper.title, c.chunk_index, c.content, c.page_start, c.page_end, 0.0, 0.0, 0.0, 0.0)
        for c in chunks
    ]


def _equation_items(paper: UploadedPaper, number: int) -> tuple[list[CardItem], str | None]:
    summary = _current_summary(paper) or {}
    equation = next((e for e in summary.get("equations", []) if e.get("number") == number), None)
    if equation is None:
        return [], None
    parts = equation.get("explanation_parts") or {}
    text = f'Equation ({number}) on p. {equation["page"]}, section "{equation.get("section_title", "")}". As extracted from the PDF: {equation.get("extracted_text", "")}.'
    if parts:
        symbols = "; ".join(f'{s["symbol"]} = {s["meaning"]}' for s in parts.get("symbols", []))
        text += f' What it computes: {parts.get("computes", "")} Symbols: {symbols or "none identified"}. Why it matters: {parts.get("why", "")}'
    item = CardItem(text, paper.id, paper.title, equation["page"], equation["page"], equation.get("section_index"))
    return [item], equation.get("extracted_text")


# --- Understanding the question -----------------------------------------------

_LEVEL_HINTS = (
    (re.compile(r"like i'?m (new|five|5|a beginner)|simpl[ey]|plain (english|words)|eli5|for (a )?beginners?|layman|easy", re.I), "beginner"),
    (re.compile(r"\b(in depth|in detail|technical(ly)?|expert|rigorous|formal(ly)?)\b", re.I), "expert"),
)
_EQUATION_RE = re.compile(r"\b(?:equation|eq\.?|formula)\s*\(?(\d{1,3})\)?", re.I)
_OVERVIEW_RE = re.compile(r"what (is|'s) (this|the) paper about|summari[sz]e (this|the) (paper|whole paper)|^summari[sz]e( it)?\??$|overview of (this|the) paper|tl;?dr", re.I)
_SECTION_RE = re.compile(r"\b(summari[sz]e|explain|what does|what is in)\b.*\bsection\b|\bsection\s+\d", re.I)
_CHITCHAT_RE = re.compile(r"^\s*(hi|hello|hey|thanks?|thank you|ok(ay)?|cool|great|bye|good (morning|evening))\b[\s!.]*$", re.I)


_vocab_cache: dict[tuple[int, ...], Counter] = {}
_WORD_RE = re.compile(r"[a-z]{5,}")


def _paper_vocabulary(db: Session, paper_ids: list[int]) -> Counter:
    key = tuple(sorted(paper_ids))
    if key not in _vocab_cache:
        counts: Counter = Counter()
        for content in db.scalars(select(DocumentChunk.content).where(DocumentChunk.paper_id.in_(paper_ids))):
            counts.update(_WORD_RE.findall(content.lower()))
        _vocab_cache[key] = counts
    return _vocab_cache[key]


def did_you_mean(query: str, vocabulary: Counter) -> str:
    """Replace a word that is spelled very much like a word the paper uses far
    more often ("evolution" vs "evaluation") by that word. Different forms of
    the same word (result/results) are left alone."""
    def fix(match: re.Match) -> str:
        word = match.group(0)
        lower = word.lower()
        if len(lower) < 5:
            return word
        own = vocabulary.get(lower, 0)
        frequent = [w for w, n in vocabulary.items() if n >= max(5, 3 * own + 1)]
        for candidate in difflib.get_close_matches(lower, frequent, n=3, cutoff=0.8):
            if candidate[0] == lower[0] and not (candidate.startswith(lower[:-2]) or lower.startswith(candidate[:-2])):
                return candidate
        return word

    return re.sub(r"[A-Za-z]+", fix, query)


def _history_text(history: list[tuple[str, str]]) -> str:
    turns = history[-4:]
    return "\n".join(f"{role}: {content[:400]}" for role, content in turns) or "(no earlier turns)"


def understand(papers: list[UploadedPaper], question: str, history: list[tuple[str, str]]) -> Understanding:
    """One small JSON-mode call, validated in code; any failure falls back to
    a plain question about the paper. A few unambiguous patterns (equation N,
    section N, "what is this paper about", greetings) are decided in code."""
    result = Understanding(queries=[question])
    outline = _outline(papers[0])
    try:
        raw = generate_chat_completion(
            [
                {"role": "system", "content": UNDERSTAND_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "Paper(s): " + "; ".join(f'"{p.title}"' for p in papers) + "\n"
                        + (_contents_line(outline)[:1500] + "\n" if outline else "")
                        + f"Conversation so far:\n{_history_text(history)}\n\nNew message: {question}"
                    ),
                },
            ],
            json_mode=True,
            temperature=0.0,
        )
        data = json.loads(raw)
        if isinstance(data, dict):
            if data.get("intent") in INTENTS:
                result.intent = data["intent"]
            queries = [" ".join(str(q).split())[:200] for q in (data.get("queries") or []) if isinstance(q, str) and q.strip()]
            if queries:
                result.queries = queries[:3]
            if data.get("section_ref") not in (None, "", "null"):
                result.section_ref = str(data["section_ref"])[:60]
            try:
                if data.get("equation_ref") is not None:
                    result.equation_ref = int(data["equation_ref"])
            except (TypeError, ValueError):
                pass
            if data.get("level") in LEVELS:
                result.level = data["level"]
    except (LLMGenerationError, ValueError, TypeError) as error:
        logger.warning("assistant_understand_fallback error=%s", error)

    # Code-side decisions for unambiguous wording.
    if _CHITCHAT_RE.match(question):
        result.intent = "chitchat"
    elif result.intent == "chitchat" and len(question.split()) > 6:
        result.intent = "paper_qa"  # a real question was misread as small talk
    equation = _EQUATION_RE.search(question)
    if equation:
        result.intent, result.equation_ref = "equation", int(equation.group(1))
    elif _OVERVIEW_RE.search(question.strip()):
        result.intent = "overview"
    elif _SECTION_RE.search(question) and result.intent not in ("equation",):
        result.intent = "section"
    for pattern, level in _LEVEL_HINTS:
        if pattern.search(question):
            result.level = level
            break
    if result.intent == "equation" and result.equation_ref is None:
        result.intent = "paper_qa"
    return result


# --- Answer checks -------------------------------------------------------------

_NUMBER_RE = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*(?:\s?%)?")
_MARKER_RE = re.compile(r"\[(?:S|P)\d+\]")
_SUMMARY_MARKER_RE = re.compile(r"\[P(\d+)\]")
_SENTENCE_RE = re.compile(
    r"(?<!\bFig\.)(?<!\bfig\.)(?<!\bEq\.)(?<!\beq\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bal\.)(?<!\bvs\.)(?<!\bSec\.)(?<!\bNo\.)"
    r"(?<=[.!?])\s+(?=[A-Z\[(*\"'])"
)
_META_SENTENCE_RE = re.compile(
    r"^\s*(\(?\**\s*(please\s+)?note\b|i hope (this|that) (explanation |answer )?helps|let me know if)", re.I
)
_META_CONTEXT_RE = re.compile(r"\b(provided|given) (context|excerpts?|passages?|sources?|information)\b|\bthe (excerpts|sources|passages) (do|does|don't|doesn't)\b", re.I)
_META_ANY_RE = re.compile(
    r"\b(provided|given) (passages?|sources?|summary facts|excerpts?|context)\b|\bsummary facts\b"
    r"|^\s*(so,?\s*)?(i'?ll|i will|let me) (answer|provide|try)\b|^\s*therefore,? i can only\b",
    re.I,
)
_LEADING_META_RE = re.compile(
    r"^\s*(based on|according to|from) (the )?(provided |given )?(context )?(excerpts?|passages?|sources?|context)( (from|of) [^,]{0,120})?,\s*", re.I
)


def _split_background(answer: str) -> tuple[str, str]:
    index = answer.lower().find(GENERAL_BACKGROUND_LABEL.lower().rstrip(":"))
    if index < 0:
        return answer, ""
    return answer[:index], answer[index:]


def _numbers(text: str) -> list[str]:
    return [m.group(0) for m in _NUMBER_RE.finditer(_MARKER_RE.sub(" ", text))]


def unsupported_numbers(answer: str, reference_text: str, question: str) -> list[str]:
    """Numbers in the answer's paper part that occur neither in the paper /
    its summary facts nor in the user's own question."""
    paper_part, _ = _split_background(answer)
    reference = _normalize_for_match(reference_text)
    asked = _normalize_for_match(question)
    missing = []
    for number in _numbers(paper_part):
        variants = {_normalize_for_match(number), _normalize_for_match(number.replace(",", "")), _normalize_for_match(number.rstrip("% "))}
        if number.startswith("0."):
            variants.add(_normalize_for_match(number[1:]))  # the paper writes ".95" for 0.95
        if not any(v and (v in reference or v in asked) for v in variants):
            missing.append(number)
    return sorted(set(missing))


def _drop_sentences_with(answer: str, numbers: list[str]) -> str:
    paper_part, background = _split_background(answer)
    kept = []
    removed = False
    for paragraph in paper_part.split("\n"):
        sentences = _SENTENCE_RE.split(paragraph)
        good = [s for s in sentences if not any(n in _numbers(s) for n in numbers)]
        removed |= len(good) != len(sentences)
        kept.append(" ".join(good))
    text = "\n".join(kept).strip()
    if removed:
        text = f"{text} {REMOVED_FIGURE_NOTE}".strip()
    return f"{text}\n\n{background.strip()}".strip() if background else text


_PAREN_TAG_RE = re.compile(r"\(\s*((?:[SP]\d+\s*[,;]?\s*)+)\)")
_LIST_TAG_RE = re.compile(r"\[\s*((?:[SP]\d+\s*[,;]\s*)+[SP]\d+)\s*\]")
_APOLOGY_RE = re.compile(
    r"^\s*((i apologi[sz]e|sorry|apologies)[^.\n]*[.!]\s*)?(here is|here's) (the|a|my) (revised|corrected|updated|new)[^:\n]*:\s*"
    r"|^\s*(i apologi[sz]e|sorry|apologies)[^.\n]*[.!]\s*",
    re.I,
)
_SPECULATION_RE = re.compile(
    r"\b(it can be inferred|can be inferred|it is likely|is likely (implemented|written|to have)|likely (implemented|written|used|run|trained)"
    r"|probably|presumably|it is possible that|may have been (implemented|written|used))\b",
    re.I,
)


def normalize_tags(answer: str) -> str:
    """"(S3)", "(P1, S2)" and "[S1, S2]" become "[S3]", "[P1][S2]", "[S1][S2]"."""
    def expand(match: re.Match) -> str:
        return "".join(f"[{tag}]" for tag in re.findall(r"[SP]\d+", match.group(1)))

    return _LIST_TAG_RE.sub(expand, _PAREN_TAG_RE.sub(expand, answer))


def tidy_tags(answer: str, question: str = "") -> str:
    """A line that only repeats the user's question goes; a tag on its own line
    joins the line above; "sentence. [S1]" becomes "sentence [S1]."; repeated
    identical tags collapse."""
    def bare(text: str) -> str:
        return re.sub(r"[\s?.:]+", " ", _MARKER_RE.sub("", text)).strip().lower()

    text = answer
    if question:
        text = "\n".join(line for line in text.split("\n") if bare(line) != bare(question))
    text = re.sub(r"[ \t]*\n+[ \t]*((?:\[[SP]\d+\][ \t]*)+)[ \t]*(?=\n|$)", r" \1", text)
    text = re.sub(r"([.!?])[ \t]+((?:\[[SP]\d+\][ \t]*)+)(?=\s|$)", lambda m: f" {m.group(2).strip()}{m.group(1)}", text)
    text = re.sub(r"(\[[SP]\d+\])(?:\s*\1)+", r"\1", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


_TERM_RE = re.compile(r"(?<![\w-])([A-Z][a-z]*[A-Z][A-Za-z0-9]*|[A-Z][a-z]{2,}[A-Za-z0-9]*)")
_LABEL_LINE_RE = re.compile(r"^\W*(answers?|sources?|based on|from|see|cited|citations?|references?)\b[\w\s,]{0,40}$", re.I)


def drop_unknown_terms(answer: str, reference_text: str, question: str) -> tuple[str, list[str]]:
    """A sentence in the paper part that names something capitalised which
    occurs nowhere in the paper, its summary facts or the question (a library,
    tool or dataset the model brought in, like "PyTorch") is dropped. The first
    word of a sentence is not checked."""
    reference = reference_text.lower()
    asked = question.lower()
    paper_part, background = _split_background(answer)
    unknown: list[str] = []
    paragraphs = []
    for paragraph in paper_part.split("\n"):
        kept = []
        for sentence in _SENTENCE_RE.split(paragraph):
            body = _MARKER_RE.sub(" ", sentence)
            words = body.split()
            terms = [t for t in _TERM_RE.findall(" ".join(words[1:])) if t.lower() not in reference and t.lower() not in asked]
            if terms:
                unknown.extend(terms)
                continue
            kept.append(sentence)
        paragraphs.append(" ".join(kept))
    text = "\n".join(paragraphs).strip()
    text = text or NOT_COVERED_ANSWER
    return (f"{text}\n\n{background.strip()}".strip() if background.strip() else text), sorted(set(unknown))


def drop_label_lines(answer: str) -> str:
    """Lines like "Answer based on [P1]" that only point at sources."""
    lines = [line for line in answer.split("\n") if not (_MARKER_RE.search(line) and _LABEL_LINE_RE.match(_MARKER_RE.sub("", line).strip()))]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def drop_speculation(answer: str) -> str:
    """Uncited sentences that guess about the paper ("it is likely written in
    Python") go — the paper part must only say what the paper says."""
    paper_part, background = _split_background(answer)
    paragraphs = []
    for paragraph in paper_part.split("\n"):
        sentences = _SENTENCE_RE.split(paragraph)
        paragraphs.append(" ".join(s for s in sentences if not (_SPECULATION_RE.search(s) and not _MARKER_RE.search(s))))
    text = "\n".join(paragraphs).strip()
    return f"{text}\n\n{background.strip()}".strip() if background.strip() else text


_ATTRIBUTION_STOPWORDS = {
    "this", "that", "with", "from", "they", "their", "which", "these", "those", "paper", "authors", "also",
    "than", "into", "such", "used", "uses", "using", "show", "shows", "based", "more", "each", "where", "when",
}


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z0-9\-]{3,}", text.lower()) if w not in _ATTRIBUTION_STOPWORDS}


def attribute_untagged(answer: str, passages: list[RetrievedChunk], items: list[CardItem]) -> str:
    """A sentence about the paper that the model left without a tag gets the
    tag of the source it clearly comes from — the most shared content words,
    at least 4 and at least half of the sentence's own — and stays untagged
    otherwise. Never applied to the general-background part."""
    paper_part, background = _split_background(answer)
    sources = [(f"[S{i}]", _content_words(p.content)) for i, p in enumerate(passages, start=1)]
    sources += [(f"[P{i}]", _content_words(item.text)) for i, item in enumerate(items, start=1)]
    if not sources:
        return answer
    paragraphs = []
    for paragraph in paper_part.split("\n"):
        out = []
        for sentence in _SENTENCE_RE.split(paragraph):
            words = _content_words(sentence)
            if _MARKER_RE.search(sentence) or len(words) < 4 or re.search(r"doesn't|does not|not (say|state|mention)", sentence, re.I):
                out.append(sentence)
                continue
            tag, shared = max(((t, len(words & w)) for t, w in sources), key=lambda x: x[1])
            if shared >= 4 and shared >= len(words) / 2:
                stripped = sentence.rstrip()
                body = stripped.rstrip(".!?:")
                sentence = f"{body} {tag}{stripped[len(body):]}"
            out.append(sentence)
        paragraphs.append(" ".join(out))
    text = "\n".join(paragraphs).strip()
    return f"{text}\n\n{background.strip()}".strip() if background.strip() else text


def fix_tags(answer: str, passages: list[RetrievedChunk], items: list[CardItem]) -> str:
    """A sentence whose tags point at the wrong source gets the tag of the
    source it clearly comes from instead: when its cited sources share
    (almost) nothing with it (fewer than 2 content words), or when another
    source shares at least 5 and twice as many — and that source covers 40%
    of the sentence's own content words."""
    paper_part, background = _split_background(answer)
    sources = {f"S{i}": _content_words(p.content) for i, p in enumerate(passages, start=1)}
    sources.update({f"P{i}": _content_words(item.text) for i, item in enumerate(items, start=1)})
    paragraphs = []
    for paragraph in paper_part.split("\n"):
        out = []
        for sentence in _SENTENCE_RE.split(paragraph):
            tags = re.findall(r"\[([SP]\d+)\]", sentence)
            words = _content_words(_MARKER_RE.sub(" ", sentence))
            if tags and len(words) >= 4:
                cited_best = max((len(words & sources.get(t, set())) for t in tags), default=0)
                best_tag, best = max(((t, len(words & w)) for t, w in sources.items()), key=lambda x: x[1], default=(None, 0))
                weak = cited_best < 2 and best >= 3 and best >= 0.4 * len(words)
                clearly_better = best >= 5 and best >= 2 * cited_best and best >= 0.4 * len(words)
                if best_tag and best_tag not in tags and (weak or clearly_better):
                    first = True

                    def swap(match: re.Match) -> str:
                        nonlocal first
                        if first:
                            first = False
                            return f"[{best_tag}]"
                        return ""

                    sentence = re.sub(r"\[[SP]\d+\]", swap, sentence)
            out.append(sentence)
        paragraphs.append(" ".join(out))
    text = "\n".join(paragraphs).strip()
    return f"{text}\n\n{background.strip()}".strip() if background.strip() else text


_NOT_COVERED_RE = re.compile(r"\b(doesn't|does not|don't|do not) (say|state|mention|specify|report|describe|discuss)|\bnot (mentioned|stated|specified|reported)\b", re.I)


def add_closest_content(answer: str, passages: list[RetrievedChunk], query: str) -> str:
    """When the answer says the paper doesn't cover the question and cites
    nothing, quote the closest passage (best ~3-sentence window by the
    cross-encoder), so the user always gets the nearest thing the paper says."""
    paper_part, _ = _split_background(answer)
    if not passages or _MARKER_RE.search(answer) or not _NOT_COVERED_RE.search(paper_part):
        return answer
    candidates = [(i, w) for i, p in enumerate(passages[:3], start=1) for w in _sentence_windows(p.content)]
    if not candidates:
        return answer
    scores = get_cross_encoder().predict([(query, w) for _, w in candidates])
    (position, window), score = max(zip(candidates, scores), key=lambda x: float(x[1]))
    if float(score) < CLOSEST_PASSAGE_MIN_SCORE:
        return answer
    window = re.sub(r"(?<=[a-z])- (?=[a-z])", "", window)  # words split across PDF lines ("imple- mentation")
    quote = window if len(window) <= 300 else window[:300].rsplit(" ", 1)[0] + "…"
    return f"{answer.rstrip()}\n\nWhat the paper does say (closest passage): \u201c{quote}\u201d [S{position}]"


def strip_meta(answer: str) -> str:
    """Remove notes about how the answer was produced ("Note: the answer only
    relies on the provided context…", "I hope this helps") and a leading
    "Based on the provided excerpts," opener."""
    paragraphs = []
    for paragraph in answer.strip().split("\n"):
        sentences = _SENTENCE_RE.split(paragraph)
        kept = [
            s
            for s in sentences
            if not (
                _META_SENTENCE_RE.match(s)
                or (_META_CONTEXT_RE.search(s) and re.match(r"^\s*\(?\**\s*(please\s+)?(note|keep in mind|remember)", s, re.I))
                or (_META_ANY_RE.search(s) and not _MARKER_RE.search(s))
            )
        ]
        paragraphs.append(" ".join(kept))
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(paragraphs)).strip()
    text = _APOLOGY_RE.sub("", text, count=1).lstrip()
    # A background label with nothing after it is dropped.
    paper_part, background = _split_background(text)
    if background and not background[len(GENERAL_BACKGROUND_LABEL) - 1 :].strip(" :\n*"):
        text = paper_part.rstrip()
    text = re.sub(r"^\s*(however|but|so|therefore|thus)\s*,\s*", "", text, count=1, flags=re.I)
    if text:
        text = text[0].upper() + text[1:]
    opener = _LEADING_META_RE.match(text)
    if opener and len(text) > opener.end() + 20:
        rest = text[opener.end():]
        text = rest[0].upper() + rest[1:]
    return text


# --- Suggestions ---------------------------------------------------------------

def suggested_questions(paper: UploadedPaper, intent: str, turn: int) -> list[str]:
    summary = _current_summary(paper) or {}
    outline = _outline(paper)
    pool: list[tuple[str, str]] = [
        ("overview", "Summarize this paper"),
        ("results", "What are the key results?"),
        ("paper_qa", "What problem does it solve?"),
        ("results", "What are the limitations?"),
    ]
    body = [o for o in outline if o.get("kind", "section") == "section"]
    if len(body) >= 3:
        pool.append(("section", f'Summarize "{body[len(body) // 2]["heading"]}"'))
    if summary.get("equations"):
        pool.append(("equation", f'What does equation ({summary["equations"][0]["number"]}) mean?'))
    if summary.get("methods"):
        pool.append(("concept", f'Explain {summary["methods"][0]} simply'))
    options = [text for kind, text in pool if kind != intent]
    if not options:
        return []
    start = turn % len(options)
    rotated = options[start:] + options[:start]
    return rotated[:3]


# --- The orchestrator ----------------------------------------------------------

def _format_card(items: list[CardItem], multi_paper: bool) -> str:
    lines = []
    for position, item in enumerate(items, start=1):
        pages = f"p.{item.page_start}" if item.page_start == item.page_end else f"pp.{item.page_start}-{item.page_end}"
        where = f'"{item.paper_title}" summary, {pages}' if multi_paper else f"summary of this paper, {pages}"
        lines.append(f"[P{position}] ({where}) {item.text}")
    return "\n".join(lines)


def _summary_citations(answer: str, items: list[CardItem]) -> list[dict]:
    citations = []
    for position in sorted({int(m) for m in _SUMMARY_MARKER_RE.findall(answer)}):
        if not 1 <= position <= len(items):
            continue
        item = items[position - 1]
        citations.append(
            {
                "marker": position,
                "kind": "summary",
                "chunk_id": None,
                "paper_id": item.paper_id,
                "paper_title": item.paper_title,
                "page_start": item.page_start,
                "page_end": item.page_end,
                "section_index": item.section_index,
                "snippet": item.text[:240],
            }
        )
    return citations


def _chitchat_answer(paper: UploadedPaper, suggestions: list[str]) -> str:
    examples = "\n".join(f"- {s}" for s in suggestions)
    return (
        f'Hi! I can answer questions about "{paper.title}": summarize it or any section, explain a concept '
        f"or an equation simply, and list its datasets, results and limitations, with page references.\n"
        f"For example:\n{examples}"
    )


def _start_early_retrieval(db: Session, paper_ids: list[int], question: str):
    """FAST_CHAT_RETRIEVAL: the user's own wording (spelling matched to the
    paper, exactly as answer_chat uses it below) is always one of the search
    queries, so its search can start while the model is still reading the
    question — the model runs on the GPU, the search on the CPU. Same function,
    same arguments, so the result is identical; it is only ready sooner."""
    query = did_you_mean(question, _paper_vocabulary(db, paper_ids)).strip()
    box: dict = {}

    def run() -> None:
        session = SessionLocal()
        try:
            box["result"] = retrieval_service.retrieve_chunks(
                session, paper_ids, query, top_k=retrieval_service._CHAT_CANDIDATES_PER_QUERY
            )
        except Exception:  # the normal path below simply searches again
            logger.exception("assistant_early_retrieval_failed")
        finally:
            session.close()

    thread = threading.Thread(target=run, name="chat-early-retrieval", daemon=True)
    thread.start()
    return query, thread, box


def _paper_for_header(name: str, papers: list[UploadedPaper]) -> int | None:
    letters = re.sub(r"[^a-z0-9]", "", name.lower())
    if len(letters) < 6:
        return None
    for paper in papers:
        title = re.sub(r"[^a-z0-9]", "", (paper.title or "").lower())
        if title and (letters in title or title in letters or title.startswith(letters[:24])):
            return paper.id
    return None


_DANGLING_START_RE = re.compile(r"^\s*(this|these|that|it|they|such)\b", re.I)


def check_comparison_attribution(
    answer: str,
    papers: list[UploadedPaper],
    references: dict[int, str],
    question: str,
    tag_sources: dict[str, tuple[int, str]] | None = None,
) -> tuple[str, list[str]]:
    """Balanced comparison only — every claim must belong to the paper it is
    told about. `references`: each paper's text + summary facts; `tag_sources`:
    "S3"/"P5" -> (paper id, source text).

    * Under a paper's title: a dataset/benchmark name or number that doesn't
      occur in THAT paper removes the sentence (the other paper's result
      presented as this one's, or an invented dataset). A correct sentence that
      cites only the other paper is re-pointed to this paper's own source that
      contains its names/numbers, or else labelled "According to the "<other>"
      paper". "According to the ..." sentences need their claim in a paper they cite.
    * Key differences: each bullet's names/numbers must occur in a paper it cites
      (or, uncited, in one of the papers).
    * A "This/It ..." sentence right after a removed one goes too (it would point
      at nothing)."""
    tag_sources = tag_sources or {}
    titles = {paper.id: paper.title for paper in papers}
    normalized = {pid: _normalize_for_match(text) for pid, text in references.items()}

    def claims_in(body: str, pids: set[int]) -> list[str]:
        """Names/numbers of `body` that occur in none of `pids`' text."""
        terms = [t for t in _COMPARE_TERM_RE.findall(body) if not re.search(r"Nets?(-\d+)?$", t)]
        missing = [t for t in terms if not any(_normalize_for_match(t) in normalized[pid] for pid in pids)]
        numbers = [n for n in _numbers(body) if n not in _numbers(question)]
        missing += [n for n in numbers if all(unsupported_numbers(n, references[pid], question) for pid in pids)]
        return missing

    current: int | None = None
    in_differences = False
    lines, removed = [], []
    for line in answer.split("\n"):
        header = _COMPARE_HEADER_RE.match(line)
        if header or "key difference" in line.lower():
            in_differences = "key difference" in line.lower()
            current = None if (in_differences or not header) else _paper_for_header(header.group("name"), papers)
            lines.append(line)
            continue
        if (current is None and not in_differences) or not line.strip():
            lines.append(line)
            continue
        kept: list[str] = []
        dropped_previous = False
        for sentence in _SENTENCE_RE.split(line):
            body = _MARKER_RE.sub("", sentence)
            if dropped_previous and _DANGLING_START_RE.match(re.sub(r"^[\s\-*•]+", "", body)):
                removed.append(f"{sentence.strip()[:120]} (follows a removed sentence)")
                continue
            dropped_previous = False
            tags = re.findall(r"\[([SP]\d+)\]", sentence)
            cited = {tag_sources[tag][0] for tag in tags if tag in tag_sources}
            if in_differences:
                missing = claims_in(body, cited or set(references))
            elif re.search(r"\baccording to the\b", sentence, re.I) and cited - {current}:
                missing = claims_in(body, cited)
            else:
                missing = claims_in(body, {current})
                if not missing and cited and current not in cited:
                    # The measured values (decimals, percentages) are the claim; years and
                    # names were already found in this paper's text.
                    numbers = _numbers(body)
                    needed = [n for n in numbers if "." in n or "%" in n] or numbers or _COMPARE_TERM_RE.findall(body)
                    own = [
                        tag for tag, (pid, source) in tag_sources.items()
                        if pid == current and all(_normalize_for_match(c) in _normalize_for_match(source) for c in needed)
                    ]
                    if own and needed:
                        # Same claim, cited to this paper's own source instead.
                        bare = re.sub(r"\s*\[[SP]\d+\]", "", sentence).rstrip()
                        end = bare[-1] if bare[-1:] in ".!?" else ""
                        sentence = f"{bare[:len(bare) - len(end)].rstrip()} [{own[0]}]{end}"
                    else:
                        other = next(iter(cited))
                        lead = sentence.lstrip()
                        sentence = f'According to the "{titles.get(other, "other")}" paper, {lead[:1].lower()}{lead[1:]}'
            if missing:
                removed.append(f"{sentence.strip()[:120]} (not supported: {missing})")
                dropped_previous = True
            else:
                kept.append(sentence)
        lines.append(" ".join(kept))
    # A paper whose every sentence was removed gets an honest line, not an empty heading.
    filled: list[str] = []
    for index, line in enumerate(lines):
        filled.append(line)
        header = _COMPARE_HEADER_RE.match(line)
        if header and "key difference" not in line.lower() and _paper_for_header(header.group("name"), papers):
            rest = next((later for later in lines[index + 1:] if later.strip()), "")
            if not rest or _COMPARE_HEADER_RE.match(rest) or "key difference" in rest.lower():
                filled.append("Nothing this paper itself states answers this question.")
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(filled)).strip()
    if removed:
        text = f"{text}\n\n{COMPARISON_REMOVED_NOTE}"
    return text, removed


def _emit(on_event, kind: str, **data) -> None:
    """Live progress for the chat stream endpoint; never allowed to break an answer."""
    if on_event is None:
        return
    try:
        on_event(kind, data)
    except Exception:
        logger.exception("assistant_emit_failed kind=%s", kind)


def answer_chat(
    db: Session,
    papers: list[UploadedPaper],
    question: str,
    history: list[tuple[str, str]],
    on_event=None,
) -> AssistantResult:
    """Answer one chat turn. `history` is [(role, content), ...], oldest first.

    `on_event(kind, data)` (optional, the chat stream endpoint only) receives
    "step" {label} as the work progresses, "token" {text} while the answer is
    written, and "reset" {} if that draft is about to be rewritten. Without it
    (every other caller) the answer is produced exactly as before."""
    anchor = papers[0]
    multi_paper = len(papers) > 1
    turn = len(history) // 2
    _emit(on_event, "step", label="Understanding your question...")
    # CHAT_BALANCED_COMPARISON: several papers are searched one by one below,
    # so the combined early search would go unused.
    balanced = multi_paper and get_settings().chat_balanced_comparison
    early = None
    if get_settings().fast_chat_retrieval and not balanced:
        try:
            early = _start_early_retrieval(db, [paper.id for paper in papers], question)
        except Exception:
            logger.exception("assistant_early_retrieval_not_started")
    plan = understand(papers, question, history)
    suggestions = suggested_questions(anchor, plan.intent, turn)
    logger.info("assistant_plan intent=%s queries=%s section=%s equation=%s level=%s", plan.intent, plan.queries, plan.section_ref, plan.equation_ref, plan.level)

    if plan.intent == "chitchat":
        return AssistantResult(_chitchat_answer(anchor, suggestions), [], "chitchat", False, suggestions)

    paper_ids = [paper.id for paper in papers]
    vocabulary = _paper_vocabulary(db, paper_ids)
    corrected = [did_you_mean(q, vocabulary) for q in (plan.queries[:1] or [question])]
    corrected_question = did_you_mean(question, vocabulary)
    if corrected_question != question or corrected != plan.queries[:1]:
        logger.info("assistant_did_you_mean %r -> %r / %r", plan.queries[:1], corrected, corrected_question)
    queries = list(dict.fromkeys([*corrected, corrected_question]))[:MAX_QUERIES]
    items: list[CardItem] = []
    extra_passages: list[RetrievedChunk] = []

    if plan.intent == "section" and not multi_paper:
        section = _find_section(_outline(anchor), plan.section_ref, question)
        if section is not None:
            items += _section_items(anchor, section)
            extra_passages = _section_passages(db, anchor, section)
            queries = [f'{section["heading"]} {plan.queries[0] if plan.queries else ""}'.strip()]
        else:
            plan.intent = "paper_qa"
    if plan.intent == "equation" and not multi_paper and plan.equation_ref is not None:
        equation_items, extracted = _equation_items(anchor, plan.equation_ref)
        items += equation_items
        queries = list(dict.fromkeys([f"equation ({plan.equation_ref}) {extracted or ''}".strip(), question]))[:MAX_QUERIES]

    for paper in papers:
        items += _paper_card(paper, compact=multi_paper or plan.intent in ("section", "equation"), comparison=balanced)

    _emit(on_event, "step", label="Searching the papers..." if multi_paper else "Searching the paper...")
    # CHAT_SEARCH_QUESTION_SCORING: rank passages against the user's own question.
    score_query = corrected_question if get_settings().chat_search_question_scoring else None
    if balanced:
        # Each paper's own passages, paper by paper (so they're numbered and read
        # grouped by paper) — a combined search let one paper fill every slot and
        # its text about the other paper stand in for that paper's own results.
        per_paper = _PER_PAPER_PASSAGES.get(len(papers), 2)
        passages = []
        for paper in papers:
            passages += retrieve_for_chat(db, [paper.id], queries, top_k=per_paper, score_query=score_query)[: per_paper + 1]
    else:
        precomputed = None
        if early is not None:
            early_query, thread, box = early
            thread.join()
            if "result" in box:
                precomputed = {early_query: box["result"]}
        passages = retrieve_for_chat(
            db, paper_ids, queries, top_k=6 if extra_passages else 8, precomputed=precomputed, score_query=score_query
        )
        seen = {p.chunk_id for p in extra_passages}
        passages = extra_passages + [p for p in passages if p.chunk_id not in seen]
        passages = passages[:10]
    if not passages and not items:
        return AssistantResult(NO_CONTEXT_ANSWER, [], plan.intent, False, suggestions)

    allow_background = plan.intent in ("concept", "equation")
    instructions = [SYSTEM_PROMPT, GENERAL_BACKGROUND_RULE if allow_background else NO_GENERAL_RULE]
    if plan.intent == "concept":
        instructions.append(
            "Explain the concept. First explain it the way this paper describes and uses it, with a source tag "
            "after every sentence. Then, only if it helps, add general background after the label line. "
            + DIFFICULTY_INSTRUCTIONS[plan.level]
        )
    elif balanced and plan.intent == "comparison":
        pass  # BALANCED_COMPARISON_INSTRUCTION below says how to compare (not "open the Compare page")
    else:
        instructions.append(INTENT_INSTRUCTIONS.get(plan.intent, INTENT_INSTRUCTIONS["paper_qa"]))
        if plan.level == "beginner":
            instructions.append(DIFFICULTY_INSTRUCTIONS["beginner"])
    # Question-specific wording, decided on the standalone question.
    asked = f"{question} {plan.queries[0] if plan.queries else ''}"
    if _HOW_MUCH_RE.search(asked):
        instructions.append(HOW_MUCH_INSTRUCTION)
    if _LIMITATION_RE.search(asked):
        instructions.append(LIMITATION_INSTRUCTION)
    if balanced:
        instructions.append(BALANCED_COMPARISON_INSTRUCTION)
    elif multi_paper:
        instructions.append(MULTI_PAPER_INSTRUCTION.strip())
    system_prompt = "\n".join(instructions)

    titles = "; ".join(f'"{p.title}"' for p in papers)
    sources = []
    if items:
        sources.append("Facts from the app's summary of the paper:\n" + _format_card(items, multi_paper))
    if passages:
        sources.append("Passages from the paper:\n" + format_context_excerpts(passages))
    # The question is shown with its spelling matched to the paper's own words
    # (did_you_mean); showing the original as well made the model argue about
    # the typo instead of answering.
    shown_question = corrected_question
    if history and len(question.split()) <= 8 and plan.queries and plan.queries[0].lower() != question.lower():
        # A short follow-up ("and its limitations?") is asked as its standalone
        # meaning; earlier answers are not passed, so they aren't repeated.
        shown_question = f'{plan.queries[0]} (the user\'s follow-up: "{question}")'
    user_content = (
        f"Paper(s): {titles}\n\n" + "\n\n".join(sources) + f"\n\nQuestion: {shown_question}\n\n"
        "Answer now. Put the tag of the source ([S#] or [P#]) at the end of each sentence about the paper."
    )

    # History reaches the answer only through the understanding step (which
    # makes a follow-up standalone): passing earlier answers made the model
    # repeat them instead of answering the new question.
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_content}]

    _emit(on_event, "step", label="Writing the answer...")
    if on_event is not None:
        # Same request with streaming on, so the words appear as they're
        # written; the full text then goes through exactly the same checks.
        raw_answer = stream_chat_completion(
            messages, temperature=0.0, on_token=lambda piece: _emit(on_event, "token", text=piece)
        )
    else:
        raw_answer = generate_chat_completion(messages, temperature=0.0)
    answer = drop_speculation(strip_meta(normalize_tags(raw_answer)))
    _emit(on_event, "step", label="Checking the numbers against the paper...")

    # Faithfulness guard: every number about the paper must occur in it.
    paper_text = "\n".join(
        db.scalars(select(DocumentChunk.content).where(DocumentChunk.paper_id.in_(paper_ids)))
    )
    reference = paper_text + "\n" + "\n".join(item.text for item in items)
    missing = unsupported_numbers(answer, reference, question)
    logger.info("assistant_faithfulness_check intent=%s numbers=%d unsupported=%s", plan.intent, len(_numbers(_split_background(answer)[0])), missing)
    if missing:
        _emit(on_event, "reset")
        _emit(on_event, "step", label="Rewriting: a number wasn't found in the paper...")
        retry = messages + [
            {"role": "assistant", "content": answer},
            {
                "role": "user",
                "content": (
                    f"These numbers are not in the paper: {', '.join(missing)}. Write the answer again using only "
                    "numbers that appear in the sources, with the same source tags. Reply with the answer only — "
                    "no apology and no preface."
                ),
            },
        ]
        answer = drop_speculation(strip_meta(normalize_tags(generate_chat_completion(retry, temperature=0.0))))
        missing = unsupported_numbers(answer, reference, question)
        logger.info("assistant_faithfulness_recheck unsupported=%s", missing)
        if missing:
            answer = _drop_sentences_with(answer, missing)

    answer = tidy_tags(fix_tags(attribute_untagged(answer, passages, items), passages, items), corrected_question)
    answer, unknown_terms = drop_unknown_terms(drop_label_lines(answer), reference, question)
    if unknown_terms:
        logger.info("assistant_unknown_terms_dropped %s", unknown_terms)
    if balanced:
        own_text: dict[int, list[str]] = {paper.id: [] for paper in papers}
        for pid, content in db.execute(select(DocumentChunk.paper_id, DocumentChunk.content).where(DocumentChunk.paper_id.in_(paper_ids))):
            own_text[pid].append(content)
        references = {
            paper.id: "\n".join(own_text[paper.id] + [item.text for item in items if item.paper_id == paper.id]) for paper in papers
        }
        answer = _TAGGED_HEADER_RE.sub(r"\1", answer)  # a title line is not a claim; no source tag on it
        answer = _TAG_RANGE_RE.sub(_expand_tag_range, answer)  # "[P12-P14]" -> "[P12][P13][P14]"
        answer = _HERE_ARE_RE.sub("", answer).strip()
        # [S#] = passages in order, [P#] = summary facts in order (as numbered in the prompt).
        tag_sources = {f"S{i}": (p.paper_id, p.content) for i, p in enumerate(passages, start=1)}
        tag_sources.update({f"P{i}": (item.paper_id, item.text) for i, item in enumerate(items, start=1)})
        answer, removed = check_comparison_attribution(answer, papers, references, question, tag_sources)
        if removed:
            logger.info("assistant_comparison_attribution_removed %s", removed)
    answer = add_closest_content(answer, passages, queries[0])
    citations = [{**c, "kind": "passage"} for c in extract_citations(answer, passages)]
    citations += _summary_citations(answer, items)
    _, background = _split_background(answer)
    return AssistantResult(answer, citations, plan.intent, bool(background.strip()), suggestions)
