from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from sqlalchemy.orm import Session

from app.config.database import SessionLocal
from app.config.settings import get_settings
from app.models.uploaded_paper import UploadedPaper
from app.services import equation_service, format_review_service
from app.services.paper_structure_service import extract_structure_with_text, section_text

logger = logging.getLogger("app.translation")
settings = get_settings()

# Bumped whenever a cached translation entry's shape changes — same role as
# SUMMARY_FORMAT_VERSION / FORMAT_REVIEW_VERSION: a cached entry whose version
# doesn't match is treated as a cache miss and regenerated.
TRANSLATION_FORMAT_VERSION = 1  # format-review translations
# Phase 19: the summary payload changed shape (equation explanations are now
# {computes, symbols, why}) and section indexes now refer to
# paper_structure_service sections — separate versions so only those two
# caches are invalidated, not the format-review translations.
# 3 = Phase 20: diagram labels (visual_maps) are translated too.
# 4 = the research brief and per-subsection summaries are translated too.
SUMMARY_TRANSLATION_FORMAT_VERSION = 4
SECTION_TRANSLATION_FORMAT_VERSION = 2
# HINDI_TERM_FIXES (2026-11-26): a cached translation records whether the term
# fixes were applied, so turning the switch on or off re-translates it once
# instead of showing the other wording. Switch off = the versions above, exactly.
if settings.hindi_term_fixes:
    TRANSLATION_FORMAT_VERSION = 101
    SUMMARY_TRANSLATION_FORMAT_VERSION = 104
    SECTION_TRANSLATION_FORMAT_VERSION = 102

# Phase 18 language whitelist — same pattern as ARXIV_CATEGORIES, exposed via
# an endpoint so the frontend doesn't hardcode a second copy. Only Hindi has
# actually been tested end-to-end; per this phase's own instruction, a language
# is added here only once it's been verified, not just because the underlying
# model happens to support it.
SUPPORTED_LANGUAGES: dict[str, str] = {"hi": "Hindi"}
_NLLB_LANGUAGE_CODES: dict[str, str] = {"hi": "hin_Deva"}


def _get_translation_model():
    """Lazily loads the translation model once per process (cached on the
    settings-derived model name, so tests that swap settings still get a fresh
    model rather than a stale cached one from a previous name).

    Deliberately NOT routed through `llm_service`/Ollama: the chat model's
    Hindi output had real quality problems in testing — e.g. "state-of-the-art"
    came back as the nonsensical "राज्य-शीर्ष" instead of "अत्याधुनिक", and
    "generator"/"generated" were mistranslated as "पीढ़ी" (a generation of
    people). NLLB-200-distilled-600M, tried next on the exact same sentence,
    got both right and read naturally overall — so translation uses this
    dedicated model instead, per this phase's own instruction to check quality
    first rather than assume the existing LLM is good enough for every task.
    """
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    cache = _get_translation_model._cache
    if cache.get("name") != settings.translation_model_name:
        tokenizer = AutoTokenizer.from_pretrained(settings.translation_model_name, src_lang="eng_Latn")
        model = AutoModelForSeq2SeqLM.from_pretrained(settings.translation_model_name)
        model.eval()
        cache["name"] = settings.translation_model_name
        cache["tokenizer"] = tokenizer
        cache["model"] = model
    return cache["tokenizer"], cache["model"]


_get_translation_model._cache = {}


# --- Protecting what must never be altered by translation --------------------
# Citation markers ([12], [S1]), URLs, and standalone numbers must pass through
# a translation unchanged. NLLB did preserve these correctly in testing without
# any masking at all, but "usually correct" isn't good enough for a citation
# marker silently turning into the wrong number — masked before translation
# and restored after, per this phase's own instruction not to rely on the
# model's own judgment alone.
#
# The placeholder itself had to be chosen carefully: this is a *generative*
# model, not a literal find-and-replace, so an arbitrary OOV token isn't
# guaranteed to survive unchanged. An earlier letter-based scheme
# ("QQQ0QQQ") was tested and failed — repeated identical characters got
# corrupted by generation in a 2-of-3 test sentences (an extra "Q" appended
# in one case, a "Q" dropped entirely — silently breaking the restore regex
# — in another). A bare number in a reserved, implausible-in-real-prose range
# was tested next and survived perfectly across every multi-placeholder test
# sentence tried, which makes sense: NLLB already passes real numbers through
# untouched (confirmed separately), so reusing that same reliable path for
# placeholders too, instead of inventing a new token class, is what actually
# works here.
_PROTECTED_SPAN_RE = re.compile(
    r"\[S?\d+\]"  # [12] or [S1]
    r"|https?://\S+"  # URLs
    r"|\b\d+(?:\.\d+)?%?\b"  # numbers, decimals, percentages
)
_PLACEHOLDER_BASE = 9000000  # 7 digits, chosen to be implausible as a real number in a paper's prose
_PLACEHOLDER_RE = re.compile(r"\b9000\d{3}\b")  # indices 0-999 per chunk — ample for one paragraph/sentence


def _mask_protected_spans(text: str) -> tuple[str, list[str]]:
    # Built manually via finditer rather than a single .sub() call so a space
    # can be inserted between two placeholders that would otherwise land
    # directly adjacent — e.g. "[S1][S2]" (this app's own standard multi-
    # citation style, see citation_utils.CITATION_INSTRUCTION) masks to two
    # touching numbers that the model then regenerates as one ambiguous
    # digit blob, which the unmask regex can no longer tell apart. The one
    # cosmetic side effect — "[S1] [S2]" instead of "[S1][S2]" post-restore —
    # is an acceptable trade for both markers surviving at all.
    originals: list[str] = []
    pieces: list[str] = []
    cursor = 0
    previous_end: int | None = None
    for match in _PROTECTED_SPAN_RE.finditer(text):
        pieces.append(text[cursor : match.start()])
        if previous_end == match.start():
            pieces.append(" ")
        originals.append(match.group(0))
        pieces.append(str(_PLACEHOLDER_BASE + len(originals) - 1))
        cursor = match.end()
        previous_end = cursor
    pieces.append(text[cursor:])
    return "".join(pieces), originals


def _unmask_protected_spans(text: str, originals: list[str]) -> str:
    def _restore(match: re.Match) -> str:
        index = int(match.group(0)) - _PLACEHOLDER_BASE
        return originals[index] if 0 <= index < len(originals) else match.group(0)

    return _PLACEHOLDER_RE.sub(_restore, text)


# NLLB's practical per-call comfort zone on CPU — long text (the "translate
# this section of the paper" feature) is split on paragraph breaks first, then
# sentence boundaries within an over-long paragraph, so no single generate()
# call gets an input long enough to be truncated or to blow up latency.
_MAX_CHUNK_CHARS = 400
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _split_into_sentence_chunks(paragraph: str) -> list[str]:
    if len(paragraph) <= _MAX_CHUNK_CHARS:
        return [paragraph]
    sentences = _SENTENCE_SPLIT_RE.split(paragraph)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > _MAX_CHUNK_CHARS:
            chunks.append(current.strip())
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current.strip())
    return chunks


def _translate_chunk(chunk: str, nllb_code: str, tokenizer, model) -> str:
    masked, originals = _mask_protected_spans(chunk)
    try:
        import torch

        inputs = tokenizer(masked, return_tensors="pt", truncation=True, max_length=512)
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                forced_bos_token_id=tokenizer.convert_tokens_to_ids(nllb_code),
                max_length=512,
                # Greedy decoding (the default, num_beams=1) was observed to
                # stop generating early and silently drop a trailing sentence
                # on some masked-placeholder inputs — beam search reliably
                # produced the complete translation in every case tried, for
                # ~1.3x the latency (CPU), which is well worth it for
                # correctness in a background task with no hard time budget.
                num_beams=4,
            )
        translated = tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
        return _unmask_protected_spans(translated, originals)
    except Exception as error:  # one bad chunk shouldn't sink the whole translation
        logger.warning("translate_chunk_failed error=%s", error)
        return chunk  # fall back to the English chunk, untranslated


def translate_text(text: str, target_lang: str) -> str:
    """Translates `text` into `target_lang`, paragraph-by-paragraph (preserving
    blank-line structure) and sentence-chunked within any over-long paragraph.
    Returns the input unchanged for empty/whitespace-only text. Raises
    ValueError for an unsupported language — callers validate `target_lang`
    against SUPPORTED_LANGUAGES themselves before calling this, at the API
    boundary, so this is a defensive check, not the primary validation path.
    """
    if not text or not text.strip():
        return text
    if target_lang not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Unsupported translation language: {target_lang!r}")

    nllb_code = _NLLB_LANGUAGE_CODES[target_lang]
    tokenizer, model = _get_translation_model()

    translated_paragraphs = []
    for paragraph in text.split("\n\n"):
        if not paragraph.strip():
            translated_paragraphs.append(paragraph)
            continue
        pieces = [_translate_chunk(chunk, nllb_code, tokenizer, model) for chunk in _split_into_sentence_chunks(paragraph)]
        translated_paragraphs.append(" ".join(pieces))
    return "\n\n".join(translated_paragraphs)


# --- Phase 24: batched translation ------------------------------------------
# translate_text() above stays exactly as it is for chat answers, concept
# explanations and format-review findings. translate_texts() does the same
# work — same paragraph/sentence chunking, same numeric-placeholder masking,
# same beam search and max_length — for many strings at once: every distinct
# chunk is translated once, and chunks of similar length go through
# generate() together in padded batches, which is what makes a whole summary
# several times faster on the CPU.
# Measured on the 30-string sample (8-core CPU): batch 8 = 2.2x, batch 16 = 2.5x faster
# than one chunk at a time; 16 threads instead of the default 8 was slower (1.6x).
TRANSLATION_BATCH_SIZE = 16


_shortlist_cache: dict[str, list[int]] = {}


def _base_shortlist(tokenizer, nllb_code: str) -> list[int]:
    """Vocabulary ids a translation into the target script can use besides the
    source's own tokens: pieces made only of that script's letters (Devanagari
    for Hindi), pieces with no letters at all (digits, punctuation, symbols),
    special tokens and the language code — ~13k of NLLB's 256k."""
    if nllb_code not in _shortlist_cache:
        script_ranges = {"hin_Deva": ((0x900, 0x980), (0xA8E0, 0xA900))}[nllb_code]

        def usable(token: str | None) -> bool:
            if token is None:
                return False
            body = token.replace("▁", "")
            return not body or all(any(lo <= ord(c) < hi for lo, hi in script_ranges) for c in body) or not any(c.isalpha() for c in body)

        tokens = tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))
        ids = {i for i, token in enumerate(tokens) if usable(token)}
        ids |= set(tokenizer.all_special_ids) | {tokenizer.convert_tokens_to_ids(nllb_code)}
        _shortlist_cache[nllb_code] = sorted(ids)
    return _shortlist_cache[nllb_code]


def _shortlist_generate(inputs, nllb_code: str, tokenizer, model):
    """Beam search (same settings) that scores only the shortlist plus the
    batch's own source tokens instead of all 256k vocabulary entries.

    Measured on this CPU, NLLB's output layer was ~90% of every decoding step
    (it reads a 1 GB weight matrix per step); scoring ~14k candidates makes the
    batched summary translation ~2.7x faster. The words chosen are almost
    always the same — on the 30-string sample 30/34 chunks were identical and
    the rest used an equally valid synonym. The shared model is not modified:
    a shallow copy reuses every weight and swaps only the output layer and the
    decoder's input embedding (which reads shortlist ids)."""
    import copy

    import torch
    from torch import nn

    keep = sorted(set(_base_shortlist(tokenizer, nllb_code)) | set(inputs["input_ids"].flatten().tolist()))
    original_ids = torch.tensor(keep)
    index = {original: new for new, original in enumerate(keep)}

    class _ShortlistEmbedding(nn.Module):
        def __init__(self, embedding: nn.Module):
            super().__init__()
            self.embedding = embedding

        def forward(self, ids):
            return self.embedding(original_ids[ids])

    restricted = copy.copy(model)
    restricted._modules = dict(model._modules)
    inner = copy.copy(model.model)
    inner._modules = dict(model.model._modules)
    decoder = copy.copy(model.model.decoder)
    decoder._modules = dict(model.model.decoder._modules)
    decoder._modules["embed_tokens"] = _ShortlistEmbedding(model.model.decoder.embed_tokens)
    inner._modules["decoder"] = decoder
    restricted._modules["model"] = inner
    head = nn.Linear(model.lm_head.in_features, len(keep), bias=False)
    head.weight = nn.Parameter(model.lm_head.weight[original_ids].contiguous(), requires_grad=False)
    restricted._modules["lm_head"] = head
    restricted.config = copy.copy(model.config)
    restricted.config.vocab_size = len(keep)
    restricted.generation_config = copy.deepcopy(model.generation_config)
    for config in (restricted.config, restricted.generation_config):
        for attr in ("decoder_start_token_id", "eos_token_id", "pad_token_id", "bos_token_id"):
            value = getattr(config, attr, None)
            if isinstance(value, int):
                setattr(config, attr, index[value])
    with torch.inference_mode():
        generated = restricted.generate(
            **inputs, forced_bos_token_id=index[tokenizer.convert_tokens_to_ids(nllb_code)], max_length=512, num_beams=4
        )
    return original_ids[generated]


def _translate_chunks_batched(chunks: list[str], nllb_code: str, tokenizer, model, batch_size: int) -> dict[str, str]:
    import torch

    masked = {chunk: _mask_protected_spans(chunk) for chunk in chunks}
    order = sorted(chunks, key=lambda c: len(masked[c][0]))  # similar lengths together, so little padding
    result: dict[str, str] = {}
    forced_bos = tokenizer.convert_tokens_to_ids(nllb_code)
    for start in range(0, len(order), batch_size):
        batch = order[start : start + batch_size]
        try:
            inputs = tokenizer([masked[c][0] for c in batch], return_tensors="pt", padding=True, truncation=True, max_length=512)
            try:
                generated = _shortlist_generate(inputs, nllb_code, tokenizer, model)
            except Exception as error:  # the full vocabulary always works
                logger.warning("translate_shortlist_failed error=%s", error)
                with torch.inference_mode():
                    generated = model.generate(**inputs, forced_bos_token_id=forced_bos, max_length=512, num_beams=4)
            for chunk, text in zip(batch, tokenizer.batch_decode(generated, skip_special_tokens=True)):
                result[chunk] = _unmask_protected_spans(text, masked[chunk][1])
        except Exception as error:  # a failed batch falls back to the one-chunk path
            logger.warning("translate_batch_failed size=%s error=%s", len(batch), error)
            for chunk in batch:
                result[chunk] = _translate_chunk(chunk, nllb_code, tokenizer, model)
    for chunk in chunks:
        if not _keeps_protected_spans(chunk, result[chunk]):
            result[chunk] = _retranslate_unmasked(chunk, nllb_code, tokenizer, model)
    return result


def _keeps_protected_spans(source: str, translated: str) -> bool:
    """Every number / citation marker / URL of the source occurs in the
    translation at least as often. NLLB occasionally rewrites a placeholder
    (9000000 -> 90000, 152 coming back as 90000000) or drops one."""
    from collections import Counter

    needed = Counter(_PROTECTED_SPAN_RE.findall(source))
    found = Counter(_PROTECTED_SPAN_RE.findall(translated))
    return all(found[span] >= count for span, count in needed.items())


def _retranslate_unmasked(chunk: str, nllb_code: str, tokenizer, model) -> str:
    """Second try for a chunk whose numbers didn't survive: translated alone
    without placeholders (NLLB keeps plain numbers in most cases); if that
    still loses one, the English chunk is kept — a correct number matters more
    than a fully translated sentence."""
    try:
        import torch

        inputs = tokenizer(chunk, return_tensors="pt", truncation=True, max_length=512)
        with torch.inference_mode():
            generated = model.generate(
                **inputs, forced_bos_token_id=tokenizer.convert_tokens_to_ids(nllb_code), max_length=512, num_beams=4
            )
        text = tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
        if _keeps_protected_spans(chunk, text):
            logger.info("translate_chunk_retry_unmasked_ok")
            return text
    except Exception as error:
        logger.warning("translate_chunk_retry_failed error=%s", error)
    logger.info("translate_chunk_kept_english chunk=%r", chunk[:80])
    return chunk


def translate_texts(texts: list[str], target_lang: str, batch_size: int = TRANSLATION_BATCH_SIZE) -> list[str]:
    """Translates many strings at once; returns them in the same order. Each
    result is built exactly like translate_text() builds it (blank-line
    paragraphs kept, sentence chunks joined with a space, empty strings
    returned unchanged); only the generate() calls are batched and shared."""
    if target_lang not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Unsupported translation language: {target_lang!r}")
    layouts: list[list[str | list[str]] | None] = []
    unique: dict[str, None] = {}
    for text in texts:
        if not text or not text.strip():
            layouts.append(None)
            continue
        paragraphs: list[str | list[str]] = []
        for paragraph in text.split("\n\n"):
            if not paragraph.strip():
                paragraphs.append(paragraph)
                continue
            pieces = _split_into_sentence_chunks(paragraph)
            unique.update(dict.fromkeys(pieces))
            paragraphs.append(pieces)
        layouts.append(paragraphs)
    if not unique:
        return list(texts)

    tokenizer, model = _get_translation_model()
    translated = _translate_chunks_batched(list(unique), _NLLB_LANGUAGE_CODES[target_lang], tokenizer, model, batch_size)
    results = []
    for text, layout in zip(texts, layouts):
        if layout is None:
            results.append(text)
            continue
        results.append(
            "\n\n".join(part if isinstance(part, str) else " ".join(translated[c] for c in part) for part in layout)
        )
    return results


# --- Generic nested paper_metadata cache helpers ------------------------------
# Translations are cached several levels deep (paper_metadata -> translations
# -> lang -> summary/sections/{index}, or format_review -> {template} ->
# translations -> lang) — these two helpers read/write along an arbitrary path,
# always reassigning each dict along the way (never mutating in place), which
# is what SQLAlchemy's JSONB change detection needs to see the write, the same
# requirement every other JSONB-caching service in this codebase follows.
def _get_nested(metadata: dict, path: list[str]) -> dict:
    node = metadata
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return {}
        node = node[key]
    return node if isinstance(node, dict) else {}


def _set_nested(metadata: dict, path: list[str], value: dict) -> dict:
    new_metadata = dict(metadata)
    if len(path) == 1:
        new_metadata[path[0]] = value
        return new_metadata
    key = path[0]
    child = dict(new_metadata.get(key) or {})
    new_metadata[key] = _set_nested(child, path[1:], value)
    return new_metadata


def _run_translation_job(paper_id: int, path: list[str], build_value: Callable[[Session, UploadedPaper], dict]) -> None:
    """Shared runner for every translation background task below: loads the
    paper in its own session (a FastAPI BackgroundTask's request-scoped session
    is already closed by the time this runs, same as every other background
    task in this codebase), calls `build_value(db, paper)` to produce the
    ready-state value, and writes it — or, on any exception, writes
    status=failed with the error instead. Factored out once rather than
    repeated for summary/format-review/section translation jobs, which
    otherwise differ only in what `build_value` actually computes.
    """
    db = SessionLocal()
    try:
        paper = db.get(UploadedPaper, paper_id)
        if paper is None:
            logger.warning("translation job: paper %s not found", paper_id)
            return

        try:
            value = build_value(db, paper)
            paper.paper_metadata = _set_nested(paper.paper_metadata or {}, path, value)
            db.commit()
        except Exception as error:
            logger.exception("translation_job_failed paper_id=%s path=%s", paper_id, path)
            db.rollback()
            failed_paper = db.get(UploadedPaper, paper_id)
            if failed_paper is not None:
                existing = _get_nested(failed_paper.paper_metadata or {}, path)
                value = {**existing, "status": "failed", "error": str(error)}
                failed_paper.paper_metadata = _set_nested(failed_paper.paper_metadata or {}, path, value)
                db.commit()
    finally:
        db.close()


def mark_translation_generating(db: Session, paper: UploadedPaper, path: list[str]) -> None:
    existing = _get_nested(paper.paper_metadata or {}, path)
    value = {**existing, "status": "generating", "error": None}
    paper.paper_metadata = _set_nested(paper.paper_metadata or {}, path, value)
    db.commit()


# --- Summary translation (Phase 16 content) -----------------------------------
def summary_translation_path(lang: str) -> list[str]:
    return ["translations", lang, "summary"]


def get_summary_translation_entry(paper: UploadedPaper, lang: str) -> dict:
    return _get_nested(paper.paper_metadata or {}, summary_translation_path(lang))


def is_summary_translation_current(paper: UploadedPaper, entry: dict) -> bool:
    source_version = paper.summary_generated_at.isoformat() if paper.summary_generated_at else None
    return (
        bool(entry)
        and entry.get("format_version") == SUMMARY_TRANSLATION_FORMAT_VERSION
        and entry.get("status") == "ready"
        and entry.get("source_version") == source_version
    )


def _translate_explanation_parts(parts: dict | None, lang: str) -> dict | None:
    """Only the prose of an equation explanation is translated — what it
    computes, each symbol's meaning, why it matters. The symbols themselves
    (and the equation image) are the paper's notation and are never touched."""
    if not parts:
        return None
    return {
        **parts,
        "computes": translate_text(parts.get("computes") or "", lang),
        "symbols": [
            {"symbol": item["symbol"], "meaning": translate_text(item.get("meaning") or "", lang)}
            for item in parts.get("symbols", [])
        ],
        "why": translate_text(parts.get("why") or "", lang),
    }


def _translate_visual_maps(visual_maps: dict | None, lang: str) -> dict:
    """Only the text of each diagram is translated — node labels, research-flow
    step names, edge labels, fallback list items — stored positionally so the
    structure (ids, edges, section/page refs) always comes from the English
    diagram and can never change. Repeated strings are translated once."""
    memo: dict[str, str] = {}

    def tr(text: str | None) -> str | None:
        if not text:
            return text
        if text not in memo:
            memo[text] = translate_text(text, lang)
        return memo[text]

    translated: dict = {}
    for key, diagram in (visual_maps or {}).items():
        if not diagram:
            continue
        translated[key] = {
            "nodes": [{"label": tr(node["label"]), "step": tr(node.get("step"))} for node in diagram.get("nodes", [])],
            "edges": [tr(edge.get("label")) for edge in diagram.get("edges", [])],
            "items": [tr(item["label"]) for item in diagram.get("items", [])],
            "error": tr(diagram.get("error")),
        }
    return translated


def _apply_visual_map_translation(visual_maps: dict | None, translated: dict) -> dict | None:
    if not visual_maps:
        return visual_maps
    result: dict = {}
    for key, diagram in visual_maps.items():
        overlay = translated.get(key)
        if not diagram or not overlay:
            result[key] = diagram
            continue
        result[key] = {
            **diagram,
            "nodes": [
                {**node, "label": text["label"] or node["label"], "step": text["step"] if node.get("step") else node.get("step")}
                for node, text in zip(diagram.get("nodes", []), overlay["nodes"])
            ],
            "edges": [
                {**edge, "label": label} if edge.get("label") and label else edge
                for edge, label in zip(diagram.get("edges", []), overlay["edges"])
            ],
            "items": [{**item, "label": label or item["label"]} for item, label in zip(diagram.get("items", []), overlay["items"])],
            "error": overlay.get("error") or diagram.get("error"),
        }
    return result


def _translate_brief(brief: dict | None, lang: str) -> dict | None:
    """The research brief's prose — TL;DR, problem/gap/method, contributions,
    what each result measures, limitations. Result values (the paper's numbers),
    dataset and metric names, and every section/page reference stay as they are."""
    if not brief or brief.get("status") != "ok":
        return None

    def statement(item: dict | None) -> dict | None:
        return {"text": translate_text(item["text"], lang)} if item else None

    return {
        "tldr": translate_text(brief.get("tldr") or "", lang),
        "problem": statement(brief.get("problem")),
        "gap": statement(brief.get("gap")),
        "method": statement(brief.get("method")),
        "contributions": [translate_text(item["text"], lang) for item in brief.get("contributions", [])],
        "key_results": [translate_text(item["description"], lang) for item in brief.get("key_results", [])],
        "limitations": [translate_text(item["text"], lang) for item in brief.get("limitations", [])],
    }


def _apply_brief_translation(brief: dict | None, translated: dict | None) -> dict | None:
    if not brief or not translated:
        return brief

    def statement(original: dict | None, overlay: dict | None) -> dict | None:
        return {**original, "text": overlay["text"] or original["text"]} if original and overlay else original

    return {
        **brief,
        "tldr": translated.get("tldr") or brief.get("tldr"),
        "problem": statement(brief.get("problem"), translated.get("problem")),
        "gap": statement(brief.get("gap"), translated.get("gap")),
        "method": statement(brief.get("method"), translated.get("method")),
        "contributions": [
            {**item, "text": text or item["text"]} for item, text in zip(brief.get("contributions", []), translated.get("contributions", []))
        ],
        "key_results": [
            {**item, "description": text or item["description"]}
            for item, text in zip(brief.get("key_results", []), translated.get("key_results", []))
        ],
        "limitations": [
            {**item, "text": text or item["text"]} for item, text in zip(brief.get("limitations", []), translated.get("limitations", []))
        ],
    }


def start_summary_translation(paper_id: int, lang: str) -> None:
    def build(_db: Session, paper: UploadedPaper) -> dict:
        structured = paper.structured_summary or {}
        overall_summary = translate_text(structured.get("overall_summary") or "", lang)
        section_summaries = [
            {
                "heading": translate_text(section["heading"], lang),
                "page_start": section["page_start"],
                "page_end": section["page_end"],
                "summary": translate_text(section["summary"], lang) if section.get("summary") else section.get("summary"),
                "subsections": [
                    {
                        "heading": translate_text(sub["heading"], lang),
                        "summary": translate_text(sub["summary"], lang) if sub.get("summary") else sub.get("summary"),
                    }
                    for sub in section.get("subsections", [])
                ],
            }
            for section in structured.get("section_summaries", [])
        ]
        # Positional list matching structured["equations"] order.
        equation_parts = [
            _translate_explanation_parts(eq.get("explanation_parts"), lang) for eq in structured.get("equations", [])
        ]

        return {
            "format_version": SUMMARY_TRANSLATION_FORMAT_VERSION,
            "status": "ready",
            "error": None,
            "source_version": paper.summary_generated_at.isoformat() if paper.summary_generated_at else None,
            "overall_summary": overall_summary,
            "section_summaries": section_summaries,
            "equation_parts": equation_parts,
            "visual_maps": _translate_visual_maps(structured.get("visual_maps"), lang),
            "research_brief": _translate_brief(structured.get("research_brief"), lang),
            "translated_at": datetime.now(timezone.utc).isoformat(),
        }

    _run_translation_job(paper_id, summary_translation_path(lang), build)


def apply_summary_translation(structured: dict, translation: dict) -> dict:
    """Overlays a ready translation entry onto the English structured summary:
    swaps overall_summary, section headings+summaries and the prose of each
    equation explanation for their translated text, while every other field
    (page ranges, equation numbers/symbols/images, the extracted equation
    text, and the methods list — proper nouns like "Transformer" or "Adam
    optimizer" that mostly have no meaningful Hindi equivalent, so deliberately
    left as-is) passes through unchanged.
    """
    translated_sections = translation.get("section_summaries", [])
    section_summaries = [
        {
            **section,
            "heading": translated.get("heading", section["heading"]),
            "summary": translated.get("summary", section["summary"]),
            "subsections": [
                {**sub, "heading": overlay.get("heading") or sub["heading"], "summary": overlay.get("summary", sub.get("summary"))}
                for sub, overlay in zip(section.get("subsections", []), translated.get("subsections", []))
            ]
            or section.get("subsections", []),
        }
        for section, translated in zip(structured.get("section_summaries", []), translated_sections)
    ]
    translated_parts = translation.get("equation_parts", [])
    equations = [
        {**equation, "explanation_parts": parts, "explanation": equation_service.format_explanation(parts)}
        if parts
        else equation
        for equation, parts in zip(structured.get("equations", []), translated_parts)
    ]
    return {
        **structured,
        "overall_summary": translation.get("overall_summary", structured.get("overall_summary")),
        "section_summaries": section_summaries,
        "equations": equations,
        "visual_maps": _apply_visual_map_translation(structured.get("visual_maps"), translation.get("visual_maps") or {}),
        "research_brief": _apply_brief_translation(structured.get("research_brief"), translation.get("research_brief")),
    }


# --- Phase 24: progressive, batched summary translation -----------------------
# Same cached entry and shape as start_summary_translation() (which is kept
# unchanged above), but every group's strings go through translate_texts()
# in one call, and groups are written as they finish, in priority order —
# what the reader sees first is translated first. The entry carries
# progress {done, total, label} while it runs; the summary endpoint shows the
# finished groups in Hindi and the rest in English until it is ready.
SUMMARY_TRANSLATION_GROUPS = (
    ("brief", "research brief and overview"),
    ("sections", "section summaries"),
    ("equations", "equation explanations"),
    ("diagrams", "diagram labels"),
)


class _Strings:
    """Collects strings for one translate_texts() call; `take()` hands the
    translations back in the order they were added."""

    def __init__(self) -> None:
        self.items: list[str] = []
        self.results: list[str] = []
        self.position = 0

    def add(self, text: str | None) -> None:
        self.items.append(text or "")

    def run(self, lang: str) -> None:
        self.results = translate_texts(self.items, lang)

    def take(self) -> str:
        value = self.results[self.position]
        self.position += 1
        return value


def _brief_group(structured: dict, lang: str) -> dict:
    brief = structured.get("research_brief")
    ok = bool(brief) and brief.get("status") == "ok"
    strings = _Strings()
    strings.add(structured.get("overall_summary"))
    if ok:
        strings.add(brief.get("tldr"))
        for key in ("problem", "gap", "method"):
            strings.add((brief.get(key) or {}).get("text"))
        for item in brief.get("contributions", []):
            strings.add(item["text"])
        for item in brief.get("key_results", []):
            strings.add(item["description"])
        for item in brief.get("limitations", []):
            strings.add(item["text"])
    strings.run(lang)
    overall = strings.take()
    translated_brief = None
    if ok:
        translated_brief = {"tldr": strings.take()}
        for key in ("problem", "gap", "method"):
            text = strings.take()
            translated_brief[key] = {"text": text} if brief.get(key) else None
        translated_brief["contributions"] = [strings.take() for _ in brief.get("contributions", [])]
        translated_brief["key_results"] = [strings.take() for _ in brief.get("key_results", [])]
        translated_brief["limitations"] = [strings.take() for _ in brief.get("limitations", [])]
    return {"overall_summary": overall, "research_brief": translated_brief}


def _sections_group(structured: dict, lang: str) -> dict:
    sections = structured.get("section_summaries", [])
    strings = _Strings()
    for section in sections:
        strings.add(section["heading"])
        strings.add(section.get("summary"))
        for sub in section.get("subsections", []):
            strings.add(sub["heading"])
            strings.add(sub.get("summary"))
    strings.run(lang)
    translated = []
    for section in sections:
        heading, summary = strings.take(), strings.take()
        subsections = []
        for sub in section.get("subsections", []):
            sub_heading, sub_summary = strings.take(), strings.take()
            subsections.append({"heading": sub_heading, "summary": sub_summary if sub.get("summary") else sub.get("summary")})
        translated.append(
            {
                "heading": heading,
                "page_start": section["page_start"],
                "page_end": section["page_end"],
                "summary": summary if section.get("summary") else section.get("summary"),
                "subsections": subsections,
            }
        )
    return {"section_summaries": translated}


def _equations_group(structured: dict, lang: str) -> dict:
    equations = structured.get("equations", [])
    strings = _Strings()
    for equation in equations:
        parts = equation.get("explanation_parts")
        if parts:
            strings.add(parts.get("computes"))
            for item in parts.get("symbols", []):
                strings.add(item.get("meaning"))
            strings.add(parts.get("why"))
    strings.run(lang)
    translated: list[dict | None] = []
    for equation in equations:
        parts = equation.get("explanation_parts")
        if not parts:
            translated.append(None)
            continue
        computes = strings.take()
        symbols = [{"symbol": item["symbol"], "meaning": strings.take()} for item in parts.get("symbols", [])]
        translated.append({**parts, "computes": computes, "symbols": symbols, "why": strings.take()})
    return {"equation_parts": translated}


def _diagrams_group(structured: dict, lang: str) -> dict:
    visual_maps = structured.get("visual_maps") or {}
    texts: dict[str, None] = {}
    for diagram in visual_maps.values():
        if not diagram:
            continue
        for node in diagram.get("nodes", []):
            texts.update(dict.fromkeys(t for t in (node.get("label"), node.get("step")) if t))
        texts.update(dict.fromkeys(e["label"] for e in diagram.get("edges", []) if e.get("label")))
        texts.update(dict.fromkeys(i["label"] for i in diagram.get("items", []) if i.get("label")))
        if diagram.get("error"):
            texts[diagram["error"]] = None
    unique = list(texts)
    memo = dict(zip(unique, translate_texts(unique, lang)))

    def tr(text: str | None) -> str | None:
        return memo.get(text, text) if text else text

    translated: dict = {}
    for key, diagram in visual_maps.items():
        if not diagram:
            continue
        translated[key] = {
            "nodes": [{"label": tr(node["label"]), "step": tr(node.get("step"))} for node in diagram.get("nodes", [])],
            "edges": [tr(edge.get("label")) for edge in diagram.get("edges", [])],
            "items": [tr(item["label"]) for item in diagram.get("items", [])],
            "error": tr(diagram.get("error")),
        }
    return {"visual_maps": translated}


_GROUP_BUILDERS = {
    "brief": _brief_group,
    "sections": _sections_group,
    "equations": _equations_group,
    "diagrams": _diagrams_group,
}


def start_summary_translation_progressive(paper_id: int, lang: str) -> None:
    """Background job: translate the structured summary group by group,
    writing each finished group (and progress) into the cached entry."""
    path = summary_translation_path(lang)
    db = SessionLocal()
    try:
        paper = db.get(UploadedPaper, paper_id)
        if paper is None:
            logger.warning("translation job: paper %s not found", paper_id)
            return
        structured = paper.structured_summary or {}
        entry = {
            "format_version": SUMMARY_TRANSLATION_FORMAT_VERSION,
            "status": "generating",
            "error": None,
            "source_version": paper.summary_generated_at.isoformat() if paper.summary_generated_at else None,
            "progress": {"done": 0, "total": len(SUMMARY_TRANSLATION_GROUPS), "label": SUMMARY_TRANSLATION_GROUPS[0][1]},
        }
        paper.paper_metadata = _set_nested(paper.paper_metadata or {}, path, entry)
        db.commit()
        started = datetime.now(timezone.utc)
        try:
            for done, (group, _label) in enumerate(SUMMARY_TRANSLATION_GROUPS, start=1):
                entry = {**entry, **_GROUP_BUILDERS[group](structured, lang)}
                following = SUMMARY_TRANSLATION_GROUPS[done][1] if done < len(SUMMARY_TRANSLATION_GROUPS) else None
                entry["progress"] = {"done": done, "total": len(SUMMARY_TRANSLATION_GROUPS), "label": following}
                if done == len(SUMMARY_TRANSLATION_GROUPS):
                    # No progress on a finished entry, so a later re-translation
                    # doesn't briefly report the old "4/4".
                    entry.update(status="ready", progress=None, translated_at=datetime.now(timezone.utc).isoformat())
                paper.paper_metadata = _set_nested(paper.paper_metadata or {}, path, entry)
                db.commit()
            logger.info(
                "summary_translation_ready paper_id=%s lang=%s seconds=%.0f",
                paper_id, lang, (datetime.now(timezone.utc) - started).total_seconds(),
            )
        except Exception as error:
            logger.exception("translation_job_failed paper_id=%s path=%s", paper_id, path)
            db.rollback()
            failed_paper = db.get(UploadedPaper, paper_id)
            if failed_paper is not None:
                value = {**_get_nested(failed_paper.paper_metadata or {}, path), "status": "failed", "error": str(error)}
                failed_paper.paper_metadata = _set_nested(failed_paper.paper_metadata or {}, path, value)
                db.commit()
    finally:
        db.close()


def apply_partial_summary_translation(paper: UploadedPaper, structured: dict, entry: dict) -> dict | None:
    """While a progressive translation runs: the summary with the groups
    finished so far translated and everything else in English — or None if
    the entry belongs to an older summary or has nothing finished yet. Fills
    the missing groups with the English text and reuses
    apply_summary_translation unchanged."""
    source_version = paper.summary_generated_at.isoformat() if paper.summary_generated_at else None
    if (
        entry.get("format_version") != SUMMARY_TRANSLATION_FORMAT_VERSION
        or entry.get("source_version") != source_version
        or not (entry.get("progress") or {}).get("done")
    ):
        return None
    filled = dict(entry)
    filled.setdefault("overall_summary", structured.get("overall_summary"))
    filled.setdefault(
        "section_summaries",
        [
            {
                "heading": s["heading"],
                "summary": s.get("summary"),
                "subsections": [{"heading": sub["heading"], "summary": sub.get("summary")} for sub in s.get("subsections", [])],
            }
            for s in structured.get("section_summaries", [])
        ],
    )
    filled.setdefault("equation_parts", [None] * len(structured.get("equations", [])))
    filled.setdefault("visual_maps", {})
    filled.setdefault("research_brief", None)
    return apply_summary_translation(structured, filled)


# --- Format-review translation (Phase 17 content) -----------------------------
def review_translation_path(template_id: str, lang: str) -> list[str]:
    return ["format_review", template_id, "translations", lang]


def get_review_translation_entry(paper: UploadedPaper, template_id: str, lang: str) -> dict:
    return _get_nested(paper.paper_metadata or {}, review_translation_path(template_id, lang))


def is_review_translation_current(review_entry: dict, translation_entry: dict) -> bool:
    return (
        bool(translation_entry)
        and translation_entry.get("format_version") == TRANSLATION_FORMAT_VERSION
        and translation_entry.get("status") == "ready"
        and translation_entry.get("source_version") == review_entry.get("generated_at")
    )


def start_review_translation(paper_id: int, template_id: str, lang: str) -> None:
    def build(_db: Session, paper: UploadedPaper) -> dict:
        review_entry = format_review_service.get_review_entry(paper, template_id)
        translated_findings = [
            {
                "section": translate_text(finding.get("section") or "", lang),
                "message": translate_text(finding.get("message") or "", lang),
                "fix": translate_text(finding["fix"], lang) if finding.get("fix") else None,
            }
            for finding in review_entry.get("findings", [])
        ]
        return {
            "format_version": TRANSLATION_FORMAT_VERSION,
            "status": "ready",
            "error": None,
            "source_version": review_entry.get("generated_at"),
            "findings": translated_findings,
            "translated_at": datetime.now(timezone.utc).isoformat(),
        }

    _run_translation_job(paper_id, review_translation_path(template_id, lang), build)


def apply_review_translation(findings: list[dict], translation: dict) -> list[dict]:
    """Overlays translated section/message/fix onto the English findings list
    (positional match) — severity and page are structural/numeric, left as-is.
    """
    translated = translation.get("findings", [])
    return [
        {
            **finding,
            "section": item.get("section", finding["section"]),
            "message": item.get("message", finding["message"]),
            "fix": item.get("fix", finding["fix"]),
        }
        for finding, item in zip(findings, translated)
    ]


# --- Paper section translation (the paper's own text, Phase 18's 3rd target) --
def section_translation_path(lang: str, section_index: int) -> list[str]:
    return ["translations", lang, "sections", str(section_index)]


def get_section_translation_entry(paper: UploadedPaper, lang: str, section_index: int) -> dict:
    return _get_nested(paper.paper_metadata or {}, section_translation_path(lang, section_index))


def _paper_source_version(paper: UploadedPaper) -> str | None:
    # Stable for as long as the paper's extracted text doesn't change — a
    # fresh re-processing (re-chunk/re-embed) is the only thing that would
    # ever invalidate a cached section translation.
    return paper.processed_at.isoformat() if paper.processed_at else None


def is_section_translation_current(paper: UploadedPaper, entry: dict) -> bool:
    return (
        bool(entry)
        and entry.get("format_version") == SECTION_TRANSLATION_FORMAT_VERSION
        and entry.get("status") == "ready"
        and entry.get("source_version") == _paper_source_version(paper)
    )


def start_section_translation(paper_id: int, lang: str, section_index: int) -> None:
    def build(_db: Session, paper: UploadedPaper) -> dict:
        pdf_path = Path(paper.storage_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"Stored PDF not found for paper {paper.id}: {pdf_path}")

        # The summary's Contents lists paper_structure_service sections, so the
        # index the user clicked refers to those — resolve it the same way.
        structure, full_text = extract_structure_with_text(pdf_path)
        if section_index < 0 or section_index >= len(structure.sections):
            raise ValueError(f"Section index {section_index} is out of range (paper has {len(structure.sections)} sections)")

        section = structure.sections[section_index]
        text = section_text(full_text, section)
        if not text.strip():
            raise ValueError(f'Section {section_index} ("{section.title}") has no extractable text')

        return {
            "format_version": SECTION_TRANSLATION_FORMAT_VERSION,
            "status": "ready",
            "error": None,
            "source_version": _paper_source_version(paper),
            "heading": section.title,
            "translated_heading": translate_text(section.title, lang),
            "translated_text": translate_text(text, lang),
            "page_start": section.page_start,
            "page_end": section.page_end,
            "translated_at": datetime.now(timezone.utc).isoformat(),
        }

    _run_translation_job(paper_id, section_translation_path(lang, section_index), build)


# --- Fast translation of short texts (2026-11-26, switch: FAST_SHORT_TRANSLATION)
# Chat answers, concept explanations and format-review findings are short and
# the user waits for them. translate_text() sends a whole paragraph (up to 400
# characters) through one beam search over NLLB's full 256k vocabulary — on this
# CPU a 3-sentence chat answer took 26-37 s. Here every sentence is its own
# chunk, all sentences go through generate() together in one batch, and the
# Phase 24 vocabulary shortlist is used, so the time is roughly that of the
# longest sentence instead of the sum of all of them. Same masking, same beam
# search (num_beams=4), same number safety net; line breaks and list markers
# ("* ", "- ", "1. ") are kept exactly, so a bulleted answer stays bulleted.
# translate_text() itself is unchanged, and any error here falls back to it.

_LINE_SPLIT_RE = re.compile(r"(\n+)")
_LIST_MARKER_RE = re.compile(r"^(\s*(?:[*\-•]|\d{1,2}[.)])\s+)")
_ORDINARY_WORD_RE = re.compile(r"\b[a-z]{2,}\b")
_SHORT_SENTENCE_RE = re.compile(
    r"(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bFig\.)(?<!\bfig\.)(?<!\bEq\.)(?<!\beq\.)(?<!\bal\.)(?<!\bvs\.)(?<!\bSec\.)(?<!\bNo\.)"
    r"(?<=[.!?])\s+(?=[A-Z0-9\[(\"'*])"
)


def _shortlist_batches(chunks: list[str], nllb_code: str, tokenizer, model, masked: bool, batch_size: int) -> dict[str, str]:
    import torch

    prepared = {chunk: _mask_protected_spans(chunk) if masked else (chunk, []) for chunk in chunks}
    order = sorted(chunks, key=lambda c: len(prepared[c][0]))
    result: dict[str, str] = {}
    for start in range(0, len(order), batch_size):
        batch = order[start : start + batch_size]
        inputs = tokenizer([prepared[c][0] for c in batch], return_tensors="pt", padding=True, truncation=True, max_length=512)
        try:
            generated = _shortlist_generate(inputs, nllb_code, tokenizer, model)
        except Exception as error:  # the full vocabulary always works
            logger.warning("translate_short_shortlist_failed error=%s", error)
            with torch.inference_mode():
                generated = model.generate(
                    **inputs, forced_bos_token_id=tokenizer.convert_tokens_to_ids(nllb_code), max_length=512, num_beams=4
                )
        for chunk, text in zip(batch, tokenizer.batch_decode(generated, skip_special_tokens=True)):
            result[chunk] = _unmask_protected_spans(text, prepared[chunk][1]) if masked else text
    return result


def _translate_short_sentences(sentences: list[str], nllb_code: str, tokenizer, model) -> dict[str, str]:
    result = _shortlist_batches(sentences, nllb_code, tokenizer, model, True, TRANSLATION_BATCH_SIZE)
    lost = [s for s in sentences if not _keeps_protected_spans(s, result[s])]
    if lost:
        # Second try without placeholders (NLLB keeps plain numbers in most
        # cases), still batched and shortlisted; a sentence that loses a number
        # again stays in English — a correct number matters more.
        retry = _shortlist_batches(lost, nllb_code, tokenizer, model, False, TRANSLATION_BATCH_SIZE)
        for sentence in lost:
            ok = _keeps_protected_spans(sentence, retry[sentence])
            result[sentence] = retry[sentence] if ok else sentence
            logger.info("translate_short_retry ok=%s sentence=%r", ok, sentence[:80])
    return result


def translate_short_texts(texts: list[str], target_lang: str) -> list[str]:
    """Translate short user-facing texts (chat answers, explanations, findings)
    quickly; returns them in the same order. Falls back to translate_text() for
    everything if anything goes wrong."""
    if target_lang not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Unsupported translation language: {target_lang!r}")
    try:
        layouts: list[list[tuple[str, str, list[str]] | str] | None] = []
        unique: dict[str, None] = {}
        for text in texts:
            if not text or not text.strip():
                layouts.append(None)
                continue
            parts: list[tuple[str, str, list[str]] | str] = []
            for piece in _LINE_SPLIT_RE.split(text):
                if not piece.strip():
                    parts.append(piece)  # the line breaks themselves (or blank space), kept as they are
                    continue
                marker_match = _LIST_MARKER_RE.match(piece)
                marker = marker_match.group(1) if marker_match else ""
                body = piece[len(marker):]
                sentences = [s.strip() for s in _SHORT_SENTENCE_RE.split(body) if s.strip()]
                unique.update(dict.fromkeys(sentences))
                parts.append((marker, body[len(body.rstrip()):], sentences))
            layouts.append(parts)
        if not unique:
            return list(texts)

        # A piece with no ordinary word in it ("CIFAR-10 [S4][S5]", "MS COCO
        # [S7]" — names, numbers, markers) has nothing to translate; NLLB gives
        # it back unchanged anyway but took up to 10 s doing so (beam search
        # wandering over placeholder digits), so it is kept as written.
        to_translate = [s for s in unique if _ORDINARY_WORD_RE.search(s)]
        translated = {s: s for s in unique}
        if to_translate:
            tokenizer, model = _get_translation_model()
            translated.update(_translate_short_sentences(to_translate, _NLLB_LANGUAGE_CODES[target_lang], tokenizer, model))
        # Term fixes per sentence (defined at the end of this module).
        translated = {s: fix_terms(s, t, target_lang) for s, t in translated.items()}
        results = []
        for text, layout in zip(texts, layouts):
            if layout is None:
                results.append(text)
                continue
            out = []
            for part in layout:
                if isinstance(part, str):
                    out.append(part)
                else:
                    marker, trailing, sentences = part
                    out.append(marker + " ".join(translated[s] for s in sentences) + trailing)
            results.append("".join(out))
        return results
    except Exception:
        logger.exception("translate_short_texts_failed — falling back to translate_text")
        return [translate_text(text, target_lang) for text in texts]


def translate_for_user(text: str, target_lang: str) -> str:
    """One short text (a chat answer or a concept explanation): the fast path
    when FAST_SHORT_TRANSLATION is on (default), else translate_text()."""
    if settings.fast_short_translation:
        return translate_short_texts([text], target_lang)[0]
    return translate_text(text, target_lang)


def start_review_translation_fast(paper_id: int, template_id: str, lang: str) -> None:
    """Same result shape and cache entry as start_review_translation(), with
    every finding's section/message/fix translated in one batch."""
    def build(_db: Session, paper: UploadedPaper) -> dict:
        review_entry = format_review_service.get_review_entry(paper, template_id)
        findings = review_entry.get("findings", [])
        texts: list[str] = []
        for finding in findings:
            texts += [finding.get("section") or "", finding.get("message") or "", finding.get("fix") or ""]
        out = translate_short_texts(texts, lang)
        translated_findings = [
            {
                "section": out[3 * i],
                "message": out[3 * i + 1],
                "fix": out[3 * i + 2] if finding.get("fix") else None,
            }
            for i, finding in enumerate(findings)
        ]
        return {
            "format_version": TRANSLATION_FORMAT_VERSION,
            "status": "ready",
            "error": None,
            "source_version": review_entry.get("generated_at"),
            "findings": translated_findings,
            "translated_at": datetime.now(timezone.utc).isoformat(),
        }

    _run_translation_job(paper_id, review_translation_path(template_id, lang), build)


def start_review_translation_auto(paper_id: int, template_id: str, lang: str) -> None:
    """The review-translation job the router schedules: fast or the original."""
    if settings.fast_short_translation:
        start_review_translation_fast(paper_id, template_id, lang)
    else:
        start_review_translation(paper_id, template_id, lang)


# --- Hindi term fixes (2026-11-26, switch: HINDI_TERM_FIXES) -----------------
# NLLB translates some research terms with the everyday meaning of the word.
# Found by translating 36 typical sentences (section names, findings, chat
# answers): "Methodology" -> प्रणाली ("system"), "Abstract" -> अमूर्त ("vague"),
# "Introduction" -> प्रस्ताव ("proposal"), "Discussion" -> वार्ता ("talks"),
# "paper" -> कागज/अखबार ("sheet of paper"/"newspaper"), "Figure 3" -> आंकड़ा
# ("statistic"), "Section 3" -> धारा ("legal clause"), "convolutional" ->
# घुमावदार ("curvy"), "ablation" -> अपघटन ("decomposition"), "residual" -> शेष
# ("remaining"), "gradient descent" -> ग्रेडिएंट गिरावट ("gradient fall").
# The model's translation is kept as it is (its grammar included) and only a
# known wrong word is replaced, and only when the English text really contains
# the term (and none of the words that would make the everyday meaning right).
# Applied to every Hindi translation: summaries, findings, chat answers,
# explanations and the paper's own sections.

_DEV = "ऀ-ॿ"


def _word(pattern: str) -> re.Pattern:
    """A Devanagari word that isn't part of a longer word."""
    return re.compile(rf"(?<![{_DEV}]){pattern}(?![{_DEV}])")


_TERM_FIXES: list[tuple[re.Pattern, re.Pattern | None, re.Pattern, Callable[[re.Match], str] | str]] = [
    # (English term in the source, unless the source has this, wrong Hindi word, right word)
    (re.compile(r"(?i)\bmethodolog"), re.compile(r"(?i)\bsystems?\b"), _word("प्रणाली"), "कार्यप्रणाली"),
    (re.compile(r"\bAbstract\b"), None, _word("अमूर्त"), "सारांश"),
    (re.compile(r"\bIntroduction\b"), re.compile(r"(?i)\bpropos"), _word("प्रस्ताव"), "परिचय"),
    (re.compile(r"\bDiscussion\b"), None, _word("वार्ता"), "चर्चा"),
    (
        re.compile(r"(?i)\bpapers?\b"),
        re.compile(r"(?i)newspaper"),
        _word("(?:काग(?:ज़?|ज़)|अ(?:ख़?|ख़)बार)(ों)?"),
        lambda m: "पेपर" + (m.group(1) or ""),
    ),
    (
        re.compile(r"\b(?:Figure|Fig\.)\s*\d"),
        None,
        _word("आ[ंँ]क(?:ड़|ड़)(ा|े|ों)"),
        lambda m: "चित्रों" if m.group(1) == "ों" else "चित्र",
    ),
    (re.compile(r"\b(?:Figure|Fig\.)\s*\d"), None, _word("चित्रा"), "चित्र"),  # चित्रा = a name, seen in a chat answer
    (re.compile(r"\b(?:Section|Sec\.)\s*\d"), None, _word("धारा(ओं)?"), lambda m: "अनुभागों" if m.group(1) else "अनुभाग"),
    (re.compile(r"(?i)convolution"), None, _word("घुमावदार"), "कन्वोल्यूशनल"),
    (re.compile(r"(?i)\bablation"), None, _word("अपघटन"), "एब्लेशन"),
    (re.compile(r"(?i)gradient descent"), None, re.compile("ग्रेडिएंट गिरावट"), "ग्रेडिएंट डिसेंट"),
    (re.compile(r"(?i)\bresidual\b"), re.compile(r"(?i)\b(rest|remaining|remainder|left over)\b"), _word("शेष"), "अवशिष्ट"),
    (re.compile(r"(?i)\bresidual (function|mapping)s?\b"), None, re.compile("अवशिष्ट कार्य"), "अवशिष्ट फ़ंक्शन"),
]


def fix_terms(source: str, translated: str, target_lang: str) -> str:
    """Replace known wrong Hindi renderings of research terms (see above)."""
    if target_lang != "hi" or not settings.hindi_term_fixes or not translated:
        return translated
    for term, unless, wrong, right in _TERM_FIXES:
        if term.search(source) and not (unless and unless.search(source)):
            translated = wrong.sub(right, translated)
    return translated


# translate_text() and translate_texts() keep their code unchanged above; these
# wrappers (same names, same signatures, so every caller gets them) only add
# fix_terms() on each finished text. With HINDI_TERM_FIXES=false fix_terms()
# returns the text untouched, i.e. exactly the earlier output.
_translate_text_without_term_fixes = translate_text
_translate_texts_without_term_fixes = translate_texts


def translate_text(text: str, target_lang: str) -> str:  # noqa: F811
    return fix_terms(text, _translate_text_without_term_fixes(text, target_lang), target_lang)


def translate_texts(texts: list[str], target_lang: str, batch_size: int = TRANSLATION_BATCH_SIZE) -> list[str]:  # noqa: F811
    out = _translate_texts_without_term_fixes(texts, target_lang, batch_size)
    return [fix_terms(source, translated, target_lang) for source, translated in zip(texts, out)]
