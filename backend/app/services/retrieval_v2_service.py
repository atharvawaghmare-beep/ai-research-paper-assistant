"""Phase 26: chat retrieval over the v2 index (structure-aware chunks).

Same pipeline as retrieval_service.retrieve_for_chat (hybrid vector + BM25 per
query, reciprocal-rank fusion, cross-encoder re-scoring by the best ~3-sentence
window, the following chunk added when the answer may continue there), but over
document_chunks_v2 with:
- the reference list excluded from Q&A retrieval;
- vectors from the v2 FAISS index of the configured embedder (with or without
  the "<paper> › <section> › <subsection>:" contextual header);
- optional scientific BM25 tokens: "resnet-152", "top-5", "3.57%" kept whole
  in addition to their parts;
- optional section routing: when a query names one of the paper's sections
  ("in the experiments section ..."), that section's chunks are ranked first,
  then the rest;
- optional caption routing: "In Table 2, ..." / "What does Figure 4 show?"
  ranks the chunks carrying that table's/figure's caption first;
- table chunks are scored with their table's caption in front, caption chunks
  from the caption on (figure text extracted before it is left out of scoring).
Returns retrieval_service.RetrievedChunk objects, so the assistant, citation
code and prompts are unchanged; v2 chunk ids start at 1,000,000,000.
"""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config.settings import get_settings
from app.models.document_chunk_v2 import DocumentChunkV2
from app.models.uploaded_paper import UploadedPaper
from app.services import index_v2_service
from app.services.retrieval_service import (
    _CHAT_CANDIDATES_PER_QUERY,
    _CHAT_RERANK_POOL,
    _RRF_K,
    CHAT_TOP_K,
    DEFAULT_RERANK_CANDIDATES,
    DEFAULT_VECTOR_WEIGHT,
    RetrievedChunk,
    _ensure_paper_coverage,
    _normalize,
    _sentence_windows,
    get_cross_encoder,
)

_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_SCI_RE = re.compile(r"[A-Za-z0-9]+(?:[-.][A-Za-z0-9]+)+%?|\d+(?:\.\d+)?%")
_NUMBERING_RE = re.compile(r"^\s*(?:[0-9]+(?:\.[0-9]+)*|[IVXLC]+|[A-H])[.)]?\s+")
_SECTION_CUE_RE = re.compile(r"\b(section|chapter|part|subsection)\b", re.IGNORECASE)
_FIGTAB_REF_RE = re.compile(r"\b(table|fig(?:ure)?\.?)\s*([0-9]+|[IVX]+)\b", re.IGNORECASE)


def _scoring_text(chunk) -> str:
    """What BM25 and the cross-encoder score: a table chunk with its caption in
    front, a caption chunk from its caption on; the stored content otherwise."""
    caption = getattr(chunk, "caption", None)
    if caption and chunk.chunk_type == "table" and caption[:20] not in chunk.content:
        return f"{caption}\n{chunk.content}"
    if caption and chunk.chunk_type == "caption":
        at = chunk.content.find(caption[:25])
        if at > 0:
            return chunk.content[at:]
    return chunk.content


def caption_refs(query: str) -> set[tuple[str, str]]:
    """("table" | "figure", number) pairs a query names: "Table 2", "Fig. 4"."""
    return {("table" if kind.lower().startswith("tab") else "figure", number.upper()) for kind, number in _FIGTAB_REF_RE.findall(query)}


def _caption_matches(chunk, refs: set[tuple[str, str]]) -> bool:
    caption = getattr(chunk, "caption", None)
    if not caption or not refs:
        return False
    head = caption.lower()
    for kind, number in refs:
        prefix = r"^\s*table\s*" if kind == "table" else r"^\s*fig(?:ure)?\.?\s*"
        if re.match(prefix + re.escape(number.lower()) + r"\b", head):
            return True
    return False


def _tokenize(text: str, sci: bool) -> list[str]:
    text = text.lower()
    tokens = _WORD_RE.findall(text)
    if sci:
        tokens += _SCI_RE.findall(text)
    return tokens


def _title_key(title: str | None) -> str:
    return " ".join(_WORD_RE.findall(_NUMBERING_RE.sub("", title or "").lower()))


def routed_sections(query: str, chunks: list[DocumentChunkV2]) -> set[tuple[int, str | None]]:
    """(section_index, subsection_title) pairs the query names, e.g. "in the
    Experiments section" or "in Related Work". A title must be at least 4
    characters, and either the query says section/chapter/part or the title
    follows "in the"/"in" — so "what method ..." doesn't route to "Method"."""
    q = " ".join(_WORD_RE.findall(query.lower()))
    cue = bool(_SECTION_CUE_RE.search(query))
    found: set[tuple[int, str | None]] = set()
    seen: set[tuple[int, str | None]] = set()
    for chunk in chunks:
        if chunk.section_index is None:
            continue
        for title, target in ((chunk.section_title, (chunk.section_index, None)), (chunk.subsection_title, (chunk.section_index, chunk.subsection_title))):
            if not title or target in seen:
                continue
            seen.add(target)
            key = _title_key(title)
            if len(key) < 4 or not re.search(rf"\b{re.escape(key)}\b", q):
                continue
            if cue or re.search(rf"\bin (?:the )?{re.escape(key)}\b", q):
                found.add(target)
    return found


def _in_route(chunk, route: set[tuple[int, str | None]], refs: set[tuple[str, str]] = frozenset()) -> bool:
    if _caption_matches(chunk, refs):
        return True
    return any(chunk.section_index == s and (sub is None or chunk.subsection_title == sub) for s, sub in route)


def _searchable(db: Session, paper_ids: list[int]) -> list[DocumentChunkV2]:
    return list(
        db.scalars(
            select(DocumentChunkV2)
            .where(DocumentChunkV2.paper_id.in_(paper_ids), DocumentChunkV2.chunk_type != "references")
            .order_by(DocumentChunkV2.paper_id, DocumentChunkV2.chunk_index)
        )
    )


def retrieve_chunks_v2(
    db: Session,
    paper_ids: list[int],
    query: str,
    top_k: int,
    rerank_candidates: int = DEFAULT_RERANK_CANDIDATES,
    vector_weight: float = DEFAULT_VECTOR_WEIGHT,
    chunks: list[DocumentChunkV2] | None = None,
) -> list[RetrievedChunk]:
    settings = get_settings()
    query = query.strip()
    chunks = chunks if chunks is not None else _searchable(db, paper_ids)
    if not query or not chunks:
        return []
    key = index_v2_service.index_key()
    vector_scores = index_v2_service.search(key, query, k=max(200, index_v2_service.size(key)))
    ids = {c.id for c in chunks}
    vector_scores = {i: s for i, s in vector_scores.items() if i in ids}

    sci = settings.retrieval_v2_sci_bm25
    bm25 = BM25Okapi([_tokenize(_scoring_text(c), sci) for c in chunks])
    bm25_scores = {c.id: float(s) for c, s in zip(chunks, bm25.get_scores(_tokenize(query, sci)))}

    vector_norm, bm25_norm = _normalize(vector_scores), _normalize(bm25_scores)
    hybrid = {c.id: vector_weight * vector_norm.get(c.id, 0.0) + (1 - vector_weight) * bm25_norm.get(c.id, 0.0) for c in chunks}
    route = routed_sections(query, chunks) if settings.retrieval_v2_section_routing else set()
    refs = caption_refs(query) if settings.retrieval_v2_caption_routing else set()
    ranked = sorted(chunks, key=lambda c: (_in_route(c, route, refs), hybrid.get(c.id, 0.0)), reverse=True)
    candidates = _ensure_paper_coverage(ranked, paper_ids, rerank_candidates)
    if not candidates:
        return []
    scores = get_cross_encoder().predict([(query, _scoring_text(c)) for c in candidates])
    titles = {p.id: p.title for p in db.scalars(select(UploadedPaper).where(UploadedPaper.id.in_(paper_ids)))}
    results = [
        RetrievedChunk(
            chunk_id=c.id,
            paper_id=c.paper_id,
            paper_title=titles.get(c.paper_id, "Untitled paper"),
            chunk_index=c.chunk_index,
            content=c.content,
            page_start=c.page_start,
            page_end=c.page_end,
            vector_score=vector_scores.get(c.id, 0.0),
            bm25_score=bm25_scores.get(c.id, 0.0),
            hybrid_score=hybrid.get(c.id, 0.0),
            rerank_score=float(s),
        )
        for c, s in zip(candidates, scores)
    ]
    results.sort(key=lambda r: r.rerank_score, reverse=True)
    return _ensure_paper_coverage(results, paper_ids, top_k)


def retrieve_for_chat_v2(db: Session, paper_ids: list[int], queries: list[str], top_k: int = CHAT_TOP_K) -> list[RetrievedChunk]:
    """retrieval_service.retrieve_for_chat over the v2 index (see module doc)."""
    queries = [q.strip() for q in queries if q and q.strip()]
    if not paper_ids or not queries:
        return []
    settings = get_settings()
    chunks = _searchable(db, paper_ids)
    by_chunk = {c.id: c for c in chunks}
    route: set[tuple[int, str | None]] = set()
    refs: set[tuple[str, str]] = set()
    for q in queries:
        if settings.retrieval_v2_section_routing:
            route |= routed_sections(q, chunks)
        if settings.retrieval_v2_caption_routing:
            refs |= caption_refs(q)

    fused: dict[int, float] = {}
    by_id: dict[int, RetrievedChunk] = {}
    for query in queries:
        for rank, chunk in enumerate(retrieve_chunks_v2(db, paper_ids, query, top_k=_CHAT_CANDIDATES_PER_QUERY, chunks=chunks)):
            fused[chunk.chunk_id] = fused.get(chunk.chunk_id, 0.0) + 1.0 / (_RRF_K + rank + 1)
            if chunk.chunk_id not in by_id or chunk.rerank_score > by_id[chunk.chunk_id].rerank_score:
                by_id[chunk.chunk_id] = chunk
    if not fused:
        return []
    pool = sorted(by_id.values(), key=lambda c: fused[c.chunk_id], reverse=True)
    pool = _ensure_paper_coverage(pool, paper_ids, _CHAT_RERANK_POOL)

    main_query = queries[0]
    pairs, owners = [], []
    for position, chunk in enumerate(pool):
        text = _scoring_text(by_chunk[chunk.chunk_id])
        windows = _sentence_windows(text) or [text]
        for window_index, window in enumerate(windows):
            pairs.append((main_query, window))
            owners.append((position, window_index, len(windows)))
    scores = get_cross_encoder().predict(pairs) if pairs else []
    best: dict[int, tuple[float, bool]] = {}
    for (position, window_index, count), score in zip(owners, scores):
        if position not in best or float(score) > best[position][0]:
            best[position] = (float(score), window_index == count - 1 and count > 1)

    rescored = []
    for position, chunk in enumerate(pool):
        window_score, ends_at_tail = best.get(position, (chunk.rerank_score, False))
        chunk.rerank_score = max(window_score, chunk.rerank_score)
        rescored.append((chunk, ends_at_tail and window_score >= chunk.rerank_score))
    # Section routing: the named section's chunks first, then the rest.
    rescored.sort(key=lambda item: (_in_route(by_chunk[item[0].chunk_id], route, refs), item[0].rerank_score), reverse=True)

    selected = _ensure_paper_coverage([c for c, _ in rescored], paper_ids, top_k)
    tail_ids = {c.chunk_id for c, tail in rescored if tail}
    selected_keys = {(c.paper_id, c.chunk_index) for c in selected}
    followers: list[RetrievedChunk] = []
    index_of = {(c.paper_id, c.chunk_index): c for c in chunks}
    for chunk in selected[: top_k // 2]:
        if chunk.chunk_id not in tail_ids or (chunk.paper_id, chunk.chunk_index + 1) in selected_keys:
            continue
        nxt = index_of.get((chunk.paper_id, chunk.chunk_index + 1))
        if nxt is None:
            continue
        followers.append(
            RetrievedChunk(
                chunk_id=nxt.id, paper_id=nxt.paper_id, paper_title=chunk.paper_title, chunk_index=nxt.chunk_index,
                content=nxt.content, page_start=nxt.page_start, page_end=nxt.page_end,
                vector_score=0.0, bm25_score=0.0, hybrid_score=0.0, rerank_score=chunk.rerank_score,
            )
        )
        selected_keys.add((nxt.paper_id, nxt.chunk_index))
    return selected + followers
