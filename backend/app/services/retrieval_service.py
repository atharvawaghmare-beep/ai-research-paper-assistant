from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import TypeVar

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config.settings import get_settings
from app.models.document_chunk import DocumentChunk
from app.models.uploaded_paper import UploadedPaper
from app.services import embedding_service, faiss_index_service

settings = get_settings()

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")

DEFAULT_TOP_K = 5
DEFAULT_VECTOR_CANDIDATES = 200
DEFAULT_RERANK_CANDIDATES = 20
DEFAULT_VECTOR_WEIGHT = 0.5


@dataclass
class RetrievedChunk:
    chunk_id: int
    paper_id: int
    paper_title: str
    chunk_index: int
    content: str
    page_start: int
    page_end: int
    vector_score: float
    bm25_score: float
    hybrid_score: float
    rerank_score: float


_cross_encoder_lock = threading.Lock()


@lru_cache
def _load_cross_encoder() -> CrossEncoder:
    return CrossEncoder(settings.reranker_model_name)


def get_cross_encoder() -> CrossEncoder:
    """Lazily load and cache the reranking cross-encoder for the process
    lifetime, same reasoning (and same first-load lock) as embedding_service's
    model cache."""
    with _cross_encoder_lock:
        return _load_cross_encoder()


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _normalize(values: dict[int, float]) -> dict[int, float]:
    if not values:
        return {}
    lo, hi = min(values.values()), max(values.values())
    if hi - lo < 1e-9:
        return dict.fromkeys(values, 0.0)
    return {key: (value - lo) / (hi - lo) for key, value in values.items()}


_HasPaperId = TypeVar("_HasPaperId", DocumentChunk, RetrievedChunk)


def _ensure_paper_coverage(chunks: list[_HasPaperId], paper_ids: list[int], limit: int) -> list[_HasPaperId]:
    """Truncate an already best-first-sorted list to `limit`, but when comparing
    multiple papers, don't let truncation silently drop every candidate from one
    of them — swap in that paper's best remaining candidate for the weakest kept
    one. Without this, a comparison question can end up citing only the
    higher-scoring paper and never mention the other, which defeats the point of
    a multi-paper query. No-op for a single-paper request."""
    if len(paper_ids) <= 1 or len(chunks) <= limit:
        return chunks[:limit]

    selected = chunks[:limit]
    covered = {chunk.paper_id for chunk in selected}
    missing = [pid for pid in paper_ids if pid not in covered]
    if not missing:
        return selected

    remaining = chunks[limit:]
    replace_at = len(selected) - 1  # bump the weakest kept candidate first, then next-weakest, ...
    for paper_id in missing:
        if replace_at < 0:
            break
        best = next((chunk for chunk in remaining if chunk.paper_id == paper_id), None)
        if best is not None:
            selected[replace_at] = best
            replace_at -= 1
    return selected


def retrieve_chunks(
    db: Session,
    paper_ids: list[int],
    query: str,
    top_k: int = DEFAULT_TOP_K,
    vector_candidates: int = DEFAULT_VECTOR_CANDIDATES,
    rerank_candidates: int = DEFAULT_RERANK_CANDIDATES,
    vector_weight: float = DEFAULT_VECTOR_WEIGHT,
) -> list[RetrievedChunk]:
    """Hybrid retrieval: vector search (FAISS) + BM25 over the target paper(s)'
    chunks, combined by a weighted sum, then reranked by a cross-encoder.

    The FAISS index is global (all papers), so step 1 searches it widely and
    step 2 restricts to the requested paper(s) via a DB query — simpler to
    keep in sync than a per-paper index, at the cost of an occasional miss if
    a paper's relevant chunk falls outside the wide candidate window (mitigated
    by `vector_candidates` defaulting high relative to a typical paper's chunk count).
    """
    query = query.strip()
    if not paper_ids or not query:
        return []

    # 1. Vector search, cast wide across the whole index.
    query_vector = embedding_service.embed_texts([query])[0]
    candidate_size = min(vector_candidates, faiss_index_service.index_size())
    vector_hits = faiss_index_service.search(query_vector, k=candidate_size) if candidate_size else []
    vector_scores_by_chunk_id = dict(vector_hits)

    # 2. Load every chunk for the target paper(s) — BM25 needs the full
    #    per-paper corpus, and this also resolves the chunk rows for step 1's hits.
    statement = select(DocumentChunk).where(DocumentChunk.paper_id.in_(paper_ids))
    chunks = list(db.scalars(statement))
    if not chunks:
        return []

    titles_by_paper_id = {
        paper.id: paper.title
        for paper in db.scalars(select(UploadedPaper).where(UploadedPaper.id.in_(paper_ids)))
    }

    # 3. BM25 over that paper's chunks.
    tokenized_corpus = [_tokenize(chunk.content) for chunk in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    bm25_scores = bm25.get_scores(_tokenize(query))
    bm25_by_chunk_id = {chunk.id: float(score) for chunk, score in zip(chunks, bm25_scores)}

    # 4. Combine: min-max normalize each score set within this candidate pool,
    #    then a simple weighted sum. A chunk BM25 alone found (or vector search
    #    alone found) still competes — the union is what makes this "hybrid".
    vector_norm = _normalize(vector_scores_by_chunk_id)
    bm25_norm = _normalize(bm25_by_chunk_id)
    hybrid_scores = {
        chunk.id: vector_weight * vector_norm.get(chunk.id, 0.0) + (1 - vector_weight) * bm25_norm.get(chunk.id, 0.0)
        for chunk in chunks
    }

    ranked = sorted(chunks, key=lambda c: hybrid_scores.get(c.id, 0.0), reverse=True)
    candidates = _ensure_paper_coverage(ranked, paper_ids, rerank_candidates)
    if not candidates:
        return []

    # 5. Cross-encoder reranking over the shortlist — this is what actually
    #    picks the final top_k, the hybrid score above only narrows the field.
    cross_encoder = get_cross_encoder()
    pairs = [(query, chunk.content) for chunk in candidates]
    rerank_scores = cross_encoder.predict(pairs)

    results = [
        RetrievedChunk(
            chunk_id=chunk.id,
            paper_id=chunk.paper_id,
            paper_title=titles_by_paper_id.get(chunk.paper_id, "Untitled paper"),
            chunk_index=chunk.chunk_index,
            content=chunk.content,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            vector_score=vector_scores_by_chunk_id.get(chunk.id, 0.0),
            bm25_score=bm25_by_chunk_id.get(chunk.id, 0.0),
            hybrid_score=hybrid_scores.get(chunk.id, 0.0),
            rerank_score=float(score),
        )
        for chunk, score in zip(candidates, rerank_scores)
    ]
    results.sort(key=lambda r: r.rerank_score, reverse=True)
    return _ensure_paper_coverage(results, paper_ids, top_k)


# --- Phase 23: retrieval for the chat assistant ------------------------------
# Built only from the functions above; retrieve_chunks() and its defaults are
# unchanged for every existing caller (rag_service, concept_service).

CHAT_TOP_K = 8
_CHAT_CANDIDATES_PER_QUERY = 12
_CHAT_RERANK_POOL = 14
_RRF_K = 60
_WINDOW_SENTENCES = 3
_WINDOW_MAX_CHARS = 450
# The cross-encoder runs on the CPU at ~70 pairs/s; 14 chunks x 6 windows keeps
# the window pass near one second.
_MAX_WINDOWS_PER_CHUNK = 7
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def _sentence_windows(text: str) -> list[str]:
    """Overlapping windows of ~3 sentences (at most ~450 chars) over a chunk.
    Units are sentences, and a long unit without sentence punctuation (table
    rows, lists) is cut at its line breaks, so the one sentence that answers a
    question after a long table gets its own window instead of scoring with
    the table that dominates the whole chunk."""
    units: list[str] = []
    for sentence in _SENTENCE_RE.split(text):
        if len(sentence) <= _WINDOW_MAX_CHARS:
            units.append(" ".join(sentence.split()))
            continue
        piece = ""
        for line in sentence.splitlines():
            line = " ".join(line.split())
            if piece and len(piece) + len(line) + 1 > _WINDOW_MAX_CHARS // 2:
                units.append(piece)
                piece = line
            else:
                piece = f"{piece} {line}".strip()
        if piece:
            units.append(piece)
    units = [u for u in units if u]
    windows: list[str] = []
    start = 0
    while start < len(units):
        end, size = start, 0
        while end < len(units) and end - start < _WINDOW_SENTENCES and (end == start or size + len(units[end]) <= _WINDOW_MAX_CHARS):
            size += len(units[end]) + 1
            end += 1
        windows.append(" ".join(units[start:end]))
        if end >= len(units):
            break
        start = max(end - 1, start + 1)  # overlap by one unit
    if len(windows) > _MAX_WINDOWS_PER_CHUNK:
        # Keep evenly spread windows, always including the first and the last.
        stride = (len(windows) - 1) / (_MAX_WINDOWS_PER_CHUNK - 1)
        windows = [windows[round(i * stride)] for i in range(_MAX_WINDOWS_PER_CHUNK)]
    return windows


def retrieve_for_chat(
    db: Session,
    paper_ids: list[int],
    queries: list[str],
    top_k: int = CHAT_TOP_K,
    precomputed: dict[str, list[RetrievedChunk]] | None = None,
    score_query: str | None = None,
) -> list[RetrievedChunk]:
    """Chat retrieval: every query goes through the existing hybrid search
    (retrieve_chunks, with a wider shortlist), the per-query rankings are fused
    by reciprocal rank, then each candidate is re-scored by its best ~3-sentence
    window with the same cross-encoder, and the top `top_k` are returned (paper
    coverage kept for multi-paper sessions). When a chunk's best window is its
    last one, the following chunk is added too, since the answer may continue
    there. `rerank_score` on the results is the best window score."""
    queries = [q.strip() for q in queries if q and q.strip()]
    if not paper_ids or not queries:
        return []

    # Phase 26: RETRIEVAL_INDEX_VERSION=v2 serves chat from the structure-aware
    # v2 index when every requested paper has one ready; otherwise (and with the
    # default v1) the code below runs exactly as before.
    if settings.retrieval_index_version == "v2":
        from app.services import reindex_v2_service, retrieval_v2_service

        if reindex_v2_service.ready_for(db, paper_ids):
            return retrieval_v2_service.retrieve_for_chat_v2(db, paper_ids, queries, top_k)

    fused: dict[int, float] = {}
    by_id: dict[int, RetrievedChunk] = {}
    question_ranking: dict[int, float] = {}  # whole-chunk scores vs `score_query`, when it is one of the queries
    for query in queries:
        # `precomputed` (optional, fast chat): this exact query's
        # retrieve_chunks() result, already computed in parallel — identical.
        if precomputed is not None and query in precomputed:
            ranked = precomputed[query]
        else:
            ranked = retrieve_chunks(db, paper_ids, query, top_k=_CHAT_CANDIDATES_PER_QUERY)
        if score_query and query == score_query.strip():
            question_ranking = {chunk.chunk_id: chunk.rerank_score for chunk in ranked}
        for rank, chunk in enumerate(ranked):
            fused[chunk.chunk_id] = fused.get(chunk.chunk_id, 0.0) + 1.0 / (_RRF_K + rank + 1)
            # Keep the chunk's best whole-chunk score across the queries.
            if chunk.chunk_id not in by_id or chunk.rerank_score > by_id[chunk.chunk_id].rerank_score:
                by_id[chunk.chunk_id] = chunk
    if not fused:
        return []

    pool = sorted(by_id.values(), key=lambda c: fused[c.chunk_id], reverse=True)
    pool = _ensure_paper_coverage(pool, paper_ids, _CHAT_RERANK_POOL)

    if score_query and score_query.strip():
        return _rank_by_question(db, paper_ids, pool, score_query.strip(), top_k, question_ranking)

    # Windows are scored against the main query only (the first one — the
    # assistant puts its cleaned-up rewrite there), to stay within budget.
    main_query = queries[0]
    pairs: list[tuple[str, str]] = []
    owners: list[tuple[int, int, int]] = []  # (chunk position in pool, window index, window count)
    for position, chunk in enumerate(pool):
        windows = _sentence_windows(chunk.content) or [chunk.content]
        for window_index, window in enumerate(windows):
            pairs.append((main_query, window))
            owners.append((position, window_index, len(windows)))
    scores = get_cross_encoder().predict(pairs) if pairs else []

    best: dict[int, tuple[float, bool]] = {}
    for (position, window_index, count), score in zip(owners, scores):
        current = best.get(position)
        if current is None or float(score) > current[0]:
            best[position] = (float(score), window_index == count - 1 and count > 1)

    rescored = []
    for position, chunk in enumerate(pool):
        window_score, ends_at_tail = best.get(position, (chunk.rerank_score, False))
        # A chunk keeps the better of its best window and its whole-chunk score.
        chunk.rerank_score = max(window_score, chunk.rerank_score)
        rescored.append((chunk, ends_at_tail and window_score >= chunk.rerank_score))
    rescored.sort(key=lambda item: item[0].rerank_score, reverse=True)

    selected = _ensure_paper_coverage([chunk for chunk, _ in rescored], paper_ids, top_k)
    tail_ids = {chunk.chunk_id for chunk, ends_at_tail in rescored if ends_at_tail}
    selected_keys = {(c.paper_id, c.chunk_index) for c in selected}
    followers: list[RetrievedChunk] = []
    for chunk in selected[: top_k // 2]:  # only for the strongest hits, so the prompt stays bounded
        if chunk.chunk_id not in tail_ids or (chunk.paper_id, chunk.chunk_index + 1) in selected_keys:
            continue
        nxt = db.scalar(
            select(DocumentChunk).where(
                DocumentChunk.paper_id == chunk.paper_id, DocumentChunk.chunk_index == chunk.chunk_index + 1
            )
        )
        if nxt is None:
            continue
        followers.append(
            RetrievedChunk(
                chunk_id=nxt.id,
                paper_id=nxt.paper_id,
                paper_title=chunk.paper_title,
                chunk_index=nxt.chunk_index,
                content=nxt.content,
                page_start=nxt.page_start,
                page_end=nxt.page_end,
                vector_score=0.0,
                bm25_score=0.0,
                hybrid_score=0.0,
                rerank_score=chunk.rerank_score,
            )
        )
        selected_keys.add((nxt.paper_id, nxt.chunk_index))
    return selected + followers


def _rank_by_question(
    db: Session,
    paper_ids: list[int],
    pool: list[RetrievedChunk],
    question: str,
    top_k: int,
    question_ranking: dict[int, float],
) -> list[RetrievedChunk]:
    """CHAT_SEARCH_QUESTION_SCORING: the same candidate pool (rewrite + question,
    fused), ranked by how well each passage answers the user's own question —
    its best ~3-sentence window plus the whole passage, both scored by the
    cross-encoder against the question. The windows used to be scored against
    the model's rewrite, which can drift off topic (dev adam-02: "What is the
    dimension of the image vectors?" -> "adam algorithm"). Dev split (107
    questions, same query plans): MRR 0.610 -> 0.733 [paired +0.123, 95% CI
    +0.063..+0.183], R@1 0.463 -> 0.631, R@5 0.794 -> 0.879, section acc@1
    0.626 -> 0.757 (eval/retrieval/ablate_chat_search.py). Followers (the next
    chunk after a strong hit whose best window is its last) as before.
    NOT the default: on the frozen test split (measured once, full pipeline) MRR
    0.718 -> 0.724 [paired +0.006, CI -0.043..+0.057] and section acc@1 0.787 ->
    0.707 [-0.080, CI -0.160..-0.013], so the dev gain did not carry over."""
    cross_encoder = get_cross_encoder()
    missing = [chunk for chunk in pool if chunk.chunk_id not in question_ranking]
    chunk_scores = dict(question_ranking)
    if missing:
        for chunk, score in zip(missing, cross_encoder.predict([(question, chunk.content) for chunk in missing])):
            chunk_scores[chunk.chunk_id] = float(score)

    pairs: list[tuple[str, str]] = []
    owners: list[tuple[int, int, int]] = []
    for position, chunk in enumerate(pool):
        windows = _sentence_windows(chunk.content) or [chunk.content]
        for window_index, window in enumerate(windows):
            pairs.append((question, window))
            owners.append((position, window_index, len(windows)))
    scores = cross_encoder.predict(pairs) if pairs else []
    best: dict[int, tuple[float, bool]] = {}
    for (position, window_index, count), score in zip(owners, scores):
        current = best.get(position)
        if current is None or float(score) > current[0]:
            best[position] = (float(score), window_index == count - 1 and count > 1)

    ranked: list[tuple[float, RetrievedChunk, bool]] = []
    for position, chunk in enumerate(pool):
        chunk_score = chunk_scores[chunk.chunk_id]
        window_score, ends_at_tail = best.get(position, (chunk_score, False))
        chunk.rerank_score = max(window_score, chunk_score)  # same scale as before for anything that reads it
        ranked.append((window_score + chunk_score, chunk, ends_at_tail))
    ranked.sort(key=lambda item: item[0], reverse=True)

    selected = _ensure_paper_coverage([chunk for _, chunk, _ in ranked], paper_ids, top_k)
    tail_ids = {chunk.chunk_id for _, chunk, ends_at_tail in ranked if ends_at_tail}
    selected_keys = {(c.paper_id, c.chunk_index) for c in selected}
    followers: list[RetrievedChunk] = []
    for chunk in selected[: top_k // 2]:
        if chunk.chunk_id not in tail_ids or (chunk.paper_id, chunk.chunk_index + 1) in selected_keys:
            continue
        nxt = db.scalar(
            select(DocumentChunk).where(DocumentChunk.paper_id == chunk.paper_id, DocumentChunk.chunk_index == chunk.chunk_index + 1)
        )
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
