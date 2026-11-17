"""Phase 26: the explicit, resumable "re-process with chunker v2" job.

build_paper_v2() chunks one paper with chunking_v2_service (unless it already
has v2 chunks), embeds them for the requested index (embedder + contextual
header setting) and records the job in retrieval_index_v2_jobs, whose status
(pending | running | ready | failed) is polled like paper processing. v1 chunks,
embeddings and the v1 FAISS index are never read for writing or changed.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.models.document_chunk_v2 import DocumentChunkV2, RetrievalIndexV2Job
from app.models.uploaded_paper import UploadedPaper
from app.services import chunking_v2_service, index_v2_service

logger = logging.getLogger(__name__)


def _job(db: Session, paper_id: int, key: str) -> RetrievalIndexV2Job:
    job = db.scalar(select(RetrievalIndexV2Job).where(RetrievalIndexV2Job.paper_id == paper_id, RetrievalIndexV2Job.index_key == key))
    if job is None:
        job = RetrievalIndexV2Job(paper_id=paper_id, index_key=key, status="pending")
        db.add(job)
        db.commit()
        db.refresh(job)
    return job


def rechunk(db: Session, paper: UploadedPaper) -> list[DocumentChunkV2]:
    """(Re)create the paper's v2 chunks; drops its old v2 vectors from every v2
    index and resets that paper's v2 jobs (their vectors no longer exist)."""
    old_ids = list(db.scalars(select(DocumentChunkV2.id).where(DocumentChunkV2.paper_id == paper.id)))
    if old_ids:
        index_v2_service.remove_everywhere(old_ids)
        db.execute(delete(DocumentChunkV2).where(DocumentChunkV2.paper_id == paper.id))
        db.execute(delete(RetrievalIndexV2Job).where(RetrievalIndexV2Job.paper_id == paper.id))
        db.commit()
    results = chunking_v2_service.chunk_paper_v2(Path(paper.storage_path))
    rows = [
        DocumentChunkV2(
            paper_id=paper.id,
            chunker_version=chunking_v2_service.CHUNKER_VERSION,
            chunk_index=c.chunk_index,
            content=c.content,
            token_count=c.token_count,
            character_start=c.character_start,
            character_end=c.character_end,
            page_start=c.page_start,
            page_end=c.page_end,
            section_index=c.section_index,
            section_title=c.section_title,
            subsection_title=c.subsection_title,
            chunk_type=c.chunk_type,
            caption=c.caption,
        )
        for c in results
    ]
    db.add_all(rows)
    db.commit()
    return list(db.scalars(select(DocumentChunkV2).where(DocumentChunkV2.paper_id == paper.id).order_by(DocumentChunkV2.chunk_index)))


def build_paper_v2(db: Session, paper: UploadedPaper, key: str | None = None, force_rechunk: bool = False) -> RetrievalIndexV2Job:
    key = key or index_v2_service.index_key()
    _, embedder, headers = index_v2_service._parse_key(key)
    job = _job(db, paper.id, key)
    job.status, job.error = "running", None
    db.commit()
    started = time.perf_counter()
    try:
        chunks = list(db.scalars(select(DocumentChunkV2).where(DocumentChunkV2.paper_id == paper.id).order_by(DocumentChunkV2.chunk_index)))
        if force_rechunk or not chunks:
            chunks = rechunk(db, paper)
            job = _job(db, paper.id, key)  # rechunk() reset the paper's jobs
            job.status = "running"
            db.commit()
        searchable = [c for c in chunks if c.chunk_type != "references"]
        texts = [chunking_v2_service.embedding_text(c, paper.title, headers) for c in searchable]
        vectors = index_v2_service.embed_passages(texts, embedder)
        index_v2_service.add(key, [c.id for c in searchable], vectors)
        job.status, job.chunk_count, job.seconds = "ready", len(chunks), round(time.perf_counter() - started, 2)
    except Exception as error:  # surfaced through the job status, never silent
        logger.exception("v2 indexing failed for paper %s (%s)", paper.id, key)
        db.rollback()
        job = _job(db, paper.id, key)
        job.status, job.error = "failed", str(error)[:2000]
    db.commit()
    return job


def ready_for(db: Session, paper_ids: list[int], key: str | None = None) -> bool:
    """True when every paper has a ready v2 index for this key."""
    key = key or index_v2_service.index_key()
    ready = set(
        db.scalars(
            select(RetrievalIndexV2Job.paper_id).where(
                RetrievalIndexV2Job.paper_id.in_(paper_ids), RetrievalIndexV2Job.index_key == key, RetrievalIndexV2Job.status == "ready"
            )
        )
    )
    return bool(paper_ids) and all(pid in ready for pid in paper_ids)


def run_in_background(paper_id: int, key: str | None = None, force_rechunk: bool = False) -> None:
    """Entry point for a FastAPI background task (own DB session)."""
    from app.config.database import SessionLocal

    db = SessionLocal()
    try:
        paper = db.get(UploadedPaper, paper_id)
        if paper is not None:
            build_paper_v2(db, paper, key, force_rechunk)
    finally:
        db.close()
