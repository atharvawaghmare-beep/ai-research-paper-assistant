from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Identity, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.utils.time import utc_now

# Phase 26: chunks of the structure-aware chunker (chunking_v2_service), kept in
# their own table next to the v1 `document_chunks` rows, which stay untouched and
# in use while RETRIEVAL_INDEX_VERSION=v1. Ids start at 1,000,000,000 so a v2
# chunk id never equals a v1 chunk id (citations and analytics key on chunk_id).
V2_CHUNK_ID_START = 1_000_000_000


class DocumentChunkV2(Base):
    __tablename__ = "document_chunks_v2"
    __table_args__ = (
        UniqueConstraint("paper_id", "chunker_version", "chunk_index", name="uq_document_chunks_v2_paper_version_index"),
    )

    id: Mapped[int] = mapped_column(Integer, Identity(start=V2_CHUNK_ID_START), primary_key=True)
    paper_id: Mapped[int] = mapped_column(ForeignKey("uploaded_papers.id", ondelete="CASCADE"), index=True, nullable=False)
    chunker_version: Mapped[str] = mapped_column(String(16), nullable=False, default="v2")
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    character_start: Mapped[int] = mapped_column(Integer, nullable=False)
    character_end: Mapped[int] = mapped_column(Integer, nullable=False)
    page_start: Mapped[int] = mapped_column(Integer, nullable=False)
    page_end: Mapped[int] = mapped_column(Integer, nullable=False)
    # Index into paper_structure_service's sections (None = after the main text:
    # references, appendices); titles are copied so citations can say
    # "Section 4.2 · p. 7" without re-parsing the PDF.
    section_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    section_title: Mapped[str | None] = mapped_column(String(300), nullable=True)
    subsection_title: Mapped[str | None] = mapped_column(String(300), nullable=True)
    # text | table | caption | references | appendix
    chunk_type: Mapped[str] = mapped_column(String(16), nullable=False, default="text")
    # The table/figure caption a chunk belongs to (see chunking_v2_service).
    caption: Mapped[str | None] = mapped_column(String(300), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)


class RetrievalIndexV2Job(Base):
    """One row per paper and v2 index (chunker version + embedder + header
    setting): the status of the explicit, resumable re-processing job, polled
    like paper processing."""

    __tablename__ = "retrieval_index_v2_jobs"
    __table_args__ = (UniqueConstraint("paper_id", "index_key", name="uq_retrieval_index_v2_jobs_paper_key"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    paper_id: Mapped[int] = mapped_column(ForeignKey("uploaded_papers.id", ondelete="CASCADE"), index=True, nullable=False)
    index_key: Mapped[str] = mapped_column(String(200), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="pending")  # pending | running | ready | failed
    chunk_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    seconds: Mapped[float | None] = mapped_column(nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)
