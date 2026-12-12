from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Integer
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base
from app.utils.time import utc_now


class PaperComparison(Base):
    """One comparison on the Compare page: which papers (in the order picked)
    and the multi-paper chat session asked from it, so it can be reopened later
    and removed when no longer wanted."""

    __tablename__ = "paper_comparisons"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    chat_session_id: Mapped[int | None] = mapped_column(
        ForeignKey("chat_sessions.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    items: Mapped[list[PaperComparisonPaper]] = relationship(
        cascade="all, delete-orphan", order_by="PaperComparisonPaper.position", lazy="selectin"
    )


class PaperComparisonPaper(Base):
    __tablename__ = "paper_comparison_papers"

    comparison_id: Mapped[int] = mapped_column(
        ForeignKey("paper_comparisons.id", ondelete="CASCADE"), primary_key=True
    )
    # A deleted paper simply drops out of the comparisons it was in.
    paper_id: Mapped[int] = mapped_column(ForeignKey("uploaded_papers.id", ondelete="CASCADE"), primary_key=True)
    position: Mapped[int] = mapped_column(Integer, nullable=False)
