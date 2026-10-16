from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, String, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.utils.time import utc_now


class RecommendationSnapshot(Base):
    """The recommendation set computed for one set of categories in a user's library.

    `library_signature` fingerprints which categories the library covers (each paper's
    arXiv labels, or the classifier's primary + also-relevant
    categories for papers without them) — not view counts — so the dashboard
    shows the same recommendations for the same library, including after a
    refresh or a restart, and a new set only when papers that add or remove
    categories are inserted or deleted. A few recent compositions are kept per
    user, so going back to an earlier library brings back its earlier set.
    """

    __tablename__ = "recommendation_snapshots"
    __table_args__ = (UniqueConstraint("user_id", "library_signature", name="uq_recommendation_snapshots_user_signature"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    library_signature: Mapped[str] = mapped_column(String(64), nullable=False)
    interest_profile: Mapped[dict] = mapped_column(JSONB, nullable=False)
    # Ranked ExternalPaperResult dicts (the whole scored pool, best first).
    items: Mapped[list] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    last_used_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
