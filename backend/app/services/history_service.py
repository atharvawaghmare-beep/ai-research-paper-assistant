"""Saved history for "Explain a concept" and the Compare page.

Both used to live only in the page's memory and were lost on leaving the page.
Every query here is scoped to the current user (papers via get_user_paper_by_id).
"""
from __future__ import annotations

from fastapi import HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.chat_message import ChatMessage
from app.models.chat_session import ChatSession
from app.models.concept_explanation import ConceptExplanation
from app.models.paper_comparison import PaperComparison, PaperComparisonPaper
from app.models.uploaded_paper import UploadedPaper
from app.models.user import User
from app.schemas.history import ComparisonPaper, ComparisonRead
from app.services.paper_service import get_user_paper_by_id
from app.utils.time import utc_now

EXPLANATION_HISTORY_LIMIT = 100
COMPARISON_HISTORY_LIMIT = 50


# --- Concept explanations -------------------------------------------------

def save_explanation(
    db: Session,
    current_user: User,
    paper: UploadedPaper,
    *,
    term: str,
    difficulty: str,
    language: str,
    explanation: str,
    citations: list[dict],
) -> ConceptExplanation:
    row = ConceptExplanation(
        user_id=current_user.id,
        paper_id=paper.id,
        term=term,
        difficulty=difficulty,
        language=language,
        explanation=explanation,
        citations=citations,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def list_explanations(db: Session, current_user: User, paper_id: int) -> list[ConceptExplanation]:
    paper = get_user_paper_by_id(db, current_user, paper_id)
    statement = (
        select(ConceptExplanation)
        .where(ConceptExplanation.user_id == current_user.id, ConceptExplanation.paper_id == paper.id)
        .order_by(ConceptExplanation.created_at.desc(), ConceptExplanation.id.desc())
        .limit(EXPLANATION_HISTORY_LIMIT)
    )
    return list(db.scalars(statement))


# --- Comparisons ----------------------------------------------------------

def _get_user_comparison(db: Session, current_user: User, comparison_id: int) -> PaperComparison:
    comparison = db.scalar(
        select(PaperComparison).where(
            PaperComparison.id == comparison_id, PaperComparison.user_id == current_user.id
        )
    )
    if comparison is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Comparison not found")
    return comparison


def _to_read(db: Session, comparison: PaperComparison) -> ComparisonRead:
    paper_ids = [item.paper_id for item in comparison.items]
    papers_by_id = {
        paper.id: paper
        for paper in db.scalars(select(UploadedPaper).where(UploadedPaper.id.in_(paper_ids)))
    } if paper_ids else {}
    question_count = 0
    if comparison.chat_session_id is not None:
        question_count = db.scalar(
            select(func.count(ChatMessage.id)).where(
                ChatMessage.session_id == comparison.chat_session_id, ChatMessage.role == "user"
            )
        ) or 0
    return ComparisonRead(
        id=comparison.id,
        papers=[
            ComparisonPaper(id=pid, title=papers_by_id[pid].title, processing_status=papers_by_id[pid].processing_status)
            for pid in paper_ids
            if pid in papers_by_id
        ],
        chat_session_id=comparison.chat_session_id,
        question_count=question_count,
        created_at=comparison.created_at,
        updated_at=comparison.updated_at,
    )


def list_comparisons(db: Session, current_user: User) -> list[ComparisonRead]:
    statement = (
        select(PaperComparison)
        .where(PaperComparison.user_id == current_user.id)
        .order_by(PaperComparison.updated_at.desc(), PaperComparison.id.desc())
        .limit(COMPARISON_HISTORY_LIMIT)
    )
    return [_to_read(db, comparison) for comparison in db.scalars(statement)]


def create_or_reuse_comparison(db: Session, current_user: User, paper_ids: list[int]) -> ComparisonRead:
    """Record a comparison. Comparing the same set of papers again reopens the
    existing entry (and its chat) instead of adding a duplicate."""
    ordered: list[int] = []
    for paper_id in paper_ids:
        if paper_id not in ordered:
            ordered.append(paper_id)
    if len(ordered) < 2:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Select at least 2 different papers")
    for paper_id in ordered:
        get_user_paper_by_id(db, current_user, paper_id)  # 404 for a paper that isn't the user's

    wanted = set(ordered)
    existing = db.scalars(select(PaperComparison).where(PaperComparison.user_id == current_user.id))
    for comparison in existing:
        if {item.paper_id for item in comparison.items} == wanted:
            comparison.updated_at = utc_now()
            db.commit()
            db.refresh(comparison)
            return _to_read(db, comparison)

    comparison = PaperComparison(
        user_id=current_user.id,
        items=[PaperComparisonPaper(paper_id=paper_id, position=index) for index, paper_id in enumerate(ordered)],
    )
    db.add(comparison)
    db.commit()
    db.refresh(comparison)
    return _to_read(db, comparison)


def set_comparison_session(db: Session, current_user: User, comparison_id: int, session_id: int) -> ComparisonRead:
    comparison = _get_user_comparison(db, current_user, comparison_id)
    session = db.scalar(
        select(ChatSession).where(ChatSession.id == session_id, ChatSession.user_id == current_user.id)
    )
    if session is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found")
    comparison.chat_session_id = session.id
    comparison.updated_at = utc_now()
    db.commit()
    db.refresh(comparison)
    return _to_read(db, comparison)


def delete_comparison(db: Session, current_user: User, comparison_id: int) -> None:
    """Remove a comparison and the questions asked in it (its chat session is
    used only by this comparison)."""
    comparison = _get_user_comparison(db, current_user, comparison_id)
    session_id = comparison.chat_session_id
    db.delete(comparison)
    db.flush()
    if session_id is not None:
        still_used = db.scalar(
            select(func.count(PaperComparison.id)).where(PaperComparison.chat_session_id == session_id)
        )
        session = db.scalar(
            select(ChatSession).where(ChatSession.id == session_id, ChatSession.user_id == current_user.id)
        )
        if session is not None and not still_used:
            db.delete(session)
    db.commit()
