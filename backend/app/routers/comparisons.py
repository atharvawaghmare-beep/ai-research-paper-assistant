from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.auth.dependencies import get_current_user
from app.config.database import get_db
from app.models.user import User
from app.schemas.history import ComparisonCreate, ComparisonRead, ComparisonUpdate, DeletedResponse
from app.services import history_service

router = APIRouter(prefix="/comparisons")


@router.get("", response_model=list[ComparisonRead])
def list_comparisons(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[ComparisonRead]:
    return history_service.list_comparisons(db, current_user)


@router.post("", response_model=ComparisonRead)
def create_comparison(
    payload: ComparisonCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ComparisonRead:
    return history_service.create_or_reuse_comparison(db, current_user, payload.paper_ids)


@router.patch("/{comparison_id}", response_model=ComparisonRead)
def update_comparison(
    comparison_id: int,
    payload: ComparisonUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ComparisonRead:
    return history_service.set_comparison_session(db, current_user, comparison_id, payload.chat_session_id)


@router.delete("/{comparison_id}", response_model=DeletedResponse)
def delete_comparison(
    comparison_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DeletedResponse:
    history_service.delete_comparison(db, current_user, comparison_id)
    return DeletedResponse()
