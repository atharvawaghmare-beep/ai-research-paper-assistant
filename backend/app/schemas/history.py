from datetime import datetime

from pydantic import BaseModel, Field


class ComparisonPaper(BaseModel):
    id: int
    title: str
    processing_status: str


class ComparisonRead(BaseModel):
    id: int
    # Papers in the order they were picked; a deleted paper drops out.
    papers: list[ComparisonPaper]
    chat_session_id: int | None
    question_count: int
    created_at: datetime
    updated_at: datetime


class ComparisonCreate(BaseModel):
    paper_ids: list[int] = Field(min_length=2, max_length=5)


class ComparisonUpdate(BaseModel):
    chat_session_id: int


class DeletedResponse(BaseModel):
    deleted: bool = True
