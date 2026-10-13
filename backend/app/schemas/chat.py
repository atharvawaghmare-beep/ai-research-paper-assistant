from datetime import datetime

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.paper import UploadedPaperRead


class ChatMessageCreate(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: int | None = None
    # Only used when creating a new session (session_id omitted) — extends the
    # session's retrieval pool beyond the URL's anchor paper (Phase 4 multi-paper
    # Q&A). Ignored when continuing an existing session; its paper set is fixed
    # at creation.
    additional_paper_ids: list[int] = Field(default_factory=list)
    # Phase 18: retrieval and the stored message content always stay English —
    # only the answer actually displayed for this turn is translated, and only
    # on demand (not persisted; the same question asked again without `lang`
    # shows the original English answer untouched).
    lang: str | None = None
    # Per-user answer memory: True skips the user's remembered answer to the
    # same question and always generates a new one.
    fresh: bool = False


class ChatMessageRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_id: int
    message_index: int
    role: str
    content: str
    citations: list[dict] | None
    created_at: datetime
    # Set only on the assistant message of a turn where `lang` was requested
    # and translation succeeded — citations are extracted from (and still
    # refer to) the English `content` either way.
    translated_content: str | None = None
    # Phase 23 (assistant answers only; None on user messages and on answers
    # written before Phase 23): what kind of question it was, whether general
    # background outside the paper was added (labelled in the text), and 2-3
    # follow-up questions to offer. Read from ChatMessage.message_metadata.
    intent: str | None = None
    used_general_knowledge: bool | None = None
    suggested_questions: list[str] | None = None
    # True when this answer is the user's own earlier answer to the same
    # question (same papers, unchanged since), returned without a model run.
    from_memory: bool | None = None

    @model_validator(mode="before")
    @classmethod
    def _assistant_metadata(cls, data: Any) -> Any:
        metadata = getattr(data, "message_metadata", None)
        if isinstance(metadata, dict) and isinstance(metadata.get("assistant"), dict):
            fields = {name: getattr(data, name) for name in ("id", "session_id", "message_index", "role", "content", "citations", "created_at")}
            return {**fields, **{k: v for k, v in metadata["assistant"].items() if k in cls.model_fields}}
        return data


class ChatSessionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    paper_id: int | None
    title: str
    status: str
    created_at: datetime
    updated_at: datetime
    last_message_at: datetime | None
    papers: list[UploadedPaperRead]


class ChatSessionWithMessages(ChatSessionRead):
    messages: list[ChatMessageRead]


class ChatTurnResponse(BaseModel):
    session_id: int
    user_message: ChatMessageRead
    assistant_message: ChatMessageRead
