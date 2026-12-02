import json
import logging
import queue
import threading

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.auth.dependencies import get_current_user
from app.config.database import SessionLocal, get_db
from app.config.settings import get_settings
from app.services.paper_service import get_user_paper_by_id
from app.models.user import User
from app.rate_limit import limiter
from app.schemas.chat import ChatMessageCreate, ChatMessageRead, ChatSessionRead, ChatSessionWithMessages, ChatTurnResponse
from app.services import chat_service, translation_service

logger = logging.getLogger("app.chat")
settings = get_settings()

router = APIRouter(prefix="/papers/{paper_id}/chat")


@router.post("", response_model=ChatTurnResponse, status_code=status.HTTP_201_CREATED)
@limiter.limit("10/minute")
def send_chat_message(
    request: Request,
    paper_id: int,
    payload: ChatMessageCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ChatTurnResponse:
    session, user_message, assistant_message = chat_service.send_message(
        db, current_user, paper_id, payload.message, payload.session_id, payload.additional_paper_ids, payload.fresh
    )

    assistant_read = ChatMessageRead.model_validate(assistant_message)
    if payload.lang:
        # Retrieval and the stored message both stay English (see
        # ChatMessageCreate.lang's docstring) — only this turn's displayed
        # answer is translated, synchronously, same as the explain endpoint.
        # Citations were already extracted from the English `content` above
        # and are untouched by this.
        if payload.lang not in translation_service.SUPPORTED_LANGUAGES:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Unsupported language: {payload.lang}")
        try:
            # translate_for_user = the fast path, or translate_text() when
            # FAST_SHORT_TRANSLATION=false.
            translated = translation_service.translate_for_user(assistant_message.content, payload.lang)
            assistant_read = assistant_read.model_copy(update={"translated_content": translated})
        except Exception:
            logger.exception("chat_answer_translation_failed paper_id=%s lang=%s", paper_id, payload.lang)
            # Fall back to showing the English answer rather than failing the
            # whole turn over a translation-only problem — the message was
            # already generated and persisted successfully above.

    return ChatTurnResponse(
        session_id=session.id,
        user_message=ChatMessageRead.model_validate(user_message),
        assistant_message=assistant_read,
    )


@router.post("/stream")
@limiter.limit("10/minute")
def stream_chat_message(
    request: Request,
    paper_id: int,
    payload: ChatMessageCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> StreamingResponse:
    """The same chat turn as POST /chat, sent as server-sent events so the page
    can show progress: `step` {label} while the assistant works, `token` {text}
    while the answer is written, `reset` {} if that draft is rewritten (the
    number check), then `done` with exactly the POST /chat response body — or
    `error` {detail, status}. The answer, its checks, what is stored and the
    per-user answer memory are identical to POST /chat (same send_message).
    CHAT_STREAMING=false turns this endpoint off (404) and the page uses POST /chat."""
    if not settings.chat_streaming:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat streaming is turned off")
    if payload.lang and payload.lang not in translation_service.SUPPORTED_LANGUAGES:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Unsupported language: {payload.lang}")
    get_user_paper_by_id(db, current_user, paper_id)  # owner check (404) before the stream starts
    user_id = current_user.id
    events: queue.Queue = queue.Queue()

    def put(kind: str, data: dict) -> None:
        events.put((kind, data))

    def work() -> None:
        # Its own DB session: the request's session isn't meant to outlive the
        # handler, and this runs while the response is being streamed.
        worker_db = SessionLocal()
        try:
            user = worker_db.get(User, user_id)
            session, user_message, assistant_message = chat_service.send_message(
                worker_db,
                user,
                paper_id,
                payload.message,
                payload.session_id,
                payload.additional_paper_ids,
                payload.fresh,
                on_event=put,
            )
            assistant_read = ChatMessageRead.model_validate(assistant_message)
            if payload.lang:
                put("step", {"label": f"Translating to {translation_service.SUPPORTED_LANGUAGES[payload.lang]}..."})
                try:
                    translated = translation_service.translate_for_user(assistant_message.content, payload.lang)
                    assistant_read = assistant_read.model_copy(update={"translated_content": translated})
                except Exception:
                    logger.exception("chat_answer_translation_failed paper_id=%s lang=%s", paper_id, payload.lang)
            turn = ChatTurnResponse(
                session_id=session.id,
                user_message=ChatMessageRead.model_validate(user_message),
                assistant_message=assistant_read,
            )
            put("done", turn.model_dump(mode="json"))
        except HTTPException as error:
            put("error", {"detail": error.detail, "status": error.status_code})
        except Exception:
            logger.exception("chat_stream_failed paper_id=%s", paper_id)
            put("error", {"detail": "Something went wrong while answering. Please try again.", "status": 500})
        finally:
            worker_db.close()
            events.put(None)

    threading.Thread(target=work, name="chat-stream", daemon=True).start()

    def stream():
        while True:
            item = events.get()
            if item is None:
                return
            kind, data = item
            yield f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )


@router.get("", response_model=list[ChatSessionRead])
def list_chat_sessions(
    paper_id: int,
    limit: int | None = Query(default=None, ge=1, le=200),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[ChatSessionRead]:
    # `?limit=N` (optional): only the N most recent sessions; without it, all (unchanged).
    return chat_service.list_user_sessions(db, current_user, paper_id, limit)


@router.get("/{session_id}", response_model=ChatSessionWithMessages)
def get_chat_session(
    paper_id: int,
    session_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ChatSessionWithMessages:
    return chat_service.get_user_session(db, current_user, paper_id, session_id)
