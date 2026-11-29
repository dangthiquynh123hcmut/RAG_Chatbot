from __future__ import annotations

import logging
import uuid
from collections.abc import Iterator

from sqlalchemy.orm import Session

from app.config import get_settings
from app.core.context import SessionFactory
from app.core.exceptions import NotFoundError
from app.models.conversation_model import Conversation, Message
from app.repositories.conversation_repository import ConversationRepository
from app.repositories.interfaces.i_conversation_repository import IConversationRepository
from app.schemas.conversation_schema import (
    TITLE_MAX,
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationResponse,
    ConversationSummary,
    MessageCreate,
    MessageResponse,
    SendMessageResponse,
)
from app.services.interfaces.i_conversation_service import IConversationService
from app.services.interfaces.i_query_service import IQueryService
from app.utils.streaming import iterate_in_thread, sse

log = logging.getLogger(__name__)

DEFAULT_TITLE = "Cuộc hội thoại mới"
ANSWER_ERROR = "Lỗi khi trả lời, vui lòng thử lại."


def make_title(query: str) -> str:
    text = " ".join(query.split())
    return text if len(text) <= TITLE_MAX else text[: TITLE_MAX - 1].rstrip() + "…"


def history_from(messages: list[Message]) -> list[dict]:
    out = []
    for m in messages:
        if m.role == "assistant" and isinstance(m.result, dict) and m.result.get("error"):
            continue
        out.append({"role": m.role, "content": m.content})
    return out


class ConversationService(IConversationService):
    def __init__(
        self,
        session: Session,
        repository: IConversationRepository,
        query_service: IQueryService,
        session_factory: SessionFactory | None = None,
    ) -> None:
        self.session = session
        self.repository = repository
        self.query_service = query_service
        self.session_factory = session_factory

    def list_conversations(self, user_id: uuid.UUID) -> ConversationListResponse:
        return ConversationListResponse(
            conversations=[
                ConversationSummary(
                    id=conversation.id,
                    title=conversation.title,
                    created_at=conversation.created_at,
                    updated_at=conversation.updated_at,
                    message_count=count,
                )
                for conversation, count in self.repository.list_with_message_counts(user_id)
            ]
        )

    def create_conversation(self, user_id: uuid.UUID, title: str | None) -> ConversationResponse:
        title = make_title(title) if title and title.strip() else DEFAULT_TITLE
        return ConversationResponse.model_validate(self.repository.create(user_id, title))

    def get_conversation(self, conversation_id: uuid.UUID, user_id: uuid.UUID) -> ConversationDetailResponse:
        return ConversationDetailResponse.model_validate(self._owned(conversation_id, user_id))

    def rename_conversation(self, conversation_id: uuid.UUID, user_id: uuid.UUID, title: str) -> ConversationResponse:
        conversation = self._owned(conversation_id, user_id, lock=True)
        conversation.title = make_title(title)
        self.session.flush()
        return ConversationResponse.model_validate(conversation)

    def delete_conversation(self, conversation_id: uuid.UUID, user_id: uuid.UUID) -> None:
        self.repository.delete(self._owned(conversation_id, user_id))

    def _save_question(
        self, conversation_id: uuid.UUID, user_id: uuid.UUID, request: MessageCreate
    ) -> tuple[MessageResponse, list[dict]]:
        conversation = self._owned(conversation_id, user_id, lock=True)
        history = history_from(
            self.repository.recent_messages(conversation_id, get_settings().condense_history_messages)
        )
        user_message = self.repository.add_message(
            conversation_id, "user", request.query.strip(), document_ids=request.document_ids
        )
        if conversation.title == DEFAULT_TITLE:
            conversation.title = make_title(request.query)
        self.session.flush()
        user_message_response = MessageResponse.model_validate(user_message)
        self.session.commit()
        return user_message_response, history

    def send_message(
        self, conversation_id: uuid.UUID, user_id: uuid.UUID, request: MessageCreate
    ) -> SendMessageResponse:
        user_message_response, history = self._save_question(conversation_id, user_id, request)
        try:
            result = self.query_service.answer(request.query, request.document_ids, request.top_k, history)
            content = result.get("answer") or ""
        except Exception:
            log.exception("Answer failed in conversation %s", conversation_id)
            result = {"error": ANSWER_ERROR}
            content = ANSWER_ERROR

        conversation = self._owned(conversation_id, user_id, lock=True)
        assistant_message = self.repository.add_message(conversation_id, "assistant", content, result=result)
        self.repository.touch(conversation)
        return SendMessageResponse(
            conversation=ConversationResponse.model_validate(conversation),
            user_message=user_message_response,
            assistant_message=MessageResponse.model_validate(assistant_message),
        )

    def stream_message(self, conversation_id: uuid.UUID, user_id: uuid.UUID, request: MessageCreate) -> Iterator[str]:
        if self.session_factory is None:
            raise RuntimeError("stream_message needs a session factory")
        user_message_response, history = self._save_question(conversation_id, user_id, request)
        conversation = ConversationResponse.model_validate(self._owned(conversation_id, user_id))
        self.session.commit()
        return self._stream_events(conversation_id, user_id, request, history, user_message_response, conversation)

    def _stream_events(
        self,
        conversation_id: uuid.UUID,
        user_id: uuid.UUID,
        request: MessageCreate,
        history: list[dict],
        user_message: MessageResponse,
        conversation: ConversationResponse,
    ) -> Iterator[str]:
        result: dict | None = None
        events = iterate_in_thread(
            lambda: self.query_service.stream(request.query, request.document_ids, request.top_k, history)
        )
        try:
            yield sse("start", {"conversation": conversation.model_dump(mode="json"),
                                "user_message": user_message.model_dump(mode="json")})
            for kind, payload in events:
                if kind == "result":
                    result = payload
                else:
                    yield sse(kind, payload)
        except GeneratorExit:
            result = result or self._drain(events)
            self._save_answer(conversation_id, user_id, result)
            raise
        except Exception:
            log.exception("Streaming answer failed in conversation %s", conversation_id)
            result = {"error": ANSWER_ERROR}
        saved = self._save_answer(conversation_id, user_id, result or {"error": ANSWER_ERROR})
        if saved is None:
            yield sse("error", {"detail": "Không tìm thấy cuộc hội thoại"})
            return
        yield sse("done", saved)

    @staticmethod
    def _drain(events: Iterator) -> dict:
        try:
            for kind, payload in events:
                if kind == "result":
                    return payload
        except Exception:
            log.exception("Streaming answer failed after the client disconnected")
        return {"error": ANSWER_ERROR}

    def _save_answer(self, conversation_id: uuid.UUID, user_id: uuid.UUID, result: dict) -> dict | None:
        content = result.get("answer") or result.get("error") or ""
        with self.session_factory() as session:
            repository = ConversationRepository(session)
            conversation = repository.get_owned(conversation_id, user_id, lock=True)
            if conversation is None:
                return None
            message = repository.add_message(conversation_id, "assistant", content, result=result)
            repository.touch(conversation)
            session.refresh(conversation)
            return {
                "conversation": ConversationResponse.model_validate(conversation).model_dump(mode="json"),
                "assistant_message": MessageResponse.model_validate(message).model_dump(mode="json"),
            }

    def _owned(self, conversation_id: uuid.UUID, user_id: uuid.UUID, lock: bool = False) -> Conversation:
        conversation = self.repository.get_owned(conversation_id, user_id, lock=lock)
        if conversation is None:
            raise NotFoundError("Không tìm thấy cuộc hội thoại")
        return conversation
