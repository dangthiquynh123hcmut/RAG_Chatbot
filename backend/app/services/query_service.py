from __future__ import annotations

import uuid
from collections.abc import Iterator

from app.candidates import SearchBackend
from app.rag import answer_query, answer_query_stream
from app.services.interfaces.i_query_service import IQueryService


class QueryService(IQueryService):
    def __init__(self, backend: SearchBackend) -> None:
        self.backend = backend

    def answer(
        self,
        query: str,
        document_ids: list[uuid.UUID] | None = None,
        top_k: int | None = None,
        history: list[dict] | None = None,
    ) -> dict:
        return answer_query(query, document_ids, top_k, self.backend, history)

    def stream(
        self,
        query: str,
        document_ids: list[uuid.UUID] | None = None,
        top_k: int | None = None,
        history: list[dict] | None = None,
    ) -> Iterator[tuple[str, dict]]:
        return answer_query_stream(query, document_ids, top_k, self.backend, history)
