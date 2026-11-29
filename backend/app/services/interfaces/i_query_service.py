from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from collections.abc import Iterator


class IQueryService(ABC):
    @abstractmethod
    def answer(
        self,
        query: str,
        document_ids: list[uuid.UUID] | None = None,
        top_k: int | None = None,
        history: list[dict] | None = None,
    ) -> dict:
        """Retrieve the sections answering `query` and generate the answer (rag.answer_query result)."""

    @abstractmethod
    def stream(
        self,
        query: str,
        document_ids: list[uuid.UUID] | None = None,
        top_k: int | None = None,
        history: list[dict] | None = None,
    ) -> Iterator[tuple[str, dict]]:
        """Same as answer(), as (event, payload) pairs ending with ("result", <answer>)."""
