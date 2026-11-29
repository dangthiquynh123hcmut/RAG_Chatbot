from __future__ import annotations

import json
import queue
import threading
from collections.abc import Callable, Iterator
from typing import Any

_DONE = object()


class _Failure:
    def __init__(self, exc: BaseException) -> None:
        self.exc = exc


def iterate_in_thread(make: Callable[[], Iterator[Any]]) -> Iterator[Any]:
    items: queue.Queue = queue.Queue()

    def run() -> None:
        try:
            for item in make():
                items.put(item)
        except BaseException as exc:
            items.put(_Failure(exc))
        finally:
            items.put(_DONE)

    threading.Thread(target=run, name="rag-stream", daemon=True).start()
    while True:
        item = items.get()
        if item is _DONE:
            return
        if isinstance(item, _Failure):
            raise item.exc
        yield item


def sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"
