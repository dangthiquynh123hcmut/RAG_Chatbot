from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from .config import get_settings

log = logging.getLogger("app.telemetry")


class BudgetExceeded(TimeoutError):
    pass


@dataclass
class Span:
    name: str
    started: float
    duration_ms: float = 0.0
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None

    def to_dict(self) -> dict:
        out: dict = {"name": self.name, "duration_ms": round(self.duration_ms, 1)}
        if self.model:
            out.update(model=self.model, input_tokens=self.input_tokens, output_tokens=self.output_tokens)
        if self.error:
            out["error"] = self.error
        return out


@dataclass
class Trace:
    name: str
    started: float
    deadline: float | None
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    spans: list[Span] = field(default_factory=list)
    attrs: dict = field(default_factory=dict)

    def summary(self) -> dict:
        s = get_settings()
        tokens_in = sum(x.input_tokens for x in self.spans)
        tokens_out = sum(x.output_tokens for x in self.spans)
        out = {
            "trace_id": self.id,
            "name": self.name,
            "total_ms": round((time.perf_counter() - self.started) * 1000, 1),
            "input_tokens": tokens_in,
            "output_tokens": tokens_out,
            "spans": [x.to_dict() for x in self.spans],
            **self.attrs,
        }
        if s.llm_price_input_per_mtok or s.llm_price_output_per_mtok:
            cost = tokens_in * s.llm_price_input_per_mtok + tokens_out * s.llm_price_output_per_mtok
            out["cost_usd"] = round(cost / 1_000_000, 6)
        return out


_trace: ContextVar[Trace | None] = ContextVar("rag_trace", default=None)
_span: ContextVar[Span | None] = ContextVar("rag_span", default=None)


@contextmanager
def trace(name: str, budget_s: float | None = None, **attrs) -> Iterator[Trace]:
    now = time.perf_counter()
    t = Trace(name=name, started=now, deadline=(time.monotonic() + budget_s) if budget_s else None, attrs=dict(attrs))
    token = _trace.set(t)
    try:
        yield t
    except Exception as exc:
        t.attrs["error"] = type(exc).__name__
        raise
    finally:
        _trace.reset(token)
        log.info(json.dumps({"event": "rag_trace", **t.summary()}, ensure_ascii=False, default=str))


@contextmanager
def span(name: str) -> Iterator[Span]:
    s = Span(name=name, started=time.perf_counter())
    token = _span.set(s)
    try:
        yield s
    except Exception as exc:
        s.error = type(exc).__name__
        raise
    finally:
        s.duration_ms = (time.perf_counter() - s.started) * 1000
        _span.reset(token)
        t = _trace.get()
        if t is not None:
            t.spans.append(s)


def record_usage(model: str, input_tokens: int | None, output_tokens: int | None) -> None:
    s = _span.get()
    if s is None:
        return
    s.model = model
    s.input_tokens += int(input_tokens or 0)
    s.output_tokens += int(output_tokens or 0)


def current_trace() -> Trace | None:
    return _trace.get()


def remaining_s() -> float | None:
    t = _trace.get()
    if t is None or t.deadline is None:
        return None
    return t.deadline - time.monotonic()


def check_budget() -> None:
    left = remaining_s()
    if left is not None and left <= 0:
        raise BudgetExceeded("The time budget for this question was exceeded")


def call_timeout(default: float) -> float:
    left = remaining_s()
    if left is None:
        return default
    check_budget()
    return max(1.0, min(default, left))
