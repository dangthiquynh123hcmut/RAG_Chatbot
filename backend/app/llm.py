from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from .config import get_settings
from .telemetry import call_timeout, check_budget, record_usage, remaining_s

log = logging.getLogger(__name__)

JSON_ONLY_SUFFIX = "\n\nReturn exactly one valid JSON object, with no explanation or markdown."
NETWORK_BACKOFF_S = (2, 4, 8, 16, 30)
TRANSIENT_ERRORS = {
    "EndpointConnectionError",
    "ConnectionClosedError",
    "ReadTimeoutError",
    "ConnectTimeoutError",
    "APIConnectionError",
    "APITimeoutError",
}


def is_transient_network_error(exc: Exception) -> bool:
    return any(cls.__name__ in TRANSIENT_ERRORS for cls in type(exc).__mro__)


def with_network_retry(fn, *args, **kwargs):
    attempts = len(NETWORK_BACKOFF_S) + 1
    for attempt in range(attempts):
        check_budget()
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            if attempt == attempts - 1 or not is_transient_network_error(exc):
                raise
            delay = NETWORK_BACKOFF_S[attempt]
            left = remaining_s()
            if left is not None and left <= delay + 1:
                raise
            log.warning("Network error (%s), retry %d/%d in %ss", type(exc).__name__, attempt + 1, attempts - 1, delay)
            time.sleep(delay)


@lru_cache
def openai_client():
    from openai import OpenAI

    settings = get_settings()
    if not settings.openai_api_key:
        raise RuntimeError("Thiếu OPENAI_API_KEY trong file .env (hoặc đặt LLM_PROVIDER=bedrock hoặc vllm)")
    return OpenAI(api_key=settings.openai_api_key, timeout=settings.llm_timeout_s, max_retries=1)


@lru_cache
def vllm_client():
    from openai import OpenAI

    settings = get_settings()
    return OpenAI(
        base_url=settings.vllm_base_url,
        api_key=settings.vllm_api_key or "EMPTY",
        timeout=settings.llm_timeout_s,
        max_retries=1,
    )


def chat_client():
    return vllm_client() if get_settings().llm_provider == "vllm" else openai_client()


def _openai_timeout() -> float:
    return call_timeout(get_settings().llm_timeout_s)


def _openai_embed(texts: list[str], batch_size: int = 64) -> list[np.ndarray]:
    settings = get_settings()
    out: list[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        batch = [t[:24000] for t in texts[i : i + batch_size]]
        resp = with_network_retry(
            openai_client().embeddings.create,
            model=settings.embedding_model,
            input=batch,
            dimensions=settings.embedding_dim,
            timeout=_openai_timeout(),
        )
        out.extend(np.array(d.embedding, dtype=np.float32) for d in resp.data)
    return out


def _titan_embed_one(text: str) -> np.ndarray:
    from .aws import bedrock_runtime

    settings = get_settings()
    body = {"inputText": text[:30000], "dimensions": settings.embedding_dim, "normalize": True}
    resp = with_network_retry(
        bedrock_runtime().invoke_model,
        modelId=settings.bedrock_embedding_model,
        body=json.dumps(body),
        contentType="application/json",
        accept="application/json",
    )
    data = json.loads(resp["body"].read())
    return np.array(data["embedding"], dtype=np.float32)


def _cohere_embed(texts: list[str], input_type: str) -> list[np.ndarray]:
    from .aws import bedrock_runtime

    settings = get_settings()
    model = settings.bedrock_embedding_model
    out: list[np.ndarray] = []
    for i in range(0, len(texts), 96):
        body: dict = {
            "texts": [t[:2048] for t in texts[i : i + 96]],
            "input_type": input_type,
            "truncate": "END",
        }
        if "embed-v4" in model:
            body["embedding_types"] = ["float"]
            body["output_dimension"] = settings.embedding_dim
        resp = with_network_retry(
            bedrock_runtime().invoke_model, modelId=model, body=json.dumps(body), contentType="application/json", accept="application/json"
        )
        data = json.loads(resp["body"].read())
        vectors = data["embeddings"]
        if isinstance(vectors, dict):
            vectors = vectors["float"]
        out.extend(np.array(v, dtype=np.float32) for v in vectors)
    return out


def _bedrock_embed(texts: list[str], input_type: str) -> list[np.ndarray]:
    settings = get_settings()
    if settings.bedrock_embedding_model.startswith("cohere.embed"):
        return _cohere_embed(texts, input_type)
    if len(texts) == 1:
        return [_titan_embed_one(texts[0])]
    with ThreadPoolExecutor(max_workers=settings.bedrock_max_workers) as pool:
        return list(pool.map(_titan_embed_one, texts))


_local_model_lock = threading.Lock()


@lru_cache
def _local_model():
    from sentence_transformers import SentenceTransformer

    settings = get_settings()
    name = settings.local_embedding_model
    if name.startswith(("/", "./")) and not Path(name).is_dir():
        raise RuntimeError(f"Không thấy model embedding tại {name}: tải bge-m3 vào thư mục models/ trước (xem readme)")
    with _local_model_lock:
        model = SentenceTransformer(settings.local_embedding_model, device="cpu")
    model.max_seq_length = settings.local_embedding_max_seq
    dim = model.get_embedding_dimension()
    if dim != settings.embedding_dim:
        raise RuntimeError(f"{settings.local_embedding_model} trả vector {dim} chiều nhưng EMBEDDING_DIM={settings.embedding_dim}")
    return model


def _local_embed(texts: list[str]) -> list[np.ndarray]:
    settings = get_settings()
    vectors = _local_model().encode(
        texts, batch_size=settings.local_embedding_batch, normalize_embeddings=True, convert_to_numpy=True
    )
    return [np.asarray(v, dtype=np.float32) for v in vectors]


def embed_texts(texts: list[str]) -> list[np.ndarray]:
    provider = get_settings().embedding_provider
    if provider == "local":
        return _local_embed(texts)
    if provider == "bedrock":
        return _bedrock_embed(texts, "search_document")
    return _openai_embed(texts)


def embed_query(text: str) -> np.ndarray:
    provider = get_settings().embedding_provider
    if provider == "local":
        return _local_embed([text])[0]
    if provider == "bedrock":
        return _bedrock_embed([text], "search_query")[0]
    return _openai_embed([text])[0]


def extract_json(text: str) -> str:
    """Return the first complete JSON object in a model reply.

    Models sometimes wrap the object in a code fence or add text (or a second object) after it, so slicing from the
    first "{" to the last "}" is not enough: decode exactly one object and ignore whatever follows.
    """
    text = text.strip()
    decoder = json.JSONDecoder()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    for candidate in ([fenced.group(1)] if fenced else []) + [text]:
        start = candidate.find("{")
        while start != -1:
            try:
                obj, _ = decoder.raw_decode(candidate, start)
            except ValueError:
                obj = None
            if isinstance(obj, dict):
                return json.dumps(obj, ensure_ascii=False)
            start = candidate.find("{", start + 1)
    return "{}"


# Newer Bedrock models (e.g. Claude Sonnet 5) reject `temperature` with a ValidationException. Models seen doing so
# are remembered and called without it from then on.
_NO_TEMPERATURE_MODELS: set[str] = set()


def _rejects_temperature(exc: Exception) -> bool:
    err = getattr(exc, "response", {}).get("Error", {}) if hasattr(exc, "response") else {}
    return err.get("Code") == "ValidationException" and "temperature" in str(err.get("Message", "")).lower()


def bedrock_converse(
    model: str, messages: list, max_tokens: int, temperature: float, system: list | None = None, stream: bool = False
):
    from .aws import bedrock_runtime

    def call(with_temperature: bool):
        config: dict = {"maxTokens": max_tokens}
        if with_temperature:
            config["temperature"] = temperature
        kwargs: dict = {"modelId": model, "messages": messages, "inferenceConfig": config}
        if system:
            kwargs["system"] = system
        client = bedrock_runtime()
        return with_network_retry(client.converse_stream if stream else client.converse, **kwargs)

    if model in _NO_TEMPERATURE_MODELS:
        return call(False)
    try:
        return call(True)
    except Exception as exc:
        if not _rejects_temperature(exc):
            raise
        _NO_TEMPERATURE_MODELS.add(model)
        log.info("Model %s does not accept temperature; retrying without it", model)
        return call(False)


def _bedrock_chat_json(system: str, user: str, temperature: float, model: str | None) -> str:
    settings = get_settings()
    model = model or settings.bedrock_llm_model
    resp = bedrock_converse(
        model,
        [{"role": "user", "content": [{"text": user}]}],
        settings.llm_max_tokens,
        temperature,
        system=[{"text": system + JSON_ONLY_SUFFIX}],
    )
    usage = resp.get("usage") or {}
    record_usage(model, usage.get("inputTokens"), usage.get("outputTokens"))
    parts = resp["output"]["message"]["content"]
    text = "".join(p.get("text", "") for p in parts)
    return extract_json(text)


def _openai_messages(system: str, user: str) -> list[dict]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _openai_chat_json(system: str, user: str, temperature: float, model: str | None) -> str:
    settings = get_settings()
    model = model or settings.active_llm_model
    resp = with_network_retry(
        chat_client().chat.completions.create,
        model=model,
        temperature=temperature,
        max_tokens=settings.llm_max_tokens,
        response_format={"type": "json_object"},
        messages=_openai_messages(system, user),
        timeout=_openai_timeout(),
    )
    if resp.usage:
        record_usage(model, resp.usage.prompt_tokens, resp.usage.completion_tokens)
    return resp.choices[0].message.content or "{}"


def _bedrock_chat_stream(system: str, user: str, temperature: float, model: str | None) -> Iterator[str]:
    settings = get_settings()
    model = model or settings.bedrock_llm_model
    resp = bedrock_converse(
        model,
        [{"role": "user", "content": [{"text": user}]}],
        settings.llm_max_tokens,
        temperature,
        system=[{"text": system + JSON_ONLY_SUFFIX}],
        stream=True,
    )
    for event in resp["stream"]:
        check_budget()
        delta = event.get("contentBlockDelta", {}).get("delta", {}).get("text")
        if delta:
            yield delta
        usage = event.get("metadata", {}).get("usage")
        if usage:
            record_usage(model, usage.get("inputTokens"), usage.get("outputTokens"))


def _openai_chat_stream(system: str, user: str, temperature: float, model: str | None) -> Iterator[str]:
    settings = get_settings()
    model = model or settings.active_llm_model
    stream = with_network_retry(
        chat_client().chat.completions.create,
        model=model,
        temperature=temperature,
        max_tokens=settings.llm_max_tokens,
        response_format={"type": "json_object"},
        messages=_openai_messages(system, user),
        stream=True,
        stream_options={"include_usage": True},
        timeout=_openai_timeout(),
    )
    for chunk in stream:
        check_budget()
        if chunk.usage:
            record_usage(model, chunk.usage.prompt_tokens, chunk.usage.completion_tokens)
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def chat_json_stream(system: str, user: str, temperature: float = 0.0, model: str | None = None) -> Iterator[str]:
    if get_settings().llm_provider == "bedrock":
        return _bedrock_chat_stream(system, user, temperature, model)
    return _openai_chat_stream(system, user, temperature, model)


def vision_text(prompt: str, png: bytes, max_tokens: int = 600) -> str:
    settings = get_settings()
    model = settings.vision_model or settings.active_llm_model
    if settings.llm_provider == "bedrock":
        resp = bedrock_converse(
            model,
            [{"role": "user", "content": [
                {"image": {"format": "png", "source": {"bytes": png}}},
                {"text": prompt},
            ]}],
            max_tokens,
            0.0,
        )
        return "".join(p.get("text", "") for p in resp["output"]["message"]["content"]).strip()
    import base64

    resp = with_network_retry(
        chat_client().chat.completions.create,
        model=model,
        temperature=0.0,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}},
            {"type": "text", "text": prompt},
        ]}],
    )
    return (resp.choices[0].message.content or "").strip()


def chat_json(system: str, user: str, temperature: float = 0.0, model: str | None = None) -> str:
    if get_settings().llm_provider == "bedrock":
        return _bedrock_chat_json(system, user, temperature, model)
    return _openai_chat_json(system, user, temperature, model)


_UNAVAILABLE_MODELS: set[str] = set()
_UNAVAILABLE_LOCK = threading.Lock()
UNAVAILABLE_ERROR_CODES = {"AccessDeniedException", "ResourceNotFoundException", "model_not_found", "NotFoundError"}


def _is_model_unavailable(exc: Exception) -> bool:
    code = getattr(exc, "response", {}).get("Error", {}).get("Code") if hasattr(exc, "response") else None
    if code in UNAVAILABLE_ERROR_CODES:
        return True
    return type(exc).__name__ in UNAVAILABLE_ERROR_CODES or getattr(exc, "code", None) in UNAVAILABLE_ERROR_CODES


def effective_judge_model() -> str:
    s = get_settings()
    return s.active_llm_model if s.judge_model in _UNAVAILABLE_MODELS else s.judge_model


def judge_chat_json(system: str, user: str, temperature: float = 0.0) -> str:
    model = effective_judge_model()
    try:
        return chat_json(system, user, temperature, model)
    except Exception as exc:
        fallback = get_settings().active_llm_model
        if model == fallback or not _is_model_unavailable(exc):
            raise
        with _UNAVAILABLE_LOCK:
            if model not in _UNAVAILABLE_MODELS:
                _UNAVAILABLE_MODELS.add(model)
                log.warning("Judge model %s unavailable (%s); falling back to %s", model, exc, fallback)
        return chat_json(system, user, temperature, fallback)
