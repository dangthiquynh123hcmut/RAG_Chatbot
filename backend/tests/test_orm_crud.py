import json
import os
import uuid

import pytest
from sqlalchemy import text

TEST_DB = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not TEST_DB, reason="TEST_DATABASE_URL not set")


@pytest.fixture
def client(monkeypatch):
    from fastapi.testclient import TestClient

    from app import config, main
    from app.services.query_service import QueryService

    monkeypatch.setenv("DATABASE_URL", TEST_DB)
    config.get_settings.cache_clear()
    calls = []

    def fake_answer(self, q, d, k, history=None):
        calls.append({"query": q, "history": history})
        return {"answer": f"echo: {q}", "found": True, "sources": []}

    def fake_stream(self, q, d, k, history=None):
        calls.append({"query": q, "history": history})
        yield "status", {"stage": "retrieving"}
        yield "delta", {"text": "echo: "}
        yield "delta", {"text": q}
        yield "result", {"answer": f"echo: {q}", "found": True, "sources": []}

    monkeypatch.setattr(QueryService, "answer", fake_answer)
    monkeypatch.setattr(QueryService, "stream", fake_stream)
    main.app.state.rag_calls = calls
    with TestClient(main.app) as c:
        yield c
    config.get_settings.cache_clear()


def _session_factory():
    from app import main

    return main.app.state.container.session_factory_provider()


def _login(client, role="user"):
    from app import main
    from app.core.context import session_context

    name = f"o{uuid.uuid4().hex[:10]}"
    with session_context(_session_factory()):
        main.app.state.container.auth_service_provider().create_user(name, "correct-horse-1", role=role)
    r = client.post("/api/auth/login", json={"username": name, "password": "correct-horse-1"})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def test_conversation_lifecycle(client):
    alice, bob = _login(client), _login(client)
    conv = client.post("/api/conversations", json={}, headers=alice).json()
    assert conv["title"] == "Cuộc hội thoại mới" and conv["created_at"] and conv["updated_at"]

    r = client.post(f"/api/conversations/{conv['id']}/messages", json={"query": "  What is RAG?  "}, headers=alice)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["user_message"]["content"] == "What is RAG?" and body["user_message"]["created_at"]
    assert body["assistant_message"]["result"]["answer"].strip() == "echo:   What is RAG?".strip()
    assert body["assistant_message"]["content"] == body["assistant_message"]["result"]["answer"]
    assert body["conversation"]["title"] == "What is RAG?"
    assert body["conversation"]["updated_at"] > conv["updated_at"]

    client.post(f"/api/conversations/{conv['id']}/messages", json={"query": "Second?"}, headers=alice)
    detail = client.get(f"/api/conversations/{conv['id']}", headers=alice).json()
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant", "user", "assistant"]
    assert detail["title"] == "What is RAG?"

    listed = client.get("/api/conversations", headers=alice).json()["conversations"]
    assert listed[0]["id"] == conv["id"] and listed[0]["message_count"] == 4

    from app import main

    calls = main.app.state.rag_calls
    assert calls[0]["history"] == []
    assert calls[1]["history"] == [{"role": "user", "content": "What is RAG?"},
                                   {"role": "assistant", "content": "echo:   What is RAG?  "}]

    assert client.get(f"/api/conversations/{conv['id']}", headers=bob).status_code == 404
    assert client.post(f"/api/conversations/{conv['id']}/messages", json={"query": "hi there"}, headers=bob).status_code == 404
    assert client.get("/api/conversations", headers=bob).json()["conversations"] == []

    renamed = client.patch(f"/api/conversations/{conv['id']}", json={"title": "Renamed"}, headers=alice).json()
    assert renamed["title"] == "Renamed"
    assert client.delete(f"/api/conversations/{conv['id']}", headers=alice).json() == {"deleted": conv["id"]}
    assert client.get(f"/api/conversations/{conv['id']}", headers=alice).status_code == 404


def _sse(text):
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_stream_message(client):
    from app import main

    alice, bob = _login(client), _login(client)
    conv = client.post("/api/conversations", json={}, headers=alice).json()
    r = client.post(f"/api/conversations/{conv['id']}/messages/stream", json={"query": "What is RAG?"}, headers=alice)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = _sse(r.text)
    assert [e for e, _ in events] == ["start", "status", "delta", "delta", "done"]
    assert events[0][1]["user_message"]["content"] == "What is RAG?"
    assert "".join(d["text"] for e, d in events if e == "delta") == "echo: What is RAG?"
    done = events[-1][1]
    assert done["assistant_message"]["content"] == "echo: What is RAG?"
    assert done["conversation"]["title"] == "What is RAG?"

    client.post(f"/api/conversations/{conv['id']}/messages/stream", json={"query": "And clause 3?"}, headers=alice)
    assert main.app.state.rag_calls[-1]["history"][-1] == {"role": "assistant", "content": "echo: What is RAG?"}
    detail = client.get(f"/api/conversations/{conv['id']}", headers=alice).json()
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant", "user", "assistant"]

    r = client.post(f"/api/conversations/{conv['id']}/messages/stream", json={"query": "hi there"}, headers=bob)
    assert r.status_code == 404


def test_vector_search_skips_other_embedding_models(client):
    from app.config import get_settings
    from app.core.context import session_context
    from app.models import Chunk, Document, Section
    from app.repositories.chunk_repository import ChunkRepository

    dim = get_settings().embedding_dim
    with session_context(_session_factory()) as session:
        docs = []
        for model in (get_settings().active_embedding_model, "some-other-model"):
            d = Document(filename=f"{uuid.uuid4().hex}.pdf", title="t", status="ready", embedding_model=model)
            session.add(d)
            session.flush()
            s = Section(document_id=d.id, ord=0, depth=1, kind="section", path=["A"], refs={}, full_md="x")
            session.add(s)
            session.flush()
            session.add(Chunk(document_id=d.id, section_id=s.id, part=0, content="x", embedding=[1.0] + [0.0] * (dim - 1)))
            docs.append(d.id)
        session.flush()
        rows = ChunkRepository(session).vector_search([1.0] + [0.0] * (dim - 1), docs, 10)
        assert [r["document_id"] for r in rows] == [docs[0]]
        assert session.execute(text("SHOW hnsw.ef_search")).scalar() == str(get_settings().hnsw_ef_search)


def test_document_crud(client):
    from app.models import Document

    user, admin = _login(client), _login(client, role="admin")
    doc_id = uuid.uuid4()
    with _session_factory()() as s:
        s.add(Document(id=doc_id, filename="paper.pdf", title="paper", status="ready",
                       markdown="# Paper", meta={"title": "paper"}))

    docs = client.get("/api/documents", headers=user).json()["documents"]
    mine = next(d for d in docs if d["id"] == str(doc_id))
    assert mine["status"] == "ready" and mine["num_chunks"] == 0 and "markdown" not in mine
    assert client.get(f"/api/documents/{doc_id}/markdown", headers=user).text == "# Paper"
    assert client.get(f"/api/documents/{uuid.uuid4()}", headers=user).status_code == 404

    assert client.patch(f"/api/documents/{doc_id}/metadata", json={"year": 2020}, headers=user).status_code == 403
    r = client.patch(f"/api/documents/{doc_id}/metadata",
                     json={"title": "A Better Title", "authors": ["Ada Lovelace"], "year": 2020}, headers=admin)
    assert r.status_code == 200, r.text
    updated = r.json()["document"]
    assert updated["title"] == "A Better Title" and updated["meta"]["source"] == "manual"
    assert client.get(f"/api/documents/{doc_id}", headers=user).json()["meta"]["authors"] == ["Ada Lovelace"]

    assert client.delete(f"/api/documents/{doc_id}", headers=user).status_code == 403
    assert client.delete(f"/api/documents/{doc_id}", headers=admin).json() == {"deleted": str(doc_id)}
    assert client.get(f"/api/documents/{doc_id}", headers=user).status_code == 404
