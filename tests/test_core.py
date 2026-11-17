from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from core import Research, scope
from api import app, service


class Embeddings:
    def embed_documents(self, texts):
        return [[1.0, 0.5, 0.1] for text in texts]

    def embed_query(self, text):
        return [1.0, 0.5, 0.1]


class Model:
    def invoke(self, messages):
        return SimpleNamespace(content="Finding [S1]")


@pytest.fixture
def research(tmp_path):
    return Research(str(tmp_path), Embeddings(), Model())


def test_isolation_dedup_and_citations(research):
    document = research.ingest("alice", "a.txt", b"The trial enrolled 40 participants.")
    research.ingest("alice", "a.txt", b"The trial enrolled 40 participants.")
    assert research.collection("alice").count() == 1
    assert research.documents("bob") == {}
    assert research.search("bob", "trial") == []
    assert research.answer("alice", "trial")["sources"][0]["page"] == 1
    assert research.answer("bob", "trial")["sources"] == []
    with pytest.raises(ValueError):
        research.summarize("bob", document)
    assert research.summarize("alice", document)[0]["text"] == "Finding [S1]"


def test_cache_invalidation(research):
    assert research.answer("alice", "trial")["sources"] == []
    research.ingest("alice", "a.txt", b"Trial evidence")
    assert research.answer("alice", "trial")["sources"]


def test_validation(research):
    with pytest.raises(ValueError):
        scope("../bad")
    with pytest.raises(ValueError):
        research.ingest("alice", "a.txt", b"")
    with pytest.raises(ValueError):
        research.ingest("alice", "a.exe", b"abc")


def test_http_graphql(research):
    service.cache_clear()
    import api
    original = api.service
    api.service = lambda: research
    try:
        client = TestClient(app)
        assert client.post("/graphql", json={"query": "{documents}"}).status_code == 422
        headers = {"X-Tenant-ID": "alice"}
        result = client.post("/upload", headers=headers, files=[("files", ("a.txt", b"Evidence")), ("files", ("b.txt", b"More evidence"))])
        assert len(result.json()) == 2
        result = client.post("/graphql", headers=headers, json={"query": "{documents answer(question: \"evidence\")}"})
        assert "errors" not in result.json()
        assert len(result.json()["data"]["documents"]) == 2
    finally:
        api.service = original
