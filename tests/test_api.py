import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
from fastapi.testclient import TestClient
import api
import generate as g
from retrieval import Retriever


class FakeRetriever:
    """Returns one fixed chunk, so generate.answer() runs without BGE-M3."""
    def __init__(self, top=0.9):
        self.top = top
    def search(self, q, k=5):
        chunk = {"section": 69, "header": "Section 69 Limitation period",
                 "text": "The Commission shall not admit a complaint unless it is filed within two years."}
        return [(chunk, self.top)], self.top


def fake_llm(cites, refused=False):
    def _call(contents, system, json_mode=False):
        if system == g.REWRITE_SYSTEM:
            return "limitation period for complaint"
        return json.dumps({"answer": "Two years [Section 69].", "citations": cites,
                           "refused": refused, "missing": ""})
    return _call


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as c:
        yield c


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["chunks"] > 100


def test_validation(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 501}).status_code == 422


def test_ask_shape(client, monkeypatch):
    monkeypatch.setattr(api, "answer", lambda q, r: {
        "answer": "Two years [Section 69].", "citations": [69], "refused": False,
        "missing": "", "retrieved": [69], "context": "secret excerpts"})
    out = client.post("/ask", json={"question": "time limit for complaint?"}).json()
    assert out["citations"] == [69]
    assert "context" not in out
    assert out["sources"][0]["section"] == 69


def test_ask_upstream_error(client, monkeypatch):
    def boom(q, r):
        raise RuntimeError("llm down")
    monkeypatch.setattr(api, "answer", boom)
    assert client.post("/ask", json={"question": "anything here"}).status_code == 502


def test_retrieval_time_limit():
    ret = Retriever("A3")
    results, _ = ret.search("What is the time limit for filing a consumer complaint?", k=5)
    assert 69 in {c["section"] for c, _ in results}


def test_citation_filter(monkeypatch):
    # model cites Section 999, which was never retrieved -> must become a refusal
    monkeypatch.setattr(g, "_call", fake_llm([999]))
    out = g.answer("time limit?", FakeRetriever())
    assert out["refused"] is True and out["citations"] == []
    # a valid citation is kept
    monkeypatch.setattr(g, "_call", fake_llm([69]))
    out = g.answer("time limit?", FakeRetriever())
    assert out["refused"] is False and out["citations"] == [69]


def test_low_similarity_skips_llm(monkeypatch):
    def must_not_run(*a, **k):
        raise AssertionError("LLM was called for a low-similarity question")
    monkeypatch.setattr(g, "_call", must_not_run)
    out = g.answer("bake a cake", FakeRetriever(top=0.1))
    assert out["refused"] is True
