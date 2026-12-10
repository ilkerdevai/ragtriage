import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from ragtriage.server import create_app


@pytest.fixture
def client():
    return TestClient(create_app(max_cases=50))


@pytest.fixture
def payload(demo_traces, demo_corpus):
    cases = [json.loads(line) for line in demo_traces.read_text(encoding="utf-8").splitlines()]
    corpus = [json.loads(line) for line in demo_corpus.read_text(encoding="utf-8").splitlines()]
    return {"cases": cases, "corpus": corpus}


def test_health_and_causes(client):
    assert client.get("/health").json()["status"] == "ok"
    codes = [c["code"] for c in client.get("/v1/causes").json()]
    assert "chunk_boundary" in codes


def test_triage_json(client, payload):
    r = client.post("/v1/triage", json=payload)
    assert r.status_code == 200
    assert r.json()["summary"]["by_stage"]["Generation"] == 3


def test_triage_markdown_and_html(client, payload):
    md = client.post("/v1/triage/markdown?show=none", json=payload)
    assert md.status_code == 200 and md.text.startswith("# RAG triage report")
    html = client.post("/v1/triage/html", json=payload)
    assert html.status_code == 200 and "text/html" in html.headers["content-type"]


def test_validation_and_limits(client, payload):
    assert client.post("/v1/triage", json={"cases": []}).status_code == 422
    assert client.post("/v1/triage", json={"cases": [{"question": "Q"}]}).status_code == 422
    assert client.post("/v1/triage", json={**payload, "config": {"evidence_threshold": 2}}).status_code == 422
    assert client.post("/v1/triage", json={"cases": payload["cases"] * 5}).status_code == 413
