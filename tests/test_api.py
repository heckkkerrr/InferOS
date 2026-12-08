import json

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture
def client():
    with TestClient(create_app(Settings(backend="mock", model="mock-fixture")), base_url="http://localhost") as client:
        yield client


def test_api_roundtrip(client):
    assert client.get("/health").json()["available"]
    assert client.get("/models").json()["models"] == ["mock-fixture"]
    result = client.post("/generate", json={"prompt": "test", "max_tokens": 2}).json()
    record = result["request"]
    assert result["text"] == " local inference"
    assert record["state"] == "COMPLETED"
    assert record["output_tokens"] == 2
    key = record["id"]
    assert client.get(f"/requests/{key}").json() == record
    assert client.post(f"/requests/{key}/cancel").status_code == 409
    assert client.get("/metrics").json()["counts"]["COMPLETED"] == 1
    assert "experiments" in client.get("/benchmarks/results").json()


def test_sse(client):
    response = client.post("/generate/stream", json={"prompt": "hello", "max_tokens": 2})
    blocks = response.text.strip().split("\n\n")
    assert [b.splitlines()[0] for b in blocks] == ["event: accepted", "event: delta", "event: delta", "event: terminal"]
    assert json.loads(blocks[-1].split("data: ")[1])["id"] == response.headers["x-request-id"]


@pytest.mark.parametrize("body", [{"prompt": ""}, {"prompt": "x"*16385}, {"prompt": "x", "model": "wrong"},
                                  {"prompt": "a", "temperature": -1}, {"prompt": "x", "unknown": 1}])
def test_bad_input(client, body):
    assert client.post("/generate", json=body).status_code == 422


def test_scheduler_api(client):
    assert client.post("/scheduler/config", json={"policy": "aging"}).json()["policy"] == "aging"
    assert client.post("/scheduler/config", json={"policy": "random"}).status_code == 422
    assert client.get("/requests/missing").status_code == 404
