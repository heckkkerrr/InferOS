import json

import pytest
import httpx

from app.config import Settings
from app.main import create_app


@pytest.fixture
async def client():
    app = create_app(Settings(backend='mock', model='mock-fixture'))
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://localhost'
    ) as client:
        yield client


async def test_api_roundtrip(client):
    assert (await client.get("/health")).json()["available"]
    assert (await client.get("/models")).json()["models"] == ["mock-fixture"]
    result = (await client.post("/generate", json={"prompt": "test", "max_tokens": 2})).json()
    record = result["request"]
    assert result["text"] == " local inference"
    assert record["state"] == "COMPLETED"
    assert record["output_tokens"] == 2
    key = record["id"]
    assert (await client.get(f"/requests/{key}")).json() == record
    assert (await client.post(f"/requests/{key}/cancel")).status_code == 409
    assert (await client.get("/metrics")).json()["counts"]["COMPLETED"] == 1
    assert "experiments" in (await client.get("/benchmarks/results")).json()


async def test_sse(client):
    response = await client.post("/generate/stream", json={"prompt": "hello", "max_tokens": 2})
    blocks = response.text.strip().split("\n\n")
    assert [b.splitlines()[0] for b in blocks] == ["event: accepted", "event: delta", "event: delta", "event: terminal"]
    assert json.loads(blocks[-1].split("data: ")[1])["id"] == response.headers["x-request-id"]


@pytest.mark.parametrize("body", [{"prompt": ""}, {"prompt": "x"*16385}, {"prompt": "x", "model": "wrong"},
                                  {"prompt": "a", "temperature": -1}, {"prompt": "x", "unknown": 1}])
async def test_bad_input(client, body):
    assert (await client.post("/generate", json=body)).status_code == 422


async def test_scheduler_api(client):
    assert (await client.post("/scheduler/config", json={"policy": "aging"})).json()["policy"] == "aging"
    assert (await client.post("/scheduler/config", json={"policy": "random"})).status_code == 422
    assert (await client.get("/requests/missing")).status_code == 404
    response = await client.post("/scheduler/config", json={"policy": "adaptive", "alpha": 2})
    assert response.json()["alpha"] == 2
    assert (await client.get("/scheduler/status")).json()["policy"] == "adaptive"
    assert (await client.post("/scheduler/config", json={"policy": "adaptive", "alpha": 0})).status_code == 422
