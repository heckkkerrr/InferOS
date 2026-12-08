"""Real TCP disconnect/overload regressions using one ephemeral mock server."""
import asyncio
import socket

import httpx
import pytest
import uvicorn

from app.config import Settings
from app.inference.mock_backend import MockInferenceBackend
from app.main import create_app


@pytest.fixture
async def server():
    api = create_app(Settings(backend="mock", model="mock-fixture", capacity=1),
                     MockInferenceBackend(delay=.02))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        instance = uvicorn.Server(uvicorn.Config(api, log_level="error", access_log=False))
        task = asyncio.create_task(instance.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(5):
                while not instance.started:
                    await asyncio.sleep(.01)
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{sock.getsockname()[1]}", trust_env=False) as client:
                yield client
        finally:
            instance.should_exit = True
            await asyncio.wait_for(task, 5)


async def test_disconnect_and_overload(server):
    body = {"prompt": "fixture", "max_tokens": 100}
    async with server.stream("POST", "/generate/stream", json=body) as first:
        key = first.headers["x-request-id"]
        async with server.stream("POST", "/generate/stream", json=body) as queued:
            second = queued.headers["x-request-id"]
            rejected = await server.post("/generate", json=body)
            assert rejected.status_code == 429
            assert rejected.json()["detail"]["state"] == "REJECTED"
            assert (await server.post(f"/requests/{second}/cancel")).status_code == 202
    async with asyncio.timeout(3):
        while (await server.get(f"/requests/{key}")).json()["state"] != "CANCELLED":
            await asyncio.sleep(.02)
    status = (await server.get("/scheduler/status")).json()
    assert status["active"] == status["pending"] == 0


async def test_cross_origin(server):
    response = await server.post("/scheduler/config", json={"policy": "aging"}, headers={"Origin": "https://outside.example"})
    assert response.status_code == 403
