import os

import httpx
import pytest

from app.inference.base import BackendError, BackendInputError
from app.inference.llama_cpp_backend import LlamaCppBackend
from app.schemas import Generate


@pytest.mark.parametrize("stream,expected", [
    ('data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n', None),
    ('data: {"choices":[], "usage":{"completion_tokens":9}}\n\ndata: [DONE]\n\n', 9),
])
async def test_optional_usage(stream, expected):
    backend = LlamaCppBackend("http://localhost", "fixture", 2)
    await backend.close()
    backend.client = httpx.AsyncClient(base_url="http://localhost", transport=httpx.MockTransport(
        lambda req: httpx.Response(200, text=stream)))
    try:
        chunks = [c async for c in backend.stream(Generate(prompt="x"))]
        assert chunks[-1].output_tokens == expected
    finally:
        await backend.close()


@pytest.mark.parametrize("stream", ["data: {bad}\n\n", 'data: {"choices":[]}\n\n'])
async def test_malformed_or_truncated_stream(stream):
    backend = LlamaCppBackend("http://localhost", "fixture", 2)
    await backend.close()
    backend.client = httpx.AsyncClient(base_url="http://localhost", transport=httpx.MockTransport(
        lambda req: httpx.Response(200, text=stream)))
    try:
        with pytest.raises(BackendError):
            await backend.generate(Generate(prompt="x"))
    finally:
        await backend.close()


@pytest.mark.skipif(not os.getenv("INFEROS_TEST_REAL"), reason="Set INFEROS_TEST_REAL=1 with llama-server loaded")
async def test_real_llama():
    backend = LlamaCppBackend(os.getenv("INFEROS_LLAMA_URL", "http://127.0.0.1:8081"),
                              os.getenv("INFEROS_MODEL", "Qwen3-4B-Instruct-2507"), 60)
    try:
        assert (await backend.health())["available"]
        chunks = [c async for c in backend.stream(Generate(prompt="Count to three.", max_tokens=12))]
        assert any(c.text for c in chunks)
        assert any(c.output_tokens is not None and c.output_tokens > 0 for c in chunks)
    finally:
        await backend.close()


async def test_upstream_context_error_is_sanitized():
    backend = LlamaCppBackend("http://localhost", "fixture", 2)
    await backend.close()
    backend.client = httpx.AsyncClient(base_url="http://localhost", transport=httpx.MockTransport(
        lambda req: httpx.Response(400, json={"error": "body containing private user input"})))
    try:
        with pytest.raises(BackendInputError, match="^Backend rejected generation input$"):
            await backend.generate(Generate(prompt="private"))
    finally:
        await backend.close()
