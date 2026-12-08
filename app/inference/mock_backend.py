import asyncio
from collections.abc import AsyncIterator

from app.inference.base import Backend, Chunk
from app.schemas import Generate


class MockInferenceBackend(Backend):
    """Deterministic synthetic tokens, with controllable service time."""

    def __init__(self, model: str = "mock-fixture", delay: float = 0.003):
        self.model = model
        self.delay = delay

    async def health(self) -> dict:
        return {"available": True, "model": self.model, "backend": "mock"}

    async def stream(self, spec: Generate) -> AsyncIterator[Chunk]:
        words = (" local", " inference", " test", ".")
        for index in range(spec.max_tokens):
            await asyncio.sleep(self.delay)
            yield Chunk(text=words[index % len(words)])
        yield Chunk(output_tokens=spec.max_tokens)
