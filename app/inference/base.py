from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass

from app.schemas import Generate


@dataclass(frozen=True)
class Chunk:
    text: str = ""
    output_tokens: int | None = None
    prompt_tokens: int | None = None
    decode_tps: float | None = None


class BackendError(Exception):
    """Message is safe for public telemetry."""


class BackendInputError(BackendError):
    """The backend declined the generation parameters or tokenized input."""


class Backend(ABC):
    model: str

    @abstractmethod
    def stream(self, spec: Generate) -> AsyncIterator[Chunk]: ...

    async def generate(self, spec: Generate) -> str:
        return "".join([chunk.text async for chunk in self.stream(spec)])

    @abstractmethod
    async def health(self) -> dict: ...

    async def environment(self) -> dict:
        return {"backend": "mock", "model": self.model, "quantization": None, "context_size": None}

    async def close(self) -> None:
        pass
