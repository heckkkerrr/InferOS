import pytest
from pydantic import ValidationError

from app.config import Settings
from app.inference.mock_backend import MockInferenceBackend
from app.schemas import Generate


async def test_mock_generation_and_usage():
    backend = MockInferenceBackend(delay=0)
    spec = Generate(prompt="Hello", max_tokens=2)
    assert await backend.generate(spec) == " local inference"
    chunks = [chunk async for chunk in backend.stream(spec)]
    assert chunks[-1].output_tokens == 2
    assert (await backend.health())["available"]


@pytest.mark.parametrize("values", [{"prompt": " "}, {"prompt": "x", "top_p": 0},
                                    {"prompt": "x", "max_tokens": 1025}])
def test_contract(values):
    with pytest.raises(ValidationError):
        Generate(**values)


def test_loopback_backend():
    with pytest.raises(ValidationError):
        Settings(llama_url="https://example.org")
