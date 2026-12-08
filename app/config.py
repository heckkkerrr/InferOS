import os
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, allow_inf_nan=False)
    backend: Literal["llama", "mock"] = "llama"
    model: str = Field(default="Qwen3-4B-Instruct-2507", min_length=1)
    llama_url: str = "http://127.0.0.1:8081"
    slots: int = Field(1, ge=1, le=32)
    capacity: int = Field(32, ge=1, le=1024)
    gpu_interval: float = Field(2, ge=0.2, le=60)
    timeout: float = Field(90, gt=0, le=900)

    @field_validator("llama_url")
    @classmethod
    def local_backend(cls, value: str) -> str:
        url = urlsplit(value)
        if url.scheme != "http" or url.hostname not in {"127.0.0.1", "localhost", "::1"} or url.username or url.query or url.fragment or url.path.strip("/"):
            raise ValueError("Expected a loopback HTTP origin")
        return value.rstrip("/")

    @classmethod
    def environment(cls) -> "Settings":
        values = {k: os.environ["INFEROS_" + k.upper()] for k in cls.model_fields
                  if "INFEROS_" + k.upper() in os.environ}
        if values.get("backend") == "mock":
            values.setdefault("model", "mock-fixture")
        return cls(**values)
