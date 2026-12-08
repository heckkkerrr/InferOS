from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Policy = Literal["fifo", "sejf", "aging"]


class Generate(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    prompt: str = Field(min_length=1, max_length=16384)
    model: str | None = None
    max_tokens: int = Field(64, ge=1, le=1024)
    temperature: float = Field(0.0, ge=0, le=2)
    top_p: float = Field(1.0, gt=0, le=1)
    seed: int = Field(42, ge=0, le=2147483647)

    @field_validator("prompt")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("A prompt must contain text")
        return value


class Schedule(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    policy: Policy
    aging_rate: float = Field(16, gt=0, le=10000)
