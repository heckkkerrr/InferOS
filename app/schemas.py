from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from app.core.lifecycle import Record

Policy = Literal["fifo", "sejf", "aging", "adaptive"]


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
    alpha: float = Field(1, gt=0, le=10000)


@dataclass
class RequestSnapshot(Record):
    queue_s: float | None = None
    ttft_s: float | None = None
    latency_s: float | None = None


class GenerationResult(BaseModel):
    text: str
    request: RequestSnapshot


class ModelList(BaseModel):
    backend: str
    models: list[str]


class AdmissionDecision(BaseModel):
    id: str
    policy: Policy
    estimated_work: float
    started: float


class SchedulerStatus(Schedule):
    slots: int
    capacity: int
    active: int
    pending: int
    decisions: list[AdmissionDecision]
