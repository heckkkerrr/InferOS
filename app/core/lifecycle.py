from dataclasses import asdict, dataclass
from enum import StrEnum
from time import perf_counter


class State(StrEnum):
    CREATED = "CREATED"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


ALLOWED = {
    State.CREATED: {State.QUEUED, State.REJECTED},
    State.QUEUED: {State.RUNNING, State.CANCELLED},
    State.RUNNING: {State.COMPLETED, State.FAILED, State.CANCELLED},
}


@dataclass
class Record:
    id: str
    arrived: float
    prompt_chars: int
    estimated_work: float
    policy: str
    state: State = State.CREATED
    queued: float | None = None
    started: float | None = None
    first: float | None = None
    ended: float | None = None
    output_tokens: int | None = None
    prompt_tokens: int | None = None
    backend_decode_tps: float | None = None
    error: str | None = None

    def transition(self, state: State, now: float | None = None) -> None:
        if state not in ALLOWED.get(self.state, set()):
            raise ValueError(f"Invalid transition {self.state} to {state}")
        stamp = perf_counter() if now is None else now
        self.state = state
        if state == State.QUEUED:
            self.queued = stamp
        elif state == State.RUNNING:
            self.started = stamp
        else:
            self.ended = stamp

    def public(self) -> dict:
        row = asdict(self)
        row.update(queue_s=self.started - self.queued if self.started is not None else None,
                   ttft_s=self.first - self.arrived if self.first is not None else None,
                   latency_s=self.ended - self.arrived if self.ended is not None else None)
        return row
