import asyncio
import logging
from collections import Counter, OrderedDict, deque
from contextlib import aclosing
from dataclasses import dataclass, field
from time import perf_counter
from uuid import uuid4

from app.config import Settings
from app.core.lifecycle import ALLOWED, Record, State
from app.core.scheduler import estimate, rank
from app.inference.base import Backend, BackendError, BackendInputError
from app.metrics.statistics import quantile
from app.schemas import Generate, Schedule

log = logging.getLogger("inferos.admission")


@dataclass
class Job:
    record: Record
    spec: Generate
    sequence: int
    pieces: list[str] = field(default_factory=list)
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    done: asyncio.Event = field(default_factory=asyncio.Event)


class Manager:
    """One ASGI event loop owns all state. Dispatch and transitions never await."""

    def __init__(self, backend: Backend, settings: Settings):
        self.backend = backend
        self.settings = settings
        self.schedule = Schedule(policy="fifo")
        self.pending: dict[str, Job] = {}
        self.active: dict[str, tuple[Job, asyncio.Task]] = {}
        self.history: OrderedDict[str, Record] = OrderedDict()
        self.counts: Counter = Counter()
        self.decisions: deque = deque(maxlen=64)
        self.sequence = 0
        self.closed = False
        self.began = perf_counter()

    def submit(self, spec: Generate) -> Job:
        self.sequence += 1
        rec = Record(uuid4().hex, perf_counter(), len(spec.prompt),
                     estimate(len(spec.prompt), spec.max_tokens), self.schedule.policy)
        job = Job(rec, spec, self.sequence)
        if self.closed or len(self.pending) >= self.settings.capacity:
            rec.error = "Shutting down" if self.closed else "Pending queue full"
            self._finish(job, State.REJECTED)
        else:
            rec.transition(State.QUEUED)
            self.pending[rec.id] = job
            self._dispatch()
        return job

    def _dispatch(self) -> None:
        while not self.closed and self.pending and len(self.active) < self.settings.slots:
            now = perf_counter()
            job = min(self.pending.values(), key=lambda j: rank(
                self.schedule.policy, j.record.estimated_work, j.record.arrived,
                j.sequence, now, self.schedule.aging_rate, self.schedule.alpha))
            rec = job.record
            del self.pending[rec.id]
            rec.policy = self.schedule.policy
            rec.transition(State.RUNNING)
            self.decisions.append({"id": rec.id, "policy": rec.policy,
                                   "estimated_work": rec.estimated_work, "started": rec.started})
            task = asyncio.create_task(self._run(job))
            self.active[rec.id] = job, task
            task.add_done_callback(lambda t, job=job: self._release(job, t))

    async def _run(self, job: Job) -> None:
        rec = job.record
        size = 0
        async with asyncio.timeout(self.settings.timeout):
            async with aclosing(self.backend.stream(job.spec)) as stream:
                async for chunk in stream:
                    if chunk.text:
                        size += len(chunk.text)
                        if size > 262144 or len(job.pieces) >= 16384:
                            raise BackendError("Backend exceeded output buffer limit")
                        if rec.first is None:
                            rec.first = perf_counter()
                        job.pieces.append(chunk.text)
                        job.changed.set()
                    if chunk.output_tokens is not None:
                        rec.output_tokens = chunk.output_tokens
                    if chunk.prompt_tokens is not None:
                        rec.prompt_tokens = chunk.prompt_tokens
                    if chunk.decode_tps is not None:
                        rec.backend_decode_tps = chunk.decode_tps

    def _release(self, job: Job, task: asyncio.Task) -> None:
        del self.active[job.record.id]
        state = State.COMPLETED
        if task.cancelled():
            state = State.CANCELLED
        elif (error := task.exception()) is not None:
            state = State.FAILED
            if isinstance(error, TimeoutError):
                job.record.error = "Execution timeout"
            elif isinstance(error, BackendInputError):
                job.record.error = "Backend rejected generation input"
            else:
                job.record.error = "Backend failure"
        self._finish(job, state)
        self._dispatch()

    def _finish(self, job: Job, state: State) -> None:
        rec = job.record
        rec.transition(state)
        self.counts[state.value] += 1
        self.history[rec.id] = rec
        if len(self.history) > 2048:
            self.history.popitem(last=False)
        job.done.set()
        job.changed.set()
        log.info('{"event":"terminal","id":"%s","state":"%s"}', rec.id, state)

    def lookup(self, key: str) -> Record | None:
        if key in self.active:
            return self.active[key][0].record
        if key in self.pending:
            return self.pending[key].record
        return self.history.get(key)

    def cancel(self, key: str) -> bool:
        if key in self.pending:
            self._finish(self.pending.pop(key), State.CANCELLED)
            return True
        if key in self.active:
            task = self.active[key][1]
            if task.done():
                return False
            if not task.cancelling():
                task.cancel()
            return True
        return False

    async def shutdown(self) -> None:
        self.closed = True
        tasks = [entry[1] for entry in self.active.values()]
        for key in [*self.pending, *self.active]:
            self.cancel(key)
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.backend.close()

    def status(self) -> dict:
        return {**self.schedule.model_dump(), "slots": self.settings.slots,
                "capacity": self.settings.capacity, "active": len(self.active),
                "pending": len(self.pending), "decisions": list(self.decisions)}

    def metrics(self) -> dict:
        completed = [r for r in self.history.values() if r.state == State.COMPLETED]
        latencies = [r.ended - r.arrived for r in completed]
        return {"total": self.sequence, "counts": {s.value: self.counts[s.value] for s in State if s not in ALLOWED},
                "active": len(self.active), "pending": len(self.pending),
                "completed_rps": self.counts["COMPLETED"] / max(1e-9, perf_counter() - self.began),
                "known_output_tokens": sum(r.output_tokens for r in completed if r.output_tokens is not None),
                "requests_with_token_counts": sum(r.output_tokens is not None for r in completed),
                "backend_decode_tps_p50": quantile([r.backend_decode_tps for r in completed if r.backend_decode_tps is not None], .5),
                "latency_s": {f"p{p}": quantile(latencies, p / 100) for p in (50, 95, 99)},
                "queue_p95_s": quantile([r.started - r.queued for r in completed], .95),
                "ttft_p95_s": quantile([r.first - r.arrived for r in completed if r.first is not None], .95),
                "sample_completed": len(completed),
                "measurement_windows": {"counts": "process lifetime",
                                        "latency_and_tokens": "last 2048 terminal records, successful subset"}}
