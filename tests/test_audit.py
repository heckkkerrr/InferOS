import asyncio

import httpx
import pytest
from pydantic import ValidationError
from starlette.requests import ClientDisconnect

from app.config import Settings
from app.core.queue_manager import Manager
from app.core.scheduler import rank
from app.inference.base import Chunk
from app.inference.mock_backend import MockInferenceBackend
from app.main import ManagedStream
from app.schemas import Generate, Schedule
from benchmarks.runner import measured_request, summarize, trial
from benchmarks.workload import Experiment, make_trace
from scheduler_sim.engine import Arrival, simulate


@pytest.mark.parametrize("alpha", [0, -1, float("nan"), float("inf")])
def test_invalid_alpha(alpha):
    with pytest.raises(ValidationError):
        Schedule(policy="adaptive", alpha=alpha)


@pytest.mark.parametrize("cost", [0, -1, float("nan"), float("inf")])
def test_invalid_cost(cost):
    with pytest.raises(ValueError):
        rank("adaptive", cost, 0, 0, 1, 16)


def test_adaptive_ranking():
    assert rank("adaptive", 8, 0, 0, 0, 16) < rank("adaptive", 128, 0, 1, 0, 16)
    assert rank("adaptive", 128, 0, 0, 20, 16) < rank("adaptive", 8, 20, 1, 20, 16)
    assert rank("adaptive", 8, 0, 0, 10, 16) < rank("adaptive", 8, 0, 1, 10, 16)
    assert rank("adaptive", 128, 0, 0, 20, 16)[0] < rank("adaptive", 128, 0, 0, 10, 16)[0]


def test_adaptive_long_job_eventually_runs():
    jobs = [Arrival(0, 1, 1), Arrival(.1, 10, 1)] + [Arrival(i, 1, 1) for i in range(1, 80)]
    result = simulate(jobs, Schedule(policy="adaptive"))
    assert next(r["wait"] for r in result["rows"] if r["index"] == 1) < 12


async def test_policy_switch_and_cancel():
    manager = Manager(MockInferenceBackend(delay=.01), Settings(capacity=3))
    blocker = manager.submit(Generate(prompt="x", max_tokens=50))
    long = manager.submit(Generate(prompt="x", max_tokens=8))
    short = manager.submit(Generate(prompt="x", max_tokens=1))
    manager.schedule = Schedule(policy="adaptive", alpha=2)
    manager.cancel(blocker.record.id)
    await asyncio.wait_for(long.done.wait(), 2)
    assert short.record.started < long.record.started
    assert long.record.policy == short.record.policy == "adaptive"
    await manager.shutdown()
    assert sum(manager.counts.values()) == manager.sequence


async def test_repeated_cancel_preserves_backend_cleanup():
    cleaning = asyncio.Event()
    cleaned = asyncio.Event()

    class SlowCleanup(MockInferenceBackend):
        async def stream(self, spec):
            try:
                yield Chunk("started")
                await asyncio.sleep(60)
            finally:
                cleaning.set()
                await asyncio.sleep(.02)
                cleaned.set()

    manager = Manager(SlowCleanup(), Settings())
    job = manager.submit(Generate(prompt="x"))
    await job.changed.wait()
    manager.cancel(job.record.id)
    await cleaning.wait()
    manager.cancel(job.record.id)
    await asyncio.wait_for(job.done.wait(), 1)
    assert cleaned.is_set()
    assert job.record.state == "CANCELLED"
    await manager.shutdown()


async def test_header_send_failure_releases_slot():
    manager = Manager(MockInferenceBackend(delay=1), Settings())
    job = manager.submit(Generate(prompt="x"))

    async def body():
        yield b"test"

    async def send(message):
        raise OSError("disconnected before headers")

    response = ManagedStream(body(), manager=manager, job=job)
    with pytest.raises(ClientDisconnect):
        await response({"type": "http", "asgi": {"spec_version": "2.4"}}, None, send)
    await asyncio.wait_for(job.done.wait(), 1)
    assert job.record.state == "CANCELLED" and not manager.active
    await manager.shutdown()


@pytest.mark.parametrize("fields", [{"output_tokens": -1}, {"prompt_tokens": "4"},
                                   {"decode_tps": float("nan")}, {"text": {}}])
def test_malformed_backend_metrics(fields):
    with pytest.raises(ValueError):
        Chunk(**fields)


async def test_rejection_is_recorded():
    transport = httpx.MockTransport(lambda req: httpx.Response(
        429, json={"detail": {"id": "rejected", "state": "REJECTED"}}))
    async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
        row = await measured_request(client, Generate(prompt="x"))
    assert row["record"]["id"] == "rejected"
    assert summarize([row], 1)["rejected"] == 1


async def test_trial_failure_cancels_other_workers(monkeypatch):
    closed = asyncio.Event()
    entered = asyncio.Event()

    async def request(client, spec):
        if spec.prompt == "fail":
            await entered.wait()
            raise RuntimeError("injected failure")
        try:
            entered.set()
            await asyncio.sleep(60)
        finally:
            closed.set()
    monkeypatch.setattr("benchmarks.runner.measured_request", request)
    with pytest.raises(ExceptionGroup):
        await trial(None, [(0, Generate(prompt="fail")), (0, Generate(prompt="slow"))], 2)
    assert closed.is_set()


async def test_arrival_deadline_survives_early_timer_wakeup(monkeypatch):
    clock = [0.]
    sleeps = []

    async def early_sleep(delay):
        sleeps.append(delay)
        clock[0] += delay / 2 if len(sleeps) == 1 else delay

    async def request(client, spec):
        return {}

    monkeypatch.setattr("benchmarks.runner.perf_counter", lambda: clock[0])
    monkeypatch.setattr("benchmarks.runner.asyncio.sleep", early_sleep)
    monkeypatch.setattr("benchmarks.runner.measured_request", request)
    rows, _ = await trial(None, [(.1, Generate(prompt="x"))], 1)
    assert rows[0]["sent_s"] >= .1
    assert len(sleeps) == 2


@pytest.mark.parametrize("workload", ["short-heavy", "long-heavy", "mixed", "bursty", "sustained-overload"])
def test_new_traces_replay(workload):
    config = Experiment(workload=workload)
    assert make_trace(config) == make_trace(config)
