import asyncio
from dataclasses import replace

import pytest

from app.config import Settings
from app.core.lifecycle import Record, State
from app.core.queue_manager import Manager
from app.core.scheduler import rank
from app.inference.base import BackendError
from app.inference.mock_backend import MockInferenceBackend
from app.metrics.statistics import quantile
from app.schemas import Generate


def test_lifecycle():
    rec = Record("id", 0, 3, 16, "fifo")
    with pytest.raises(ValueError):
        rec.transition(State.COMPLETED)
    for stamp, state in enumerate((State.QUEUED, State.RUNNING, State.COMPLETED), 1):
        rec.transition(state, stamp)
    assert rec.public()["queue_s"] == 1
    with pytest.raises(ValueError):
        replace(rec).transition(State.CANCELLED)


@pytest.mark.parametrize("policy,expected", [("fifo", 0), ("sejf", 1), ("aging", 0)])
def test_order(policy, expected):
    jobs = [(80, 0, 0), (4, 10, 1)]
    assert min(jobs, key=lambda row: rank(policy, *row, 10, 10))[2] == expected


async def test_bounded_dispatch_cancel_and_shutdown():
    manager = Manager(MockInferenceBackend(delay=.02), Settings(slots=2, capacity=1))
    spec = Generate(prompt="private", max_tokens=5)
    a, b, c, d = [manager.submit(spec) for _ in range(4)]
    assert (len(manager.active), len(manager.pending)) == (2, 1)
    assert d.record.state == State.REJECTED
    assert manager.cancel(c.record.id) and c.done.is_set()
    waiting = manager.submit(spec)
    assert manager.cancel(a.record.id)
    await waiting.done.wait()
    assert a.record.state == State.CANCELLED and waiting.record.state == State.COMPLETED
    active, queued, more = [manager.submit(spec) for _ in range(3)]
    await manager.shutdown()
    assert all(job.record.state == State.CANCELLED for job in (active, queued, more))
    assert not manager.active and not manager.pending
    assert "private" not in str(manager.history)


class Broken(MockInferenceBackend):
    async def stream(self, spec):
        raise BackendError("fixture failure")
        yield


@pytest.mark.parametrize("backend,timeout,reason", [(Broken(), 1, "Backend failure"),
                                                    (MockInferenceBackend(delay=.1), .01, "Execution timeout")])
async def test_failure_releases_slot(backend, timeout, reason):
    manager = Manager(backend, Settings(timeout=timeout))
    job = manager.submit(Generate(prompt="x"))
    await asyncio.wait_for(job.done.wait(), 1)
    assert job.record.error == reason and job.record.state == State.FAILED
    assert not manager.active


def test_linear_percentile():
    assert quantile([], .9) is None
    assert quantile([0, 1, 2], .95) == pytest.approx(1.9)
