import pytest

from app.schemas import Schedule
from scheduler_sim.engine import Arrival, simulate, trace


def test_replay_and_work_conservation():
    jobs = trace(100, 7)
    assert jobs == trace(100, 7)
    a = simulate(jobs, Schedule(policy="aging"), 2)
    assert a == simulate(jobs, Schedule(policy="aging"), 2)
    assert len(a["rows"]) == 100
    assert all(r["start"] >= r["at"] for r in a["rows"])
    assert 0 < a["jain_service_fraction"] <= 1


def test_aging_overtakes_fresh_short_jobs():
    jobs = [Arrival(0, 1, 1), Arrival(.1, 10, 1)] + [Arrival(i, 1, 1) for i in range(1, 16)]
    sjf = simulate(jobs, Schedule(policy="sejf"))
    aging = simulate(jobs, Schedule(policy="aging", aging_rate=5))
    long_wait = lambda result: next(r["wait"] for r in result["rows"] if r["index"] == 1)
    assert long_wait(aging) < 3 < long_wait(sjf)
    assert aging["rps"] == pytest.approx(sjf["rps"])
