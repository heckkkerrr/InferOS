import pytest

from benchmarks.runner import exclusive_run, summarize
from benchmarks.workload import Experiment, fingerprint, make_trace


def test_equivalent_trace():
    config = Experiment(arrival="poisson", count=12)
    first = make_trace(config)
    assert fingerprint(first) == fingerprint(make_trace(config))
    assert first[-1][0] > 0
    assert len({s.max_tokens for _, s in first}) > 1


def test_missing_counts_and_failed_requests():
    rows = [{"error": None, "client_latency_s": 2, "record": {"queue_s": 1, "latency_s": 2,
             "started": 1, "ended": 2, "output_tokens": None}}, {"error": "HTTP 429"}]
    result = summarize(rows, 2)
    assert result["output_tps_wall"] is None
    assert result["rps"] == .5 and result["error_rate"] == .5
    assert result["client_p95_s"] == 2


def test_exclusive_experiment_releases_lock(tmp_path):
    with exclusive_run(tmp_path, 8000):
        with pytest.raises(RuntimeError):
            with exclusive_run(tmp_path, 8000):
                pytest.fail("Concurrent benchmark admitted")
    with exclusive_run(tmp_path, 8000):
        pass


def test_unmeasurable_service_fraction():
    row = {"error": None, "client_latency_s": .01, "record": {"queue_s": 0, "latency_s": 0,
           "started": 1, "ended": 1, "output_tokens": 0}}
    result = summarize([row], .01)
    assert result["fairness_samples"] == 0 and result["jain_service_fraction"] is None
