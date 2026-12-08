"""Opt-in live UI checks. Set INFEROS_API to a dedicated mock API before running."""
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(not os.getenv("INFEROS_TEST_DASHBOARD"),
                                reason="Requires a dedicated running mock API")


def test_live_pages_and_generation():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "dashboard/console.py", default_timeout=30).run()
    assert not app.exception and not app.error
    assert any(metric.label == "Running" for metric in app.metric)
    for page in ("Scheduler", "GPU Monitor", "Benchmarks", "Inference Playground"):
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception and not app.error, page
    app.text_area[0].set_value("Test the local stream")
    app.number_input[0].set_value(3)
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert "COMPLETED" in app.json[0].value


def test_dashboard_can_execute_and_export():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "dashboard/console.py", default_timeout=60).run()
    app.sidebar.radio[0].set_value("Benchmarks").run()
    for widget in app.number_input:
        if widget.label in {"Requests per trial", "Trials per policy", "Maximum tokens"}:
            widget.set_value(1)
        elif widget.label == "Warm-ups per trial":
            widget.set_value(0)
    app.button[0].click().run()
    assert not app.exception and not app.error
    saved = next(widget.value for widget in app.selectbox if widget.label == "Saved experiment")
    assert saved["config"]["count"] == 1
    assert {row["policy"] for row in saved["trials"]} == {"fifo", "sejf", "aging", "adaptive"}
    assert all(row["completed"] == 1 for row in saved["trials"])
    assert app.get("download_button")
