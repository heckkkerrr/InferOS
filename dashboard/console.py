"""Streamlit entry point for the local InferOS service."""
import asyncio
import io
import json
import os
from pathlib import Path
import zipfile

import httpx
import pandas as pd
import streamlit as st

from app.config import Settings
from benchmarks.runner import run
from benchmarks.workload import Experiment

API = Settings(llama_url=os.getenv("INFEROS_API", "http://127.0.0.1:8000")).llama_url
st.set_page_config(page_title="InferOS", layout="wide")
st.sidebar.title("InferOS")
page = st.sidebar.radio("Workspace", ["Overview", "Inference Playground", "Scheduler", "Benchmarks", "GPU Monitor"])
st.sidebar.caption(API)
st.title(page)


def get(path):
    return httpx.get(API + path, timeout=5, trust_env=False).raise_for_status().json()


def metric(column, label, value, unit=""):
    column.metric(label, "Unavailable" if value is None else f"{value:,.2f}{unit}")


@st.fragment(run_every="3s")
def overview():
    health = httpx.get(API + "/health", timeout=5, trust_env=False).json()
    m = get("/metrics")
    st.subheader(health["model"])
    st.caption(f"{health['backend']} backend · " + ("Available" if health["available"] else "Unavailable"))
    active, pending, rate, gpu = st.columns(4)
    active.metric("Running", m["active"])
    pending.metric("Queued", m["pending"])
    metric(rate, "Completed requests / s", m["completed_rps"])
    metric(gpu, "GPU utilization", m["gpu"].get("util_pct"), "%")
    st.subheader("Application latency")
    for col, (label, seconds) in zip(st.columns(3), m["latency_s"].items()):
        metric(col, label.upper(), seconds, " s")
    st.caption(f"{m['sample_completed']} completed requests in the retained window")
    st.table(pd.DataFrame([m["counts"]]))


def playground():
    models = get("/models")["models"]
    if not models:
        st.warning("The configured model is unavailable.")
        return
    with st.form("generation"):
        prompt = st.text_area("Prompt", max_chars=16384)
        model, tokens, temperature, nucleus = st.columns(4)
        selected = model.selectbox("Model", models)
        cap = tokens.number_input("Maximum output tokens", 1, 1024, 64)
        temp = temperature.slider("Temperature", 0., 2., 0.)
        top_p = nucleus.slider("Top-p", .01, 1., 1.)
        submit = st.form_submit_button("Generate", type="primary")
    if submit:
        payload = dict(prompt=prompt, model=selected, max_tokens=cap, temperature=temp, top_p=top_p)
        meta = {}

        def pieces():
            with httpx.stream("POST", API + "/generate/stream", json=payload, timeout=960, trust_env=False) as response:
                response.raise_for_status()
                event = None
                for line in response.iter_lines():
                    if line.startswith("event: "):
                        event = line[7:]
                    elif line.startswith("data: "):
                        value = json.loads(line[6:])
                        if event == "delta":
                            yield value["text"]
                        elif event == "terminal":
                            meta.update(value)
        st.write_stream(pieces())
        if meta.get("state") == "COMPLETED":
            st.caption(f"First text {meta['ttft_s']:.3f} s · Total {meta['latency_s']:.3f} s"
                       if meta.get("ttft_s") is not None else "Completed without visible text")
        else:
            st.warning(meta.get("error") or "Stream ended without a completed request")
        with st.expander("Request metadata"):
            st.json(meta)


def scheduler():
    state = get("/scheduler/status")
    a, b = st.columns(2)
    a.metric("Occupied slots", f"{state['active']} / {state['slots']}")
    b.metric("Pending requests", f"{state['pending']} / {state['capacity']}")
    with st.form("policy"):
        choices = ["fifo", "sejf", "aging", "adaptive"]
        policy = st.selectbox("Admission policy", choices, index=choices.index(state["policy"]))
        rate = st.number_input("Aging rate (work units per second)", .01, 10000., float(state["aging_rate"]))
        alpha = st.number_input("Adaptive alpha (per second)", .01, 10000., float(state.get("alpha", 1)))
        if st.form_submit_button("Apply policy"):
            httpx.post(API + "/scheduler/config", json={"policy": policy, "aging_rate": rate, "alpha": alpha},
                       trust_env=False).raise_for_status()
            st.rerun()
    st.subheader("Recent admissions")
    if state["decisions"]:
        st.dataframe(pd.DataFrame(state["decisions"][::-1]), hide_index=True)
    else:
        st.caption("No requests have been admitted.")


def benchmarks():
    with st.form("experiment"):
        a, b, c = st.columns(3)
        count = a.number_input("Requests per trial", 1, 500, 12)
        concurrency = b.number_input("Client concurrency", 1, 64, 4)
        trials = c.number_input("Trials per policy", 1, 10, 2)
        workload = a.selectbox("Workload", ["mixed", "short-heavy", "long-heavy", "bursty", "sustained-overload",
                                           "short-prompts", "long-prompts", "short-generations", "long-generations"])
        arrival = b.selectbox("Arrivals", ["burst", "fixed", "poisson"])
        rate = c.number_input("Arrival rate (requests / s)", .1, 1000., 5.)
        cap = a.number_input("Maximum tokens", 1, 1024, 48)
        seed = b.number_input("Trace seed", 0, 2147483647, 42)
        warm = c.number_input("Warm-ups per trial", 0, 50, 1)
        if st.form_submit_button("Compare all four policies", type="primary"):
            with st.spinner("Running trials on the local API"):
                asyncio.run(run(Experiment(count=count, concurrency=concurrency, trials=trials,
                                      workload=workload, arrival=arrival, rate=rate, max_tokens=cap,
                                      seed=seed, warmup=warm), API))
    entries = get("/benchmarks/results")["experiments"]
    if not entries:
        st.info("Run an experiment to view its results.")
        return
    backend = get("/models")["backend"]
    preferred = next((i for i, experiment in enumerate(entries) if experiment["kind"] == backend), 0)
    entry = st.selectbox("Saved experiment", entries, index=preferred,
                         format_func=lambda e: f"{e['id']} · {e['kind']} · {e['model']}")
    st.dataframe(pd.DataFrame(entry["trials"]), hide_index=True)
    folder = Path("reports") / Path(entry["id"]).name
    if (folder / "comparison.png").is_file():
        st.image(str(folder / "comparison.png"))
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in [*folder.glob("*.json"), folder / "comparison.png"]:
                archive.write(path, path.name)
        st.download_button("Export experiment", buffer.getvalue(), file_name=folder.name + ".zip")


@st.fragment(run_every="3s")
def gpu_monitor():
    data = get("/metrics")
    gpu = data["gpu"]
    if not gpu.get("available"):
        st.info("No NVIDIA device sample is available.")
        return
    st.subheader(gpu["name"])
    for col, (label, key, unit) in zip(st.columns(4), [
        ("VRAM used", "used_mib", " MiB"), ("VRAM free", "free_mib", " MiB"),
        ("Temperature", "temperature_c", " °C"), ("Power", "power_w", " W")]):
        metric(col, label, gpu.get(key), unit)
    frame = pd.DataFrame(data["gpu_history"]).set_index("utc")
    st.line_chart(frame[["used_mib", "free_mib"]], y_label="MiB", x_label="UTC")
    if frame["util_pct"].notna().any():
        st.line_chart(frame[["util_pct"]], y_label="GPU utilization (%)", x_label="UTC")


try:
    {"Overview": overview, "Inference Playground": playground, "Scheduler": scheduler,
     "Benchmarks": benchmarks, "GPU Monitor": gpu_monitor}[page]()
except (httpx.HTTPError, RuntimeError, ValueError, OSError) as error:
    st.error(f"Operation failed: {error}")
