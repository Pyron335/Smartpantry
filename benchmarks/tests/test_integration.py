"""Run actual worktree applications over HTTP with only provider calls mocked."""

import asyncio
from contextlib import ExitStack
from importlib import import_module
import json
from os import environ
from pathlib import Path
import socket
import subprocess
import sys
from time import perf_counter_ns, sleep

import httpx
from PIL import Image
from pydantic import HttpUrl
import pytest
from streamlit.testing.v1 import AppTest

from benchmarks.adapters import git_version
from benchmarks.analytics import reevaluate, summarize
from benchmarks.contracts import Config
from benchmarks.dataset import import_pairs
from benchmarks.runner import execute
from benchmarks.services import service_environment, stop
from benchmarks.store import Store

ROOT = Path(__file__).resolve().parents[2]


def free_port():
    """Allocate a loopback port for one short-lived test process."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(params=["google", "openai", "anthropic"])
def workspace(tmp_path, request):
    """Start each configured service with private databases and a mocked provider."""
    config_name = "config.yaml" if request.param == "google" else f"config.{request.param}.yaml"
    config = Config.load(ROOT / config_name)
    if not all(spec.worktree.is_dir() for spec in config.architectures.values()):
        pytest.skip("Integration requires the configured instrumented Git checkout.")
    config.database = tmp_path / "smoke.sqlite3"
    config.dataset = tmp_path / "dataset" / "manifest.json"
    samples = tmp_path / "input"
    samples.mkdir()
    Image.new("RGB", (40, 20), "white").save(samples / "test.png")
    (samples / "test.json").write_text(json.dumps({
        "purchase_date": "2026-12-01", "purchase_location": "Mercado de prueba",
        "items": [{"normalized_name": "Leche", "quantity": 1, "weight_kg": None, "line_total": 1.10, "subcategory_id": 72}],
    }), encoding="utf-8")
    import_pairs(samples, config.dataset, "test", True, "ES", "EUR", "mock-only fixture")
    with ExitStack() as stack:
        for name, spec in config.architectures.items():
            port = free_port()
            spec.base_url = HttpUrl(f"http://127.0.0.1:{port}")
            child_env = service_environment(spec, environ)
            child_env.update(GEMINI_API_KEY="mock-provider-only", OPENAI_API_KEY="mock-openai-only",
                             ANTHROPIC_API_KEY="mock-anthropic-only",
                             SMARTPRINT_DATABASE_PATH=str(tmp_path / f"{name}-drafts.sqlite3"),
                             SMARTPRINT_BENCHMARK_TRACE_DIR=str(tmp_path / name),
                             SMARTPRINT_BENCHMARK_COMMIT=git_version(spec.worktree, spec.branch),
                             SMARTPRINT_BENCHMARK_SPAWN_NS=str(perf_counter_ns()))
            logfile = tmp_path / f"{name}.log"
            log = stack.enter_context(logfile.open("w", encoding="utf-8"))
            child = subprocess.Popen([sys.executable, str(Path(__file__).with_name("mock_worker.py")), str(port)],
                                     cwd=spec.worktree, env=child_env, stdout=log, stderr=subprocess.STDOUT)
            stack.callback(stop, child)
            for _ in range(120):
                try:
                    result = httpx.get(f"http://127.0.0.1:{port}/api/benchmark/meta", timeout=.25, trust_env=False)
                    if result.status_code == 200:
                        break
                except httpx.RequestError:
                    pass
                if child.poll() is not None:
                    pytest.fail(logfile.read_text(encoding="utf-8"))
                sleep(.05)
            else:
                pytest.fail(f"Service {name} did not start: {logfile.read_text(encoding='utf-8')}")
        yield config, request.param


def settings(config, mode="latency", concurrency=1):
    return {"architectures": list(config.architectures), "manifest": str(config.dataset), "split": "test", "tickets": [],
            "limit": None, "repetitions": 2, "seed": 11, "concurrency": concurrency, "mode": mode, "source": "mock",
            "timeout_seconds": 4, "trace_timeout_seconds": 2, "retries": 1, "retry_statuses": [503],
            "retry_backoff_seconds": .01, "name_similarity": 88}


def test_http_pipeline_traces_resume_load_and_dashboard(workspace, monkeypatch):
    config, provider = workspace
    trial_count = 2 * len(config.architectures)
    import benchmarks.runner as runner
    original = runner.perform_trial

    async def interrupt(*args, **kwargs):
        await original(*args, **kwargs)
        raise RuntimeError("integration interruption")

    with Store(config.database) as store:
        monkeypatch.setattr(runner, "perform_trial", interrupt)
        with pytest.raises(ExceptionGroup, match="TaskGroup"):
            asyncio.run(execute("mock-latency", settings(config), config, store))
        assert store.progress("mock-latency")["complete"] == 1
        monkeypatch.setattr(runner, "perform_trial", original)
        result = asyncio.run(execute("mock-latency", settings(config), config, store))
        assert result["complete"] == trial_count
        assert len(store.all_attempts("mock-latency")) == trial_count
        calls = store.provider_calls("mock-latency")
        assert len(calls) == 2 * sum(sum(spec.call_budget().values()) for spec in config.architectures.values())
        assert {row["provider"] for row in calls} == {provider}
        recorded = {row["architecture"]: json.loads(row["version_json"])["profile"]
                    for row in store.result_rows("mock-latency")}
        assert recorded == {name: spec.profile.model_dump(mode="json") for name, spec in config.architectures.items()}
        decision_profiles = {f"Llm-Decision-Call-{provider}"} if provider != "anthropic" else set()
        assert {row["architecture"] for row in calls if row["endpoint"] == "decisions"} == decision_profiles
        assert sum(row["input_kind"] == "image" for row in calls) == trial_count
        assert all((row["usd"] is not None) == (provider == "google") for row in calls)
        if provider == "openai":
            assert {row["endpoint"] for row in calls} == {"responses", "decisions"}
            assert all(row["input_tokens"] == 640 and row["cached_tokens"] == 0 for row in calls)
        if provider == "anthropic":
            assert {row["endpoint"] for row in calls} == {"messages"}
            assert all(row["input_tokens"] == 600 and row["cached_tokens"] == 80 for row in calls)
            assert all(row["output_tokens"] == 40 and row["reasoning_tokens"] == 5 for row in calls)
        assert all(row["http_status"] == 200 for row in calls)
        assert reevaluate(store, "mock-latency") == trial_count
        summary = summarize(store, "mock-latency")
        assert all(row["accuracy"]["perfect_receipt_rate"] == 1 for row in summary.values())
        assert all(row["performance"]["startup_ms"]["samples"] == 1 for row in summary.values())
        assert all(row["reliability"]["consistency"]["rate"] == 1 for row in summary.values())
        assert all(row["reliability"]["provider_schema_compliance"]["rate"] == 1 for row in summary.values())
        assert asyncio.run(execute("mock-load", settings(config, "load", 5), config, store))["complete"] == trial_count
        assert len(store.rows("SELECT * FROM resources WHERE experiment='mock-load'")) == len(config.architectures)

    # Initialize the plotting stack before the first Streamlit script thread on Windows.
    import_module("plotly.express")
    app = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=30).run()
    app.sidebar.text_input[0].set_value(str(config.database)).run()
    app.sidebar.radio[0].set_value("mock")
    app.run()
    assert not app.exception
    navigation = app.radio(key="benchmark-page")
    assert len(navigation.options) == 8
    for page in navigation.options:
        app.radio(key="benchmark-page").set_value(page).run()
        assert not app.exception, page
    app.radio(key="benchmark-page").set_value("Reliability").run()
    app.sidebar.multiselect(key="benchmark-modes").set_value(["load"]).run()
    assert not app.exception
    app.radio(key="reliability-view").set_value("Carga y concurrencia").run()
    assert not app.exception
    assert len(app.get("plotly_chart")) == 2
