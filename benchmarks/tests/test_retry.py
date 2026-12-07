"""Persist a failed HTTP attempt and retry the same binary input once."""

import argparse
import asyncio
from hashlib import sha256
import json
from pathlib import Path

import httpx

from benchmarks.__main__ import export_results
from benchmarks.adapters import SmartPrintHTTP
from benchmarks.analytics import summarize
from benchmarks.contracts import Architecture, DatasetEntry
from benchmarks.dataset import Sample
from benchmarks.runner import perform_trial, pricing_at
from benchmarks.store import Store


def test_retry_retains_both_attempts_and_exports_the_terminal_run(tmp_path):
    data = b"test bytes sent as the complete HTTP body"
    entry = DatasetEntry(id="receipt", group_id="receipt", split="test", image="images/example.png",
                         sha256=sha256(data).hexdigest(), width=1, height=1, size_bytes=len(data), mime="image/png")
    sample = Sample(entry, data, None, None)
    spec = Architecture(branch="branch", worktree=tmp_path, base_url="http://127.0.0.1:8000",
                        maximum_calls={"gemini-3.1-flash-lite": 1})
    pricing = pricing_at(Path(__file__).resolve().parents[2] / "prices.yaml")
    statuses = {}

    def request_handler(request):
        if request.method == "POST":
            assert request.content == data and request.headers["content-type"] == "image/png"
            status = 503 if not statuses else 200
            statuses[request.headers["x-benchmark-trace"]] = status
            return httpx.Response(status, json={"media_type": "image/png", "size_bytes": len(data), "width": 1, "height": 1,
                                                "extraction": {"purchase_date": None, "purchase_location": None, "items": []}})
        correlation = request.url.path.rsplit("/", 1)[-1]
        return httpx.Response(200, json={"id": correlation, "duration_ns": 100, "ordinal": len(statuses),
                                        "runtime_id": "test", "visual_input": {"sha256": entry.sha256,
                                                                                 "bytes": len(data), "mime": entry.mime},
                                        "spans": [{"name": "provider", "start_ns": 1, "duration_ns": 10,
                                                   "attributes": {"stage": "combined", "model": "gemini-3.1-flash-lite",
                                                                  "endpoint": "interactions", "status": statuses[correlation],
                                                                  "input_kind": "image"}}]})

    with Store(tmp_path / "database.sqlite3") as store:
        store.initialize("mock-retry", {"settings": {"source": "mock"}}, "dataset", {"single": {
            "branch": "branch", "commit": "commit", "service": {}, "catalog": [],
        }}, [sample], [("single", "receipt", 1)])
        run = store.pending("mock-retry")[0]

        async def send():
            async with httpx.AsyncClient(transport=httpx.MockTransport(request_handler)) as client:
                await perform_trial(store, run, SmartPrintHTTP(client, spec, 2, 1), sample, pricing, {},
                                    {"retries": 1, "retry_statuses": [503], "retry_backoff_seconds": 0},
                                    "batch", asyncio.Semaphore(1))

        asyncio.run(send())
        assert [row["http_status"] for row in store.all_attempts("mock-retry")] == [503, 200]
        assert len(store.result_rows("mock-retry")) == 1
        summary = summarize(store, "mock-retry")["single"]
        assert summary["reliability"]["retry_rate"] == 1
        assert summary["reliability"]["provider_api_error_rate"] == .5
        assert summary["economics"]["usd_per_ticket"] is None
        assert summary["accuracy"]["reviewed_runs"] == 0
        for format in ("csv", "json"):
            args = argparse.Namespace(experiment="mock-retry", format=format, table="attempts", output=None)
            path = export_results(store, args, tmp_path)
            assert path.exists()
            if format == "json":
                assert len(json.loads(path.read_bytes())["attempts"]) == 2
