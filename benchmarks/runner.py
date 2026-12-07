"""Schedule reproducible sequential trials and isolated load experiments."""

import asyncio
from collections import defaultdict
from contextlib import asynccontextmanager
from hashlib import sha256
import json
import logging
from pathlib import Path
import platform
from random import Random
import subprocess
from time import perf_counter_ns, time_ns
from uuid import uuid4

import httpx
import psutil
import yaml

from .adapters import SmartPrintHTTP, catalog_parents, validate_provider_trace, validate_visual_trace
from .contracts import Config, Pricing, digest
from .cost import estimate
from .dataset import Sample, load_dataset
from .evaluator import evaluate
from .store import Store

log = logging.getLogger(__name__)


def pricing_at(path: Path) -> Pricing:
    """Load prices once for an experiment and snapshot them in storage."""
    return Pricing.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def runner_version() -> dict:
    """Record the benchmark code and client environment used to schedule trials."""
    checkout = Path(__file__).resolve().parents[1]
    version = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    code = {path.name: sha256(path.read_bytes()).hexdigest()
            for path in Path(__file__).parent.iterdir() if path.suffix in {".py", ".sql"}}
    return {"commit": version.stdout.strip() if version.returncode == 0 else None,
            "code_sha256": digest(code), "python": platform.python_version(), "platform": platform.platform(),
            "httpx": httpx.__version__}


def schedule(names: list[str], samples: list[Sample], repeats: int, seed: int, mode: str) -> list[tuple[str, str, int]]:
    """Randomize architecture order per ticket in latency mode and isolate load by architecture."""
    random = Random(seed)
    if mode == "load":
        order = names.copy()
        random.shuffle(order)
        work = [(sample.entry.id, trial) for trial in range(1, repeats + 1) for sample in samples]
        random.shuffle(work)
        return [(name, ticket, trial) for name in order for ticket, trial in work]
    result = []
    for trial in range(1, repeats + 1):
        for sample in samples:
            order = names.copy()
            random.shuffle(order)
            result.extend((name, sample.entry.id, trial) for name in order)
    return result


def load_inputs(settings: dict, config: Config) -> tuple[str, list[Sample], Pricing, dict]:
    """Assemble the versioned dataset and estimate request volume before contacting any service."""
    dataset_version, samples = load_dataset(Path(settings["manifest"]), settings["split"], set(settings["tickets"]),
                                            settings["limit"])
    pricing = pricing_at(config.pricing)
    planning = {name: estimate(config.architectures[name].call_budget(),
                               len(samples) * settings["repetitions"] * (settings["retries"] + 1), pricing)
                for name in settings["architectures"]}
    return dataset_version, samples, pricing, planning


@asynccontextmanager
async def resources(store: Store, experiment: str, batch: str, pids: dict[str, int | None]):
    """Sample CPU time and RSS for the independent local service processes."""
    records: dict[str, list[tuple[float, int]]] = defaultdict(list)
    processes = {}
    for name, pid in pids.items():
        if pid is not None:
            try:
                processes[name] = psutil.Process(pid)
            except psutil.Error:
                pass

    def sample() -> None:
        for name, process in processes.items():
            try:
                with process.oneshot():
                    times = process.cpu_times()
                    records[name].append((times.user + times.system, process.memory_info().rss))
            except psutil.Error:
                continue

    async def monitor() -> None:
        while True:
            await asyncio.sleep(.2)
            sample()

    sample()
    task = asyncio.create_task(monitor())
    try:
        yield
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        sample()
        for name in pids:
            readings = records[name]
            cpu = readings[-1][0] - readings[0][0] if len(readings) >= 2 else None
            store.resources(experiment, name, batch, cpu, max((row[1] for row in readings), default=None), len(readings))


async def perform_trial(store: Store, run: dict, adapter: SmartPrintHTTP, sample: Sample, pricing: Pricing, parents: dict,
                        settings: dict, batch: str, gate: asyncio.Semaphore) -> None:
    """Persist every attempt, keeping receipt-level failures independent."""
    while True:
        correlation = uuid4().hex
        async with gate:
            count = store.start_attempt(run["id"], correlation, batch, time_ns(), perf_counter_ns())
            outcome, response = await adapter.upload(sample, correlation)
        trace = await adapter.trace(correlation)
        if outcome["status"] in {"ok", "partial"}:
            if trace is None:
                outcome.update(status="trace_unavailable", error="correlated_trace_unavailable")
            elif not validate_visual_trace(trace, sample):
                outcome.update(status="input_mismatch", error="visual_input_mismatch")
            elif not validate_provider_trace(trace, adapter.spec):
                outcome.update(status="input_mismatch", error="provider_binding_mismatch")
        provider_retry = trace is not None and outcome["status"] != "ok" and any(
            span["attributes"].get("status") in settings["retry_statuses"]
            for span in trace["spans"] if span["name"] == "provider"
        )
        retry = (count <= settings["retries"] and (outcome["status"] in {"timeout", "transport_error"}
                 or outcome.get("http_status") in settings["retry_statuses"] or provider_retry))
        score = None
        if not retry and sample.ground_truth is not None:
            valid = response is not None and outcome["status"] not in {"input_mismatch", "trace_unavailable"}
            score = evaluate(sample.ground_truth, response.extraction if valid else None, parents,
                             settings["name_similarity"], response.classification_incomplete if valid else False)
        store.save_attempt(correlation, run["id"], outcome, trace, pricing, score, terminal=not retry)
        log.info(json.dumps({"event": "attempt", "trial": run["id"], "architecture": run["architecture"],
                             "correlation": correlation, "attempt": count, "status": outcome["status"], "retry": retry}))
        if not retry:
            return
        await asyncio.sleep(settings["retry_backoff_seconds"] * (2 ** (count - 1)))


async def execute(experiment: str, settings: dict, config: Config, store: Store) -> dict:
    """Run the selected plan, or resume unfinished trials using immutable snapshots."""
    dataset_version, samples, pricing, planning = load_inputs(settings, config)
    print(json.dumps({"experiment": experiment, "source": settings["source"], "planning": planning, "ticket_images": len(samples),
                      "reviewed_images": sum(sample.ground_truth is not None for sample in samples)}), flush=True)
    names = settings["architectures"]
    sample_index = {sample.entry.id: sample for sample in samples}
    async with httpx.AsyncClient(trust_env=False, limits=httpx.Limits(max_connections=150)) as client:
        adapters = {name: SmartPrintHTTP(client, config.architectures[name], settings["timeout_seconds"],
                                         settings["trace_timeout_seconds"]) for name in names}
        structure = {name: await adapter.inspect(name) for name, adapter in adapters.items()}
        if len({info.catalog_sha256 for info, _, _ in structure.values()}) != 1:
            raise ValueError("The selected services use different taxonomies; benchmark each catalog version separately.")
        known_leaves = set(catalog_parents(next(iter(structure.values()))[1]))
        for sample in samples:
            if sample.ground_truth is not None and any(item.subcategory_id is not None and item.subcategory_id not in known_leaves
                                                       for item in sample.ground_truth.items):
                raise ValueError(f"Reviewed annotation for {sample.entry.id} contains an unknown subcategory ID.")
        versions = {name: {"architecture": name, "branch": config.architectures[name].branch, "commit": commit,
                           "service": info.model_dump(mode="json", exclude={"pid", "runtime_id", "startup_ns"} |
                                                      ({"profile"} if info.profile is None else set())),
                           "catalog": catalog} for name, (info, catalog, commit) in structure.items()}
        version_ids = {name: info[2] for name, info in structure.items()}
        plan = {"settings": settings, "dataset_version": dataset_version, "commits": version_ids,
                "version_records": versions, "pricing": pricing.model_dump(mode="json"), "runner": runner_version(),
                "services": {name: spec.model_dump(mode="json", exclude={"worktree",
                                     "profile" if spec.profile is None else "maximum_calls"})
                             for name, spec in config.architectures.items() if name in names}}
        queue = schedule(names, samples, settings["repetitions"], settings["seed"], settings["mode"])
        store.initialize(experiment, plan, dataset_version, versions, samples, queue)
        pids = {name: info.pid if config.architectures[name].base_url.host == "127.0.0.1" else None
                for name, (info, _, _) in structure.items()}
        parents = {name: catalog_parents(catalog) for name, (_, catalog, _) in structure.items()}
        batch = uuid4().hex
        with store.lease(experiment, batch):
            async def heartbeat() -> None:
                while True:
                    await asyncio.sleep(5)
                    store.heartbeat(experiment, batch)

            async def task(run: dict, gate: asyncio.Semaphore) -> None:
                name = run["architecture"]
                await perform_trial(store, run, adapters[name], sample_index[run["ticket_id"]], pricing,
                                    parents[name], settings, batch, gate)

            async with asyncio.TaskGroup() as monitored:
                lease_task = monitored.create_task(heartbeat())
                try:
                    pending = store.pending(experiment)
                    if settings["mode"] == "latency" and pending:
                        gate = asyncio.Semaphore(1)
                        async with resources(store, experiment, batch, pids):
                            for run in pending:
                                await task(run, gate)
                    if settings["mode"] == "load":
                        grouped = defaultdict(list)
                        for run in pending:
                            grouped[run["architecture"]].append(run)
                        for name, runs in grouped.items():
                            gate = asyncio.Semaphore(settings["concurrency"])
                            async with resources(store, experiment, batch, {name: pids[name]}), asyncio.TaskGroup() as tasks:
                                for run in runs:
                                    tasks.create_task(task(run, gate))
                finally:
                    lease_task.cancel()
    return store.progress(experiment)
