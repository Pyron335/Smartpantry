"""Collect opt-in, per-request timing without changing the upload response."""

import asyncio
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from hashlib import sha256
import json
import logging
from pathlib import Path
import re
from time import perf_counter_ns
from uuid import uuid4

try:
    from opentelemetry import trace as otel
except ImportError:
    otel = None

TRACE_ID = re.compile(r"[0-9a-f]{32}")
RUNTIME_ID = uuid4().hex
PROCESS_STARTED_NS = perf_counter_ns()
TRACER = otel.get_tracer(__name__) if otel else None
CURRENT: ContextVar[dict | None] = ContextVar("benchmark_trace", default=None)
logger = logging.getLogger(__name__)


def fingerprint(value: object) -> str:
    """Hash stable JSON metadata without retaining prompt or receipt text."""
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


@contextmanager
def phase(name: str, **attributes):
    """Measure an offset and duration and optionally create an OpenTelemetry span."""
    trace = CURRENT.get()
    if trace is None:
        yield attributes
        return
    started = perf_counter_ns()
    event = {"name": name, "start_ns": started - trace["started_ns"], "attributes": attributes}
    trace["spans"].append(event)
    context = TRACER.start_as_current_span(name, attributes={"benchmark.id": trace["id"]}) if TRACER else nullcontext()
    try:
        with context:
            yield attributes
    except BaseException as error:
        attributes["error"] = type(error).__name__
        raise
    finally:
        event["duration_ns"] = perf_counter_ns() - started


def image_input(image: bytes, mime: str) -> None:
    """Record the digest of the bytes selected for the visual provider request."""
    trace = CURRENT.get()
    if trace is not None:
        trace["visual_input"] = {"sha256": sha256(image).hexdigest(), "bytes": len(image), "mime": mime}


async def provider_post(client, endpoint: str, *, payload: dict, stage: str, prompt_hash=None, **options):
    """Time the same provider POST and return its response plus an optional call record."""
    trace = CURRENT.get()
    if trace is None:
        return await client.post(endpoint, json=payload, **options), None
    content = payload["input"]
    prompt_hash = prompt_hash or fingerprint([payload.get("system_instruction"), payload.get("response_format")])
    with phase("provider", stage=stage, model=payload["model"], endpoint=endpoint,
               input_kind="image" if isinstance(content, list) and any(p.get("type") == "image" for p in content) else "text",
               prompt_sha256=prompt_hash, retries=0) as call:
        response = await client.post(endpoint, json=payload, **options)
        call["status"] = response.status_code
    return response, call


def provider_usage(call: dict | None, envelope: object) -> None:
    """Copy only the usage fields actually returned by the provider."""
    if call is None or not isinstance(envelope, dict):
        return
    call["reported_model"] = envelope.get("model_version") or envelope.get("model")
    usage = envelope.get("usage")
    if isinstance(usage, dict):
        call["usage"] = {key: usage.get(key) for key in (
            "total_input_tokens", "total_output_tokens", "total_cached_tokens", "total_thought_tokens"
        ) if type(usage.get(key)) is int and usage[key] >= 0}


class ReceiptTraceMiddleware:
    """Expose a correlation record only for opted-in uploads in a benchmark process."""

    def __init__(self, app, directory: Path) -> None:
        self.app = app
        self.directory = directory
        self.ordinal = 0

    async def __call__(self, scope, receive, send):
        """Time the ASGI request until its final body and write a separate trace file."""
        if scope["type"] != "http" or scope["path"] != "/api/photos" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        correlation = dict(scope["headers"]).get(b"x-benchmark-trace", b"").decode("ascii", errors="replace")
        if not TRACE_ID.fullmatch(correlation):
            await self.app(scope, receive, send)
            return

        self.ordinal += 1
        trace = {"id": correlation, "runtime_id": RUNTIME_ID, "ordinal": self.ordinal,
                 "started_ns": perf_counter_ns(), "spans": []}
        state = getattr(scope.get("app"), "state", None)
        trace["startup_ns"] = getattr(state, "benchmark_startup_ns", None)
        token = CURRENT.set(trace)

        async def traced_send(message):
            if message["type"] == "http.response.start":
                trace["http_status"] = message["status"]
            if message["type"] == "http.response.body" and not message.get("more_body"):
                trace["duration_ns"] = perf_counter_ns() - trace["started_ns"]
            await send(message)

        try:
            await self.app(scope, receive, traced_send)
        finally:
            CURRENT.reset(token)
            trace.setdefault("duration_ns", perf_counter_ns() - trace["started_ns"])
            try:
                await asyncio.to_thread(self._write, correlation, trace)
            except OSError:
                logger.warning("Could not write receipt trace %s", correlation)

    def _write(self, correlation: str, trace: dict) -> None:
        """Publish the completed trace atomically for the separate read endpoint."""
        path = self.directory / f"{correlation}.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(trace, separators=(",", ":")), encoding="utf-8")
        temporary.replace(path)
