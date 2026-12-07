"""Send the actual image bytes through each architecture's equivalent HTTP interface."""

import asyncio
import json
from pathlib import Path
import subprocess
from time import perf_counter_ns, time_ns

import httpx
from pydantic import ValidationError

from .contracts import Architecture, ServiceInfo, TraceRecord, UploadResponse, digest
from .dataset import Sample
from .evaluator import prediction_fingerprint


def git_version(worktree: Path, branch: str) -> str:
    """Require the declared, reproducibly versioned architecture checkout."""
    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(worktree), *args], text=True).strip()

    if git("branch", "--show-current") != branch or git("status", "--porcelain"):
        raise ValueError(f"Expected a clean checkout of {branch} in {worktree}.")
    return git("rev-parse", "HEAD")


def catalog_parents(catalog: list[dict]) -> dict[int, int]:
    """Resolve existing SmartPrint subcategory IDs to their parent IDs."""
    return {entry["id"]: category["id"] for category in catalog for entry in category["subcategories"]}


class SmartPrintHTTP:
    """Adapter for the real upload, catalog, and opt-in trace endpoints."""

    def __init__(self, client: httpx.AsyncClient, spec: Architecture, timeout: float, trace_timeout: float) -> None:
        self.client = client
        self.spec = spec
        self.timeout = timeout
        self.trace_timeout = trace_timeout

    def url(self, path: str) -> str:
        return str(self.spec.base_url).rstrip("/") + path

    async def inspect(self, variant: str) -> tuple[ServiceInfo, list[dict], str]:
        """Verify service identity, current commit, and the active taxonomy."""
        commit = git_version(self.spec.worktree, self.spec.branch)
        meta = await self.client.get(self.url(self.spec.metadata_path), timeout=10)
        meta.raise_for_status()
        info = ServiceInfo.model_validate(meta.json())
        profile = self.spec.profile
        if profile is None:
            matches = info.profile is None and info.variant == variant and info.provider == "gemini"
        else:
            matches = (info.profile == profile and info.variant == profile.strategy
                       and info.provider == profile.provider() and info.models == profile.models())
        if not matches:
            raise ValueError(f"Service for {variant} is misconfigured: {info.variant}/{info.provider}.")
        if info.commit != commit:
            raise ValueError(f"Service for {variant} does not report the expected commit; restart it.")
        response = await self.client.get(self.url(self.spec.catalog_path), timeout=10)
        response.raise_for_status()
        catalog = response.json()
        if digest(catalog) != info.catalog_sha256:
            raise ValueError(f"Catalog returned by {variant} does not match its service fingerprint.")
        return info, catalog, commit

    async def upload(self, sample: Sample, correlation: str) -> tuple[dict, UploadResponse | None]:
        """Time the upload through the response body and retain exactly the returned response."""
        started = perf_counter_ns()
        outcome: dict = {"status": "transport_error"}
        body = None
        try:
            async with asyncio.timeout(self.timeout):
                response = await self.client.post(self.url(self.spec.upload_path), content=sample.data,
                                                  headers={"Content-Type": sample.entry.mime,
                                                           "X-Benchmark-Trace": correlation}, timeout=self.timeout)
        except (httpx.TimeoutException, TimeoutError) as error:
            outcome.update(status="timeout", error=type(error).__name__)
        except httpx.RequestError as error:
            outcome["error"] = type(error).__name__
        else:
            outcome.update(http_status=response.status_code, response=response.text)
        finished = perf_counter_ns()
        outcome.update(latency_ns=finished - started, completed_ns=time_ns(), completed_monotonic_ns=finished)
        if "http_status" not in outcome:
            return outcome, body
        try:
            payload = json.loads(outcome["response"])
        except ValueError:
            outcome.update(http_json_valid=False, status="invalid_json", error="response_is_not_json")
        else:
            outcome["http_json_valid"] = True
            if outcome["http_status"] != 200:
                outcome.update(status="http_error", error=f"HTTP {outcome['http_status']}")
                if outcome["http_status"] == 504:
                    outcome["status"] = "timeout"
                return outcome, body
            try:
                body = UploadResponse.model_validate(payload)
            except ValidationError:
                outcome.update(http_schema_valid=False, status="invalid_schema", error="invalid_upload_response")
            else:
                outcome.update(http_schema_valid=True, classification_incomplete=body.classification_incomplete,
                               prediction_sha256=prediction_fingerprint(body.extraction))
                if body.extraction is None:
                    outcome.update(status="missing_extraction", error="no_extraction_returned")
                elif body.classification_incomplete:
                    outcome.update(status="partial", error="incomplete_classification")
                else:
                    outcome.update(status="ok", error=None)
        return outcome, body

    async def trace(self, correlation: str) -> dict | None:
        """Poll separately for an asynchronously published correlated trace."""
        path = self.url(self.spec.trace_path.format(correlation=correlation))
        try:
            async with asyncio.timeout(self.trace_timeout):
                while True:
                    response = await self.client.get(path, timeout=self.trace_timeout)
                    if response.status_code != 404:
                        if response.status_code != 200:
                            return None
                        record = TraceRecord.model_validate(response.json())
                        return record.model_dump(mode="json") if record.id == correlation else None
                    await asyncio.sleep(.025)
        except (TimeoutError, httpx.RequestError, ValueError):
            return None


def validate_visual_trace(trace: dict, sample: Sample) -> bool:
    """Compare the model-side image digest and modality with the original input."""
    calls = [span["attributes"] for span in trace["spans"] if span["name"] == "provider"]
    vision = [call for call in calls if call["stage"] in {"combined", "extraction"}]
    image = trace.get("visual_input", {})
    return (len(vision) == 1 and vision[0]["input_kind"] == "image" and image.get("sha256") == sample.entry.sha256
            and image.get("mime") == sample.entry.mime and image.get("bytes") == sample.entry.size_bytes)


def validate_provider_trace(trace: dict, spec: Architecture) -> bool:
    """Check that the measured calls actually used the configured stage bindings."""
    if spec.profile is None:
        return True
    expected = {stage if stage in {"combined", "extraction"} else "classification": binding
                for stage, binding in spec.profile.stages().items()}
    for span in trace["spans"]:
        if span["name"] != "provider":
            continue
        attributes = span["attributes"]
        binding = expected.get(attributes.get("stage"))
        if binding is None or (attributes.get("provider"), attributes.get("model")) != (binding.provider, binding.model):
            return False
    return True
