"""Compare SmartPrint's receipt pipelines against the same labelled cases."""

import argparse
import asyncio
from base64 import b64decode
from datetime import datetime, timezone
from getpass import getpass
from hashlib import sha256
import json
from math import ceil
from os import getenv
from pathlib import Path
from statistics import median
from time import perf_counter
import unicodedata

from httpx2 import AsyncClient, MockTransport, Request, Response

from ai import DEFAULT_GEMINI_MODEL, GEMINI_VARIANTS, build_gemini_processor
from ai.contracts import ReceiptExtractionError, Ticket
from ai.decision import DECISION_MODEL
from ai.gemini import RECEIPT_IMAGE_INSTRUCTION, open_gemini_client
from receipt_benchmark_cases import CASES, BenchmarkCase


PRICING_URL = "https://aistudio.google.com/docs/pricing"
RATES_USD_PER_MILLION = {
    DEFAULT_GEMINI_MODEL: {"input": 0.25, "cached_input": 0.025, "output_and_thinking": 1.50},
    DECISION_MODEL: {"input": 0.10, "cached_input": 0.10, "output_and_thinking": 0.0},
}
STAGES = {
    "flash-single": ("combined",),
    "flash-two-calls": ("extraction", "classification"),
    "flash-decision": ("extraction", "classification"),
}


def estimated_usd(model: str, usage: dict) -> float | None:
    """Estimate the standard paid-tier cost from returned token usage."""
    rates = RATES_USD_PER_MILLION.get(model)
    if rates is None or "total_input_tokens" not in usage:
        return None
    input_tokens = usage["total_input_tokens"]
    if model == DECISION_MODEL:
        return input_tokens * rates["input"] / 1_000_000
    if "total_output_tokens" not in usage:
        return None
    cached_tokens = usage.get("total_cached_tokens", 0)
    output_tokens = usage["total_output_tokens"] + usage.get("total_thought_tokens", 0)
    return (
        (input_tokens - cached_tokens) * rates["input"]
        + cached_tokens * rates["cached_input"]
        + output_tokens * rates["output_and_thinking"]
    ) / 1_000_000


class CallRecorder:
    """Measure the HTTP calls issued by one benchmark trial without storing payloads."""

    def __init__(self) -> None:
        """Create a fresh recorder for sequential use with a shared HTTP client."""
        self.calls: list[dict] = []
        self.stages: tuple[str, ...] = ()
        self.image_sha256 = ""

    def start_trial(self, variant: str, image_sha256: str) -> None:
        """Set the expected stages and digest for the next receipt trial."""
        self.calls = []
        self.stages = STAGES[variant]
        self.image_sha256 = image_sha256

    async def request(self, request: Request) -> None:
        """Verify the outbound input and record its metadata before network I/O."""
        if len(self.calls) >= len(self.stages):
            raise ValueError("Benchmark encountered an unexpected extra provider request.")
        stage = self.stages[len(self.calls)]
        body = json.loads(request.content)
        call = {
            "stage": stage,
            "model": body["model"],
            "endpoint": request.url.path,
            "input": audit_input(stage, body["input"], self.image_sha256),
            "latency_ms": None,
            "http_status": None,
            "usage": {},
            "estimated_usd": None,
        }
        self.calls.append(call)
        request.extensions["benchmark_call"] = (call, perf_counter())

    async def response(self, response: Response) -> None:
        """Measure through the response body and record only billable usage fields."""
        call, started = response.request.extensions["benchmark_call"]
        call["http_status"] = response.status_code
        await response.aread()
        call["latency_ms"] = (perf_counter() - started) * 1000
        try:
            payload = response.json()
        except ValueError:
            return
        usage = payload.get("usage") if isinstance(payload, dict) else None
        if isinstance(usage, dict):
            call["usage"] = {
                key: value for key, value in usage.items()
                if key.startswith("total_") and type(value) is int and value >= 0
            }
            call["estimated_usd"] = estimated_usd(call["model"], call["usage"])


def audit_input(stage: str, content: object, expected_sha256: str) -> dict:
    """Require the original PNG and only the generic instruction for visual requests."""
    if stage == "classification":
        if not isinstance(content, str):
            raise ValueError("Benchmark classification expects text from the extraction stage.")
        return {"kind": "text", "image_count": 0}

    instruction = {"type": "text", "text": RECEIPT_IMAGE_INSTRUCTION}
    if not isinstance(content, list) or len(content) != 2 or content[0] != instruction:
        raise ValueError("Benchmark vision expects exactly one image and the generic instruction.")
    image = content[1]
    if not isinstance(image, dict) or image.get("type") != "image" or image.get("mime_type") != "image/png":
        raise ValueError("Benchmark vision expects an inline PNG.")
    try:
        image_bytes = b64decode(image["data"], validate=True)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Benchmark vision received an invalid inline image.") from error
    digest = sha256(image_bytes).hexdigest()
    if not image_bytes.startswith(b"\x89PNG\r\n\x1a\n") or digest != expected_sha256:
        raise ValueError("Benchmark vision did not send the test case's exact PNG bytes.")
    return {
        "kind": "image", "image_count": 1, "mime_type": "image/png", "image_bytes": len(image_bytes),
        "sha256": digest, "generic_instruction_only": True,
    }


def normalized(value: str | None) -> str:
    """Ignore capitalization, accents, and spacing when matching labelled text."""
    return " ".join("".join(
        char for char in unicodedata.normalize("NFKD", (value or "").casefold()) if not unicodedata.combining(char)
    ).split())


def score(case: BenchmarkCase, ticket: Ticket | None, incomplete: bool) -> dict:
    """Score missing and extra lines, extracted fields, and leaf IDs against ground truth."""
    items = ticket.items if ticket else []
    unmatched = set(range(len(items)))
    counts = dict(
        expected=len(case.lines), predicted=len(items), matched=0, amount_checks=3 * len(case.lines),
        amounts_correct=0, headers_correct=0, headers_checked=2, classified_correct=0,
        known_expected=sum(line.subcategory_id is not None for line in case.lines), known_correct=0,
        unknown_expected=sum(line.subcategory_id is None for line in case.lines), unknown_correct=0,
        assigned_on_matches=0, negative_cases=int(not case.lines),
        negative_passed=int(not case.lines and ticket is not None and not items),
    )
    if ticket is not None:
        counts["headers_correct"] = sum((
            (ticket.purchase_date.isoformat() if ticket.purchase_date else None) == case.date,
            normalized(ticket.purchase_location) == normalized(case.store),
        ))

    def amount_matches(index: int, expected: dict) -> int:
        item = items[index].model_dump(mode="json")
        return sum(item[field] == expected[field] for field in ("quantity", "weight_kg", "line_total"))

    for line in case.lines:
        names = {normalized(name) for name in (line.name, *line.aliases)}
        candidates = [i for i in sorted(unmatched) if normalized(items[i].normalized_name) in names]
        if not candidates:
            continue
        expected = line.fields()
        index = max(candidates, key=lambda i: amount_matches(i, expected))
        unmatched.remove(index)
        counts["matched"] += 1
        counts["amounts_correct"] += amount_matches(index, expected)
        assigned = items[index].subcategory_id
        counts["assigned_on_matches"] += int(assigned is not None)
        if assigned == line.subcategory_id and (assigned is not None or not incomplete):
            counts["classified_correct"] += 1
            counts["unknown_correct" if assigned is None else "known_correct"] += 1
    return counts


def metrics(counts: dict) -> dict:
    """Compute micro-averaged quality metrics, leaving empty denominators undefined."""
    def ratio(numerator: str, denominator: str) -> float | None:
        return counts[numerator] / counts[denominator] if counts[denominator] else None

    return {
        "line_precision": ratio("matched", "predicted"),
        "line_recall": ratio("matched", "expected"),
        "line_f1": 2 * counts["matched"] / (counts["expected"] + counts["predicted"])
        if counts["expected"] + counts["predicted"] else None,
        "amount_field_accuracy": ratio("amounts_correct", "amount_checks"),
        "header_accuracy": ratio("headers_correct", "headers_checked"),
        "classification_accuracy_all_lines": ratio("classified_correct", "expected"),
        "classification_accuracy_matched_lines": ratio("classified_correct", "matched"),
        "known_subcategory_recall": ratio("known_correct", "known_expected"),
        "correct_abstention_rate": ratio("unknown_correct", "unknown_expected"),
        "assignment_rate_matched_lines": ratio("assigned_on_matches", "matched"),
        "no_receipt_pass_rate": ratio("negative_passed", "negative_cases"),
    }


def mock_response(request: Request, case: BenchmarkCase) -> Response:
    """Return deterministic contract fixtures for exercising the runner offline."""
    body = json.loads(request.content)
    lines = [line.fields() for line in case.lines]
    usage = {"total_input_tokens": 240, "total_output_tokens": 80, "total_thought_tokens": 20}
    if request.url.path.endswith("/decisions"):
        answers = {
            key: {"type": "choice", "choice": str(lines[int(key)]["subcategory_id"] or "unknown")}
            for key in body["questions"]
        }
        return Response(200, json={"answers": answers, "usage": {"total_input_tokens": 300, "total_output_tokens": 0}})
    schema = body["response_format"]["schema"]
    if "classifications" in schema["properties"]:
        output = {"classifications": [
            {"line_id": i, "subcategory_id": line["subcategory_id"]} for i, line in enumerate(lines)
        ]}
    else:
        if "ReceiptItem" not in schema.get("$defs", {}):
            for line in lines:
                del line["subcategory_id"]
        output = {"purchase_date": case.date, "purchase_location": case.store, "items": lines}
    return Response(200, json={
        "status": "completed",
        "steps": [{"type": "model_output", "content": [{"type": "text", "text": json.dumps(output)}]}],
        "usage": usage,
    })


async def run_trials(client: AsyncClient, variants: tuple[str, ...], repeats: int, set_case) -> list[dict]:
    """Run each variant on identical images, rotating its position across trials."""
    recorder = CallRecorder()
    client.event_hooks["request"].append(recorder.request)
    client.event_hooks["response"].append(recorder.response)
    trials = []
    images = [case.image() for case in CASES]
    for repetition in range(repeats):
        for index, (case, image) in enumerate(zip(CASES, images, strict=True)):
            set_case(case)
            offset = (index + repetition) % len(variants)
            image_sha256 = sha256(image).hexdigest()
            for variant in variants[offset:] + variants[:offset]:
                recorder.start_trial(variant, image_sha256)
                processor = build_gemini_processor(client, variant)
                started = perf_counter()
                ticket = None
                incomplete = False
                error = None
                try:
                    result = await processor.process(image, "image/png")
                    ticket = result.ticket
                    incomplete = result.classification_incomplete
                except (ReceiptExtractionError, TimeoutError) as failure:
                    error = str(failure) or type(failure).__name__
                elapsed = (perf_counter() - started) * 1000
                quality_counts = score(case, ticket, incomplete)
                quality = metrics(quality_counts)
                for call in recorder.calls:
                    stage = call["stage"]
                    call["quality"] = {
                        name: value for name, value in quality.items()
                        if stage == "combined" or name in STAGE_QUALITY[stage]
                    }
                costs = [call["estimated_usd"] for call in recorder.calls]
                trials.append({
                    "variant": variant, "case": case.id, "repetition": repetition + 1,
                    "image_sha256": image_sha256, "latency_ms": elapsed,
                    "estimated_usd": sum(costs) if costs and None not in costs else None,
                    "error": error, "classification_incomplete": incomplete, "calls": recorder.calls,
                    "quality_counts": quality_counts, "quality": quality,
                })
    return trials


STAGE_QUALITY = {
    "extraction": {"line_precision", "line_recall", "line_f1", "amount_field_accuracy", "header_accuracy", "no_receipt_pass_rate"},
    "classification": {
        "classification_accuracy_all_lines", "classification_accuracy_matched_lines",
        "known_subcategory_recall", "correct_abstention_rate", "assignment_rate_matched_lines",
    },
}


def timing_and_cost(rows: list[dict]) -> dict:
    """Summarize measured timings and preserve the count of unknown costs."""
    elapsed = sorted(row["latency_ms"] for row in rows if row["latency_ms"] is not None)
    costs = [row["estimated_usd"] for row in rows if row["estimated_usd"] is not None]
    return {
        "samples": len(rows), "timed_samples": len(elapsed),
        "p50_ms": median(elapsed) if elapsed else None,
        "p95_ms": elapsed[ceil(len(elapsed) * 0.95) - 1] if elapsed else None,
        "estimated_usd_priced_samples": sum(costs) if costs else None,
        "unpriced_samples": len(rows) - len(costs),
    }


def summarize(trials: list[dict], variants: tuple[str, ...]) -> dict:
    """Produce comparable summaries by pipeline and per request stage."""
    summary = {}
    for variant in variants:
        rows = [trial for trial in trials if trial["variant"] == variant]
        counts = {key: sum(row["quality_counts"][key] for row in rows) for key in rows[0]["quality_counts"]}
        calls = [call for row in rows for call in row["calls"]]
        summary[variant] = timing_and_cost(rows) | {
            "failed_receipts": sum(row["error"] is not None for row in rows),
            "incomplete_classifications": sum(row["classification_incomplete"] for row in rows),
            "stages": {stage: timing_and_cost([call for call in calls if call["stage"] == stage]) for stage in STAGES[variant]},
            "quality": metrics(counts), "quality_counts": counts,
        }
    return summary


async def benchmark(api_key: str | None, variants: tuple[str, ...], repeats: int) -> dict:
    """Execute a live run or a deterministic mock and build the JSON report."""
    if api_key:
        async with open_gemini_client(api_key) as client:
            trials = await run_trials(client, variants, repeats, lambda case: None)
    else:
        case = CASES[0]

        def set_case(value: BenchmarkCase) -> None:
            nonlocal case
            case = value

        async with AsyncClient(
            base_url="https://mock.invalid/v1beta/", transport=MockTransport(lambda request: mock_response(request, case))
        ) as client:
            trials = await run_trials(client, variants, repeats, set_case)

    return {
        "mode": "live" if api_key else "mock", "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "repeats": repeats, "pricing_source": PRICING_URL, "rates_usd_per_million": RATES_USD_PER_MILLION,
        "summary": summarize(trials, variants), "trials": trials,
    }


def main() -> int:
    """Run the selected benchmark and print the summary or save the full report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="call the Gemini API instead of the offline mock")
    parser.add_argument("--variant", choices=GEMINI_VARIANTS, help="limit the run to one pipeline")
    parser.add_argument("--repeats", type=int, default=1, help="repetitions per ticket and pipeline")
    parser.add_argument("--output", type=Path, help="path for the full JSON report, including each call")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least one")
    api_key = None
    if args.live:
        api_key = getenv("GEMINI_API_KEY", "").strip() or getpass("Gemini API key (hidden): ").strip()
        if not api_key:
            parser.error("a Gemini API key is required for a live run")
    report = asyncio.run(benchmark(api_key, (args.variant,) if args.variant else GEMINI_VARIANTS, args.repeats))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"mode": report["mode"], "summary": report["summary"]}, indent=2))
    return int(any(row["error"] or row["classification_incomplete"] for row in report["trials"]))


if __name__ == "__main__":
    raise SystemExit(main())
