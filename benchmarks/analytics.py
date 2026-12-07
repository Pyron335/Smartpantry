"""Summarize measured timings, reliability, quality, and estimated costs."""

from collections import Counter, defaultdict
from itertools import combinations
import json
from math import ceil
from statistics import mean, pstdev

from .adapters import catalog_parents
from .contracts import Receipt, UploadResponse
from .evaluator import classification_summary, evaluate, ratio
from .store import Store


def distribution(values) -> dict:
    """Describe a population with nearest-rank percentiles and explicit sample counts."""
    data = sorted(value for value in values if value is not None)
    result = dict(samples=len(data), mean=None, minimum=None, maximum=None, stddev=None,
                  p50=None, p90=None, p95=None, p99=None)
    if data:
        result.update(mean=mean(data), minimum=data[0], maximum=data[-1], stddev=pstdev(data))
        result.update({f"p{p}": data[ceil(len(data) * p / 100) - 1] for p in (50, 90, 95, 99)})
    return result


def milliseconds(ns: int | None) -> float | None:
    """Convert measured nanoseconds while preserving missing values."""
    return ns / 1e6 if ns is not None else None


def throughput(attempts: list[dict]) -> dict:
    """Compute observed attempt and successful throughput across uninterrupted batches."""
    windows = defaultdict(list)
    for row in attempts:
        if row["completed_monotonic_ns"] is not None:
            windows[row["batch"]].append(row)
    measurements = []
    for rows in windows.values():
        seconds = (max(row["completed_monotonic_ns"] for row in rows)
                   - min(row["started_monotonic_ns"] for row in rows)) / 1e9
        if seconds > 0:
            measurements.append((seconds, len(rows), sum(row["status"] == "ok" for row in rows)))
    total = sum(seconds for seconds, _, _ in measurements)
    return {"attempts_per_second": ratio(sum(n for _, n, _ in measurements), total),
            "successful_per_second": ratio(sum(ok for _, _, ok in measurements), total),
            "max_successful_per_second": max((ok / seconds for seconds, _, ok in measurements), default=None),
            "batches": len(measurements)}


def accuracy(rows: list[dict], catalog: list[dict]) -> dict:
    """Aggregate only evaluated, reviewed tickets and use every expected product as a denominator."""
    scores = [json.loads(row["metrics_json"]) for row in rows if row["metrics_json"] is not None]
    counts, checks, fields, categories, leaves = (Counter() for _ in range(5))
    for score in scores:
        counts.update(score["counts"])
        checks.update(score["field_checks"])
        fields.update(score["fields"])
        categories.update(tuple(pair) for pair in score["category_pairs"])
        leaves.update(tuple(pair) for pair in score["subcategory_pairs"])
    expected, predicted, matched = (counts[key] for key in ("expected", "predicted", "matched"))
    return {
        "reviewed_runs": len(scores), "counts": dict(counts), "omitted": counts["omitted"] if scores else None,
        "invented": counts["invented"] if scores else None, "precision": ratio(matched, predicted),
        "recall": ratio(matched, expected), "f1": ratio(2 * matched, expected + predicted),
        "field_accuracy": {name: ratio(fields[name], checks[name]) for name in (
            "name", "quantity", "weight_kg", "line_total", "unit_price", "measure")},
        "date_accuracy": ratio(sum(score["header"]["date"] for score in scores), len(scores)),
        "store_accuracy": ratio(sum(score["header"]["supermarket"] for score in scores), len(scores)),
        "perfect_receipt_rate": ratio(sum(score["perfect"] for score in scores), len(scores)),
        "hallucination_rate": ratio(counts["invented"], predicted),
        "category_accuracy": ratio(counts["category_correct"], expected),
        "subcategory_accuracy": ratio(counts["subcategory_correct"], expected),
        "category_given_correct_extraction": ratio(counts["category_correct_given_extraction"], counts["fully_extracted"]),
        "subcategory_given_correct_extraction": ratio(counts["subcategory_correct_given_extraction"], counts["fully_extracted"]),
        "global_item_accuracy": ratio(counts["global_correct"], expected),
        "categories": classification_summary(categories, {str(category["id"]) for category in catalog}),
        "subcategories": classification_summary(leaves, {str(key) for key in catalog_parents(catalog)}),
    }


def validity(values: list[bool | int | None]) -> dict:
    """Pair a rate with its observation count and count of unavailable values."""
    known = [value for value in values if value is not None]
    return {"rate": ratio(sum(known), len(known)), "observations": len(known), "unavailable": len(values) - len(known)}


def reliability(rows: list[dict], attempts: list[dict], calls: list[dict]) -> dict:
    """Separate final receipt success, HTTP attempts, and provider-level failures."""
    states = Counter(row["status"] for row in rows)
    conditions = Counter(row["status"] for row in attempts)
    limited = {call["run_id"] for call in calls if call["http_status"] == 429}
    limited.update(row["run_id"] for row in attempts if row["http_status"] == 429)
    groups = defaultdict(list)
    for row in rows:
        if row["prediction_sha256"] is not None:
            groups[row["ticket_id"]].append(row["prediction_sha256"])
    repeats = [left == right for hashes in groups.values() for left, right in combinations(hashes, 2)]
    spans = [span["attributes"] for row in rows if row["trace_json"]
             for span in json.loads(row["trace_json"])["spans"] if span["name"] == "json_validation"]
    return {"success_rate": ratio(states["ok"], len(rows)), "failure_rate": ratio(len(rows) - states["ok"], len(rows)),
            "timeout_rate": ratio(conditions["timeout"], len(attempts)), "retry_rate": ratio(len({
                row["run_id"] for row in attempts if row["number"] > 1}), len(rows)),
            "rate_limit_rate": ratio(len(limited), len(rows)), "provider_api_error_rate": ratio(sum(
                call["error"] is not None or (call["http_status"] or 0) >= 400 for call in calls), len(calls)),
            "consistency": validity(repeats), "final_statuses": dict(states), "attempt_statuses": dict(conditions),
            "http_json_validity": validity([row["http_json_valid"] for row in rows]),
            "http_schema_compliance": validity([row["http_schema_valid"] for row in rows]),
            "provider_json_validity": validity([span.get("json_valid") for span in spans]),
            "provider_schema_compliance": validity([span.get("schema_valid") for span in spans])}


def economic(rows: list[dict], attempts: list[dict], calls: list[dict], traced_ids: set[str]) -> dict:
    """Estimate unit economics on complete-cost samples, including retries."""
    by_run, by_attempt = defaultdict(list), defaultdict(list)
    for call in calls:
        by_attempt[call["attempt"]].append(call["usd"])
    for attempt in attempts:
        costs = by_attempt[attempt["id"]]
        by_run[attempt["run_id"]].append(sum(costs) if attempt["id"] in traced_ids and None not in costs else None)
    priced = [(row, sum(by_run[row["run_id"]])) for row in rows if by_run[row["run_id"]] and None not in by_run[row["run_id"]]]
    total = sum(usd for _, usd in priced) if priced else None
    unit = ratio(total, len(priced)) if total is not None else None
    correct = sum(row["metrics_json"] is not None and json.loads(row["metrics_json"])["perfect"] for row, _ in priced)
    products = sum(len(response["extraction"]["items"]) for row, _ in priced if row["http_schema_valid"]
                   and (response := json.loads(row["response"])).get("extraction") is not None)
    categories = defaultdict(list)
    for call in calls:
        categories[(call.get("provider", "google"), call["model"], call["stage"])].append(call)
    tokens = ("input_tokens", "output_tokens", "cached_tokens", "reasoning_tokens")
    breakdown = []
    for (provider, model, stage), items in categories.items():
        known_costs = [item["usd"] for item in items if item["usd"] is not None]
        breakdown.append({"provider": provider, "model": model, "stage": stage, "calls": len(items),
                          "priced_calls": len(known_costs), "priced_usd": sum(known_costs) if known_costs else None,
                          "mean_usd_per_priced_call": ratio(sum(known_costs), len(known_costs)),
                          **{key: sum(item[key] for item in items if item[key] is not None)
                             if any(item[key] is not None for item in items) else None for key in tokens}})
    return {"priced_tickets": len(priced), "unpriced_tickets": len(rows) - len(priced), "provider_calls": len(calls),
            "total_priced_usd": total, "usd_per_ticket": unit, "usd_per_product": ratio(total, products) if total is not None else None,
            "usd_per_perfect_receipt": ratio(total, correct) if total is not None else None,
            "projections_usd": {volume: unit * volume if unit is not None else None for volume in (1000, 10000, 100000)},
            "breakdown": breakdown}


def summarize(store: Store, experiment: str) -> dict:
    """Calculate an auditable summary from the immutable experiment records."""
    attempts = store.all_attempts(experiment)
    calls = store.provider_calls(experiment)
    traced_ids = {row["attempt"] for row in store.rows("SELECT tr.attempt FROM traces tr JOIN attempts a ON a.id=tr.attempt "
                                                       "JOIN runs r ON r.id=a.run_id WHERE r.experiment=?", (experiment,))}
    results = defaultdict(list)
    for row in store.result_rows(experiment):
        results[row["architecture"]].append(row)
    summary = {}
    resources = store.rows("SELECT * FROM resources WHERE experiment=?", (experiment,))
    for name, rows in results.items():
        observed = [a for a in attempts if a["architecture"] == name]
        provider = [call for call in calls if call["architecture"] == name]
        stages = defaultdict(list)
        startup = {}
        for row in rows:
            if row["trace_json"]:
                trace = json.loads(row["trace_json"])
                startup[trace["runtime_id"]] = milliseconds(trace.get("startup_ns"))
                for span in trace["spans"]:
                    stages[span["name"]].append(milliseconds(span["duration_ns"]))
        usage = [row for row in resources if row["architecture"] == name]
        cpu = [row["cpu_seconds"] for row in usage if row["cpu_seconds"] is not None]
        summary[name] = {"performance": {
            "client_latency_ms": distribution(milliseconds(row["latency_ns"]) for row in rows),
            "successful_latency_ms": distribution(milliseconds(row["latency_ns"]) for row in rows if row["status"] == "ok"),
            "server_latency_ms": distribution(milliseconds(row["internal_ns"]) for row in rows),
            "cold_upload_ms": distribution(milliseconds(row["latency_ns"]) for row in rows if row["runtime_ordinal"] == 1),
            "warm_upload_ms": distribution(milliseconds(row["latency_ns"]) for row in rows if (row["runtime_ordinal"] or 0) > 1),
            "startup_ms": distribution(startup.values()), "stages_ms": {key: distribution(values) for key, values in stages.items()},
            "image_normalization_ms": None, "image_compression_ms": None,
            "throughput": throughput(observed), "cpu_seconds": sum(cpu) if cpu else None,
            "peak_rss_bytes": max((row["peak_rss_bytes"] for row in usage if row["peak_rss_bytes"] is not None), default=None),
        }, "accuracy": accuracy(rows, json.loads(rows[0]["catalog_json"])),
            "economics": economic(rows, observed, provider, traced_ids), "reliability": reliability(rows, observed, provider)}
    return summary


def reevaluate(store: Store, experiment: str) -> int:
    """Recompute scores offline from stored responses and original annotations."""
    threshold = json.loads(store.experiment(experiment)["plan_json"])["settings"]["name_similarity"]
    count = 0
    for row in store.result_rows(experiment):
        if row["ground_truth_json"] is None:
            continue
        reference = Receipt.model_validate_json(row["ground_truth_json"])
        valid = row["http_schema_valid"] and row["status"] not in {"input_mismatch", "trace_unavailable"}
        body = UploadResponse.model_validate_json(row["response"]) if valid else None
        score = evaluate(reference, body.extraction if body else None, catalog_parents(json.loads(row["catalog_json"])),
                         threshold, body.classification_incomplete if body else False)
        store.reevaluate(row["run_id"], row["id"], score)
        count += 1
    return count
