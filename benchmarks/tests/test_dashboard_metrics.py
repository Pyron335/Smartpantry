"""Regression coverage for dashboard aggregations that can change rankings."""

from math import isclose

from dashboard.reliability import http_status_rows
from dashboard.stats import frontier, observed_throughput, paired, stage_allocation, summarize_quality


def test_partial_evidence_does_not_change_complete_precision_or_perfect_rate():
    def observation(complete, expected, predicted, matched):
        return {"score": {"items_complete": complete, "expected": expected, "predicted": predicted,
                          "matched": matched, "omitted": expected - matched,
                          "invented": predicted - matched if complete else None,
                          "unjudged_extra": None if complete else predicted - matched,
                          "fields": {}, "lines": [], "perfect_on_verifiable_fields": True if complete else None}}

    quality = summarize_quality([observation(True, 2, 2, 2), observation(False, 3, 10, 2)])
    assert quality["precision"] == (2, 2)
    assert quality["recall"] == (4, 5)
    assert quality["f1"] == (4, 4)
    assert quality["perfect"] == (1, 1)
    assert quality["counts"]["unjudged_extra"] == 8
    assert quality["counts"]["invented"] == 0


def test_stage_allocation_counts_nested_and_overlapping_spans_once():
    trace = {"duration_ns": 10_000_000, "spans": [
        {"name": "pipeline", "start_ns": 0, "duration_ns": 9_000_000},
        {"name": "extraction", "start_ns": 1_000_000, "duration_ns": 5_000_000},
        {"name": "classification", "start_ns": 6_000_000, "duration_ns": 3_000_000},
        {"name": "provider", "start_ns": 2_000_000, "duration_ns": 3_000_000},
        {"name": "json_validation", "start_ns": 4_000_000, "duration_ns": 2_000_000},
    ]}
    assert stage_allocation(trace) == {"Backend": 2, "Extracción": 1, "Clasificación": 3, "Red y API": 3, "Validación": 1}


def test_paired_latency_counts_images_and_preserves_cohort_compatibility():
    rows = []
    for image in range(8):
        for label, latency in (("base", 10), ("candidate", 5)):
            for repeat in range(2):
                rows.append(dict(series=label, image_sha=str(image), source="live", mode="latency", concurrency=1,
                                 workload="End-to-end", latency_ns=latency, status="ok", provider="google",
                                 strategy="Single Call", repetition=repeat))
    rows.append(rows[-1] | {"image_sha": "other", "latency_ns": 1000})
    comparisons = paired(rows, "base", "Latencia")
    assert len(comparisons) == 1
    assert comparisons[0]["images"] == 8
    assert comparisons[0]["improvement"] == comparisons[0]["low"] == comparisons[0]["high"] == 50
    assert not paired([r | {"mode": "load"} if r["series"] == "candidate" else r for r in rows], "base", "Latencia")


def test_throughput_uses_complete_monotonic_batches_after_filtering():
    attempts = [dict(batch="shared", status="ok", started_monotonic_ns=i * 10**9,
                     completed_monotonic_ns=(i + 2) * 10**9) for i in range(2)]
    rows = [{"run_id": i, "attempts": [attempt]} for i, attempt in enumerate(attempts)]
    assert observed_throughput(rows[:1], rows)["successful_per_second"] is None
    outcome = observed_throughput(rows, rows)
    assert outcome["attempts"] == 2
    assert isclose(outcome["successful_per_second"], 2 / 3)


def test_pareto_excludes_missing_and_dominated_observations():
    values = [{"cost": 1, "f1": .5}, {"cost": 1.1, "f1": .4}, {"cost": 2, "f1": .8}, {"cost": None, "f1": 1}]
    assert frontier(values, "cost", "f1") == [values[0], values[2]]


def test_http_statuses_report_backend_and_provider_denominators_independently():
    rows = [{"series": "pilot", "attempts": [{"http_status": 502}, {"http_status": None}],
             "calls": [{"http_status": 401, "provider": "openai"}, {"http_status": 200, "provider": "google"}]}]
    by_layer = {(r["layer"], r["provider"], r["code"]): (r["count"], r["n"], r["attempts"])
                for r in http_status_rows(rows)}
    assert by_layer == {("Backend", "", 502): (1, 1, 2),
                        ("Proveedor", "openai", 401): (1, 1, 1), ("Proveedor", "google", 200): (1, 1, 1)}
