"""Check known metric outcomes, manifest invariants, and provider cost arithmetic."""

from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from benchmarks.analytics import accuracy, distribution, throughput
from benchmarks.contracts import DatasetEntry, Manifest, Receipt, canonical
from benchmarks.cost import calculate, estimate
from benchmarks.evaluator import evaluate
from benchmarks.runner import pricing_at


def test_percentiles_and_throughput():
    assert distribution([1, 2, 3, 10, None]) == {
        "samples": 4, "mean": 4, "minimum": 1, "maximum": 10,
        "stddev": pytest.approx(3.53553390593), "p50": 2, "p90": 10, "p95": 10, "p99": 10,
    }
    assert throughput([{"batch": "a", "completed_monotonic_ns": 1_000_000_000, "started_monotonic_ns": 0, "status": "ok"},
                       {"batch": "a", "completed_monotonic_ns": 2_000_000_000, "started_monotonic_ns": 500, "status": "timeout"}]) == {
        "attempts_per_second": 1, "successful_per_second": .5, "max_successful_per_second": .5, "batches": 1,
    }


def item(name, quantity=1, leaf=3):
    return {"normalized_name": name, "quantity": quantity, "weight_kg": None, "line_total": Decimal("1.10"),
            "subcategory_id": leaf}


def ticket(items):
    return Receipt(purchase_date=None, purchase_location=None, items=items)


def test_extraction_fields_and_duplicate_matches_remain_independent():
    reference = ticket([item("Leche semidesnatada") | {"aliases": ["Leche semi"]},
                        item("Leche semidesnatada", quantity=2), item("Yogur")])
    found = ticket([item("Leche semidesnatada", quantity=3), item("LECHE SEMI"), item("Inventado", leaf=4)])
    scores = evaluate(reference, found, {3: 1, 4: 2}, 88)
    assert scores["counts"]["matched"] == 2
    assert scores["counts"]["fully_extracted"] == 1
    assert scores["counts"]["omitted"] == scores["counts"]["invented"] == 1
    assert scores["counts"]["subcategory_correct"] == 2
    assert scores["lines"][0]["predicted_index"] == 1
    assert scores["fields"]["quantity"] == 1
    assert scores["perfect"] is False
    catalog = [{"id": 1, "subcategories": [{"id": 3}]}, {"id": 2, "subcategories": [{"id": 4}]}]
    result = accuracy([{"metrics_json": canonical(scores)}], catalog)
    assert result["f1"] == result["subcategory_accuracy"] == pytest.approx(2 / 3)
    assert result["global_item_accuracy"] == pytest.approx(1 / 3)
    assert result["categories"]["micro_f1"] == pytest.approx(2 / 3)


def test_models_price_only_observed_metrics():
    pricing = pricing_at(Path(__file__).resolve().parents[2] / "prices.yaml")
    lite = "gemini-3.1-flash-lite"
    assert calculate(lite, {"total_input_tokens": 2000, "total_cached_tokens": 1000, "total_output_tokens": 500,
                           "total_thought_tokens": 500}, pricing) == pytest.approx(.001775)
    assert calculate(lite, {"total_input_tokens": 2000, "total_output_tokens": 500}, pricing) is None
    assert calculate("gemini-decision-1", {"total_input_tokens": 1000}, pricing) == pytest.approx(.0001)
    assert estimate({lite: 2}, 5, pricing)["calls"] == {lite: 10}


def test_group_leakage_and_duplicate_images_are_rejected():
    original = DatasetEntry(id="one", group_id="original", split="test", image="images/one.jpg", sha256="a" * 64,
                            width=10, height=10, size_bytes=12, mime="image/jpeg")
    other = original.model_copy(update={"id": "two", "sha256": "b" * 64, "split": "development"})
    with pytest.raises(ValidationError, match="cross development/test"):
        Manifest(entries=[original, other])
    with pytest.raises(ValidationError, match="Duplicate"):
        Manifest(entries=[original, other.model_copy(update={"sha256": original.sha256})])
