"""Regression coverage for assignment, product groups and unavailable evidence."""

from itertools import product
from random import Random

import pytest

from benchmarks.contracts import PredictedReceipt, Receipt
from benchmarks.evaluator import evaluate, line_assignments
from benchmarks.matching import Edge, optimal_matches
from benchmarks.reference_scores import score_reference, summarize_scores


PARENTS = {3: 1, 4: 2}


def item(name="Leche", quantity=1, total=1, subcategory=3, aliases=()):
    return {"normalized_name": name, "quantity": quantity, "weight_kg": None, "line_total": total,
            "subcategory_id": subcategory, "aliases": list(aliases)}


def receipt(*items):
    return Receipt(purchase_date=None, purchase_location=None, items=list(items))


@pytest.mark.parametrize("reverse", [False, True])
def test_duplicate_amounts_find_global_best_assignment(reverse):
    reference = receipt(item(total=3), item(total=1))
    found = [item(total=1), item(total=2)]
    if reverse:
        found.reverse()
    prediction = receipt(*found)
    old_shape = evaluate(reference, prediction, PARENTS, 88)
    assert old_shape["fields"]["line_total"] == 1
    score = score_reference(reference, prediction, PARENTS, 88, True)
    assert score["matched"] == 2
    assert score["fields"]["line_total"] == {"correct": 1, "checks": 2, "unverifiable": 0, "ambiguous": 0}


@pytest.mark.parametrize("quantities,totals", [([3], [6]), ([1, 2], [2, 4]), ([1, 1, 1], [2, 2, 2])])
def test_quantity_groups_score_splits_and_merges_separately(quantities, totals):
    reference = receipt(item("Leche", 1, 2, aliases=["Leche UHT"]), item("Leche", 2, 4))
    prediction = receipt(*(item("Leche UHT", qty, total) for qty, total in zip(quantities, totals)))
    score = score_reference(reference, prediction, PARENTS, 88, True)
    assert score["matched"] == 1  # The alias is declared for one physical line.
    assert score["grouped"]["quantity"]["correct"] == score["grouped"]["line_total"]["correct"] == 1
    wrong = score_reference(reference, receipt(item("Leche", 2, 6)), PARENTS, 88, True)
    assert wrong["grouped"]["quantity"]["correct"] == 0
    assert wrong["grouped"]["line_total"]["correct"] == 1


def test_similar_names_prefer_identity_and_reject_conflicting_numeric_variants():
    reference = receipt(item("Yogur griego natural", total=1), item("Yogur griego naturales", total=2),
                        item("Agua mineral 1L"))
    prediction = receipt(item("Yogur griego naturales", total=1), item("Yogur griego natural", total=2),
                         item("Agua mineral 2L"))
    matched, _ = line_assignments(reference.items, prediction.items, 88)
    assert matched == {0: 1, 1: 0}
    typo = receipt(item("Yogur griego natual"))
    assert line_assignments(reference.items[:1], typo.items, 88)[0] == {0: 0}


@pytest.mark.parametrize("reverse", [False, True])
def test_ambiguous_pairs_are_not_used_to_infer_category_correctness(reverse):
    reference = receipt(item(subcategory=3), item(subcategory=4))
    predictions = [item(subcategory=4), item(subcategory=3)]
    if reverse:
        predictions.reverse()
    score = score_reference(reference, receipt(*predictions), PARENTS, 88, True)
    assert score["matched"] == 2
    assert score["fields"]["subcategory"] == {"correct": 0, "checks": 0, "unverifiable": 0, "ambiguous": 2}
    assert score["fields"]["line_total"]["correct"] == 2
    assert score["perfect_on_verifiable_fields"] is False


def test_partial_headers_and_unknown_reference_values_have_no_accuracy_denominator():
    reference = receipt(item(quantity=None, total=None, subcategory=None), item("Arroz", 2, 4))
    prediction = receipt(item(), item("Extra"))
    score = score_reference(reference, prediction, PARENTS, 88, False)
    assert score["matched"] == score["omitted"] == score["unjudged_extra"] == 1
    assert score["invented"] is score["grouped"] is score["perfect_on_verifiable_fields"] is None
    assert score["header"] == {"date": None, "supermarket": None}
    assert score["fields"]["quantity"] == {"correct": 0, "checks": 1, "unverifiable": 1, "ambiguous": 0}
    summary = summarize_scores([score])
    assert summary["recall"] == .5
    assert summary["precision_on_complete"] is summary["grouped_on_complete"]["quantity"]["accuracy"] is None


def test_global_assignment_and_all_ties_agree_with_exhaustive_search():
    rng = Random(42)
    for _ in range(120):
        rows, columns = rng.randrange(1, 5), rng.randrange(0, 5)
        edges = [[Edge(col, bool(rng.randrange(2)), rng.choice([8000, 9000]), rng.randrange(2))
                  for col in range(columns) if rng.randrange(2)] for _ in range(rows)]
        lookup = [{edge.column: edge for edge in row} for row in edges]

        def quality(combo):
            used = [lookup[row][col] for row, col in enumerate(combo) if col is not None]
            return len(used), sum(e.exact for e in used), sum(e.similarity for e in used), sum(e.agreement for e in used)

        feasible = [combo for combo in product(*[[None, *row] for row in lookup])
                    if len({c for c in combo if c is not None}) == sum(c is not None for c in combo)]
        best = max(map(quality, feasible))
        solutions = [combo for combo in feasible if quality(combo) == best]
        assigned, possibilities = optimal_matches(edges, columns)
        assert tuple(col if col < columns else None for col in assigned) in solutions
        assert possibilities == [set(combo[i] for combo in solutions) for i in range(rows)]



@pytest.mark.parametrize("reference_name,prediction_name", [
    ("Queso en polvo 150 g", "QUESO EN POLVO 150g"),
    ("Chorizo 2 × 120 g", "Chorizo 2x120g"),
    ("Agua 1,50 L", "Agua 1.5L"),
])
def test_packaging_typography_preserves_product_identity(reference_name, prediction_name):
    reference = receipt(item(reference_name, 1, "1.03"), item(reference_name, 1, "2.19"))
    prediction = PredictedReceipt(purchase_location=None, purchase_date=None,
                                  items=[item(prediction_name, 2, 3.22)])
    score = score_reference(reference, prediction, PARENTS, 88, True)
    assert score["matched"] == 1
    single = receipt(item(reference_name, 2, "3.22"))
    assert score_reference(single, prediction, PARENTS, 88, True)["fields"]["name"]["correct"] == 1
    assert score["grouped"]["quantity"]["correct"] == 1
    assert score["grouped"]["line_total"]["correct"] == 1


def test_unnamed_lines_can_match_the_same_decimal_in_a_stored_float_response():
    reference = receipt(item(None, None, "1.35", None))
    prediction = PredictedReceipt(purchase_location=None, purchase_date=None,
                                  items=[item(None, None, 1.35, None)])
    score = score_reference(reference, prediction, PARENTS, 88, False)
    assert score["matched"] == score["fields"]["line_total"]["correct"] == 1
    assert score["fields"]["name"]["unverifiable"] == 1
