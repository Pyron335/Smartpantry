"""Score versioned reference annotations without changing historical metrics."""

from collections import Counter, defaultdict

from .contracts import Item, Receipt
from .evaluator import compare_fields, line_assignments, names_for, normalize, number, product_name, ratio, verified_fields


LINE_FIELDS = ("name", "quantity", "weight_kg", "line_total", "unit_price", "measure", "category", "subcategory")
GROUP_FIELDS = ("quantity", "weight_kg", "line_total")


def product_groups(items: list[Item], aliases: dict[str, set[str]]) -> dict[str, list[Item]]:
    groups = defaultdict(list)
    for item in items:
        name = product_name(item.normalized_name)
        if name:
            accepted = aliases.get(name, set())
            groups[next(iter(accepted)) if len(accepted) == 1 else name].append(item)
    return groups


def group_total(items: list[Item], field: str):
    values = [getattr(item, field) for item in items]
    if not values or None in values:
        return None
    return sum(values) if field == "quantity" else sum(number(value) for value in values)


def grouped_scores(reference: list[Item], prediction: list[Item]) -> dict[str, dict[str, int]]:
    """Compare same-product totals separately from physical line detection."""
    aliases = defaultdict(set)
    for item in reference:
        name = product_name(item.normalized_name)
        if name:
            for alias in names_for(item):
                aliases[alias].add(name)
    expected = product_groups(reference, {})
    observed = product_groups(prediction, aliases)
    scores = {}
    for field in GROUP_FIELDS:
        totals = [(name, group_total(items, field)) for name, items in expected.items()]
        verified = [(name, value) for name, value in totals if value is not None]
        scores[field] = {
            "checks": len(verified),
            "correct": sum(value == group_total(observed.get(name, []), field) for name, value in verified),
            "unverifiable": len(totals) - len(verified),
        }
    return scores


def score_reference(reference: Receipt, prediction: Receipt | None, parents: dict[int, int],
                    threshold: float, items_complete: bool, incomplete: bool = False) -> dict:
    """Score only verified reference values and report ambiguity explicitly."""
    observed = prediction.items if prediction is not None else []
    matches, options = line_assignments(reference.items, observed, threshold)
    checks = Counter()
    correct = Counter()
    unverifiable = Counter()
    ambiguous = Counter()
    lines = []
    for i, expected in enumerate(reference.items):
        evidence = verified_fields(expected)
        if expected.subcategory_id is not None:
            evidence.update(category=parents[expected.subcategory_id], subcategory=expected.subcategory_id)
        alternatives = []
        for j in options[i]:
            item = observed[j] if j is not None else None
            if item is None:
                alternatives.append({})
            else:
                alternatives.append(compare_fields(expected, item) | {
                    "category": parents.get(item.subcategory_id) == evidence.get("category"),
                    "subcategory": item.subcategory_id == evidence.get("subcategory"),
                })
        line = {"expected_index": i, "predicted_index": matches.get(i),
                "other_optimal_indices": sorted(j for j in options[i] if j is not None and j != matches.get(i)),
                "can_be_unmatched": None in options[i], "fields": {}}
        for field in LINE_FIELDS:
            if field not in evidence:
                unverifiable[field] += 1
                line["fields"][field] = "unverifiable"
                continue
            outcomes = {candidate.get(field, False) for candidate in alternatives}
            if len(outcomes) > 1:
                ambiguous[field] += 1
                line["fields"][field] = "ambiguous"
                continue
            checks[field] += 1
            right = outcomes == {True}
            correct[field] += right
            line["fields"][field] = right
        lines.append(line)
    header = {
        "date": (None if reference.purchase_date is None else
                 prediction is not None and prediction.purchase_date == reference.purchase_date),
        "supermarket": (None if not normalize(reference.purchase_location) else
                        prediction is not None and
                        normalize(prediction.purchase_location) == normalize(reference.purchase_location)),
    }
    extras = len(observed) - len(matches)
    perfect = None
    if items_complete:
        perfect = (prediction is not None and not incomplete and not extras and len(matches) == len(reference.items)
                   and not sum(ambiguous.values()) and all(correct[field] == checks[field] for field in LINE_FIELDS)
                   and False not in header.values())
    return {
        "items_complete": items_complete,
        "expected": len(reference.items),
        "predicted": len(observed),
        "matched": len(matches),
        "omitted": len(reference.items) - len(matches),
        "invented": extras if items_complete else None,
        "unjudged_extra": None if items_complete else extras,
        "fields": {field: {"checks": checks[field], "correct": correct[field], "unverifiable": unverifiable[field],
                           "ambiguous": ambiguous[field]} for field in LINE_FIELDS},
        "grouped": grouped_scores(reference.items, observed) if items_complete else None,
        "header": header,
        "perfect_on_verifiable_fields": perfect,
        "lines": lines,
    }


def summarize_scores(scores: list[dict]) -> dict:
    """Aggregate complete and partial strata with denominators for each metric."""
    expected = sum(s["expected"] for s in scores)
    complete = [s for s in scores if s["items_complete"]]
    matched = sum(s["matched"] for s in scores)
    complete_expected = sum(s["expected"] for s in complete)
    complete_matched = sum(s["matched"] for s in complete)
    complete_predicted = sum(s["predicted"] for s in complete)

    def totals(rows: list[dict], section: str, keys: tuple[str, ...]) -> dict:
        result = {}
        for key in keys:
            counter = Counter(checks=0, correct=0, unverifiable=0)
            if section == "fields":
                counter["ambiguous"] = 0
            for row in rows:
                counter.update(row[section][key])
            result[key] = dict(counter) | {"accuracy": ratio(counter["correct"], counter["checks"])}
        return result

    header = {}
    for field in ("date", "supermarket"):
        values = [score["header"][field] for score in scores]
        checks = sum(value is not None for value in values)
        correct = sum(value is True for value in values)
        header[field] = {"correct": correct, "checks": checks, "unverifiable": len(scores) - checks,
                         "accuracy": ratio(correct, checks)}

    return {
        "tickets": len(scores),
        "expected": expected,
        "matched": matched,
        "omitted": expected - matched,
        "invented_on_complete": sum(s["invented"] for s in complete),
        "unjudged_extra_on_partial": sum(s["unjudged_extra"] or 0 for s in scores),
        "recall": ratio(matched, expected),
        "precision_on_complete": ratio(complete_matched, complete_predicted),
        "f1_on_complete": ratio(2 * complete_matched, complete_expected + complete_predicted),
        "header": header,
        "fields": totals(scores, "fields", LINE_FIELDS),
        "grouped_on_complete": totals(complete, "grouped", GROUP_FIELDS),
        "perfect_on_verifiable_fields": {"correct": sum(s["perfect_on_verifiable_fields"] for s in complete),
                                         "checks": len(complete)},
    }
