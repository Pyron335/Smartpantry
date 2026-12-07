"""Score detection, extracted fields, and taxonomy labels independently."""

from collections import Counter
from decimal import Decimal
import re
import unicodedata

from rapidfuzz import fuzz

from .contracts import Item, Receipt, digest

MISSING = "missing"
EXTRA = "extra"
UNASSIGNED = "unassigned"


def normalize(text: str | None) -> str:
    """Normalize case, accents, and punctuation while retaining numbers and words."""
    text = ''.join(c for c in unicodedata.normalize("NFKD", (text or "").casefold()) if not unicodedata.combining(c))
    return ' '.join(re.findall(r"\w+", text))


def compare_fields(reference: Item, prediction: Item) -> dict[str, bool]:
    """Check every attribute separately, including units and the printed line total."""
    names = {normalize(reference.normalized_name), *(normalize(alias) for alias in reference.aliases)}
    expected_price = reference.unit_price
    unit_price = prediction.unit_price
    return {
        "name": normalize(prediction.normalized_name) in names,
        "quantity": prediction.quantity == reference.quantity,
        "weight_kg": number(prediction.weight_kg) == number(reference.weight_kg),
        "line_total": number(prediction.line_total) == number(reference.line_total),
        "unit_price": expected_price is None or number(unit_price) == number(expected_price),
        "measure": prediction.measure == reference.measure,
    }


def number(value: Decimal | float | None) -> Decimal | None:
    """Compare decimal amounts without introducing binary float tolerances."""
    return Decimal(str(value)) if value is not None else None


def candidates(expected: Item, observed: list[Item], threshold: float) -> list[int]:
    """Rank candidate names, breaking ties by measured fields on duplicate lines."""
    names = [normalize(name) for name in (expected.normalized_name, *expected.aliases)]
    ranked = []
    for index, item in enumerate(observed):
        name = normalize(item.normalized_name)
        fields = compare_fields(expected, item)
        if not name or not any(names):
            if not name and not any(names) and fields["line_total"] and item.line_total is not None:
                ranked.append((100.0, sum(fields.values()), index))
            continue
        similarity = max(max(fuzz.ratio(ref, name), fuzz.token_sort_ratio(ref, name)) for ref in names if ref)
        if similarity >= threshold:
            ranked.append((similarity, sum(fields.values()), index))
    return [index for _, _, index in sorted(ranked, key=lambda row: (-row[0], -row[1], row[2]))]


def match_lines(expected: list[Item], observed: list[Item], threshold: float) -> dict[int, int]:
    """Find one-to-one name matches, augmenting paths to avoid losing viable lines."""
    edges = [candidates(item, observed, threshold) for item in expected]
    owners: dict[int, int] = {}

    def assign(row: int, seen: set[int]) -> bool:
        available = [column for column in edges[row] if column not in seen]
        for column in available:
            if column not in owners:
                owners[column] = row
                return True
        for column in available:
            seen.add(column)
            if assign(owners[column], seen):
                owners[column] = row
                return True
        return False

    for row in sorted(range(len(edges)), key=lambda index: (len(edges[index]), index)):
        assign(row, set())
    return {row: column for column, row in owners.items()}


def evaluate(reference: Receipt, prediction: Receipt | None, parents: dict[int, int], threshold: float,
             incomplete: bool = False) -> dict:
    """Return per-ticket counts, matched attributes, and confusion observations."""
    actual = prediction.items if prediction is not None else []
    matches = match_lines(reference.items, actual, threshold)
    counts = Counter(expected=len(reference.items), predicted=len(actual), matched=len(matches),
                     omitted=len(reference.items) - len(matches), invented=len(actual) - len(matches))
    fields = Counter()
    checks = Counter()
    details = []
    category_pairs, subcategory_pairs = [], []
    for i, expected in enumerate(reference.items):
        j = matches.get(i)
        result = actual[j] if j is not None else None
        attributes = compare_fields(expected, result) if result is not None else {}
        for field in ("name", "quantity", "weight_kg", "line_total", "measure", "unit_price"):
            if field == "unit_price" and expected.unit_price is None:
                continue
            checks[field] += 1
            fields[field] += int(attributes.get(field, False))
        label = expected.subcategory_id
        observed = result.subcategory_id if result is not None else None
        predicted_leaf = MISSING if result is None or (incomplete and observed is None) else label_key(observed)
        expected_leaf = label_key(label)
        expected_category = label_key(parents.get(label))
        predicted_category = predicted_leaf if predicted_leaf == MISSING else label_key(parents.get(observed))
        category_pairs.append([expected_category, predicted_category])
        subcategory_pairs.append([expected_leaf, predicted_leaf])
        extracted = bool(attributes) and all(attributes.values())
        if extracted:
            counts["fully_extracted"] += 1
            counts["category_correct_given_extraction"] += int(expected_category == predicted_category)
            counts["subcategory_correct_given_extraction"] += int(expected_leaf == predicted_leaf)
            counts["global_correct"] += int(expected_leaf == predicted_leaf)
        counts["category_correct"] += int(expected_category == predicted_category)
        counts["subcategory_correct"] += int(expected_leaf == predicted_leaf)
        details.append({"expected_index": i, "predicted_index": j, "fields": attributes,
                        "expected_category": expected_category, "predicted_category": predicted_category,
                        "expected_subcategory": expected_leaf, "predicted_subcategory": predicted_leaf})
    for j in sorted(set(range(len(actual))) - set(matches.values())):
        observed = actual[j].subcategory_id
        category_pairs.append([EXTRA, label_key(parents.get(observed))])
        subcategory_pairs.append([EXTRA, label_key(observed)])
    header = dict(date=False, supermarket=False)
    if prediction is not None:
        header = {"date": prediction.purchase_date == reference.purchase_date,
                  "supermarket": normalize(prediction.purchase_location) == normalize(reference.purchase_location)}
    perfect = (all(header.values()) and not incomplete and not counts["invented"]
               and counts["global_correct"] == counts["expected"])
    return {"counts": dict(counts), "fields": dict(fields), "field_checks": dict(checks), "header": header,
            "perfect": perfect, "category_pairs": category_pairs, "subcategory_pairs": subcategory_pairs,
            "lines": details}


def label_key(value: int | None) -> str:
    """Represent abstentions in confusion matrices as a distinct label."""
    return str(value) if value is not None else UNASSIGNED


def ratio(numerator: int | float, denominator: int | float) -> float | None:
    """Keep empty denominators unavailable."""
    return numerator / denominator if denominator else None


def classification_summary(pairs: Counter, known: set[str]) -> dict:
    """Compute category metrics across the observed catalog labels and confusion pairs."""
    predicted = {label for _, label in pairs if label in known}
    labels = sorted({label for pair in pairs for label in pair if label in known})
    per_label = {}
    for label in labels:
        tp = pairs[label, label]
        fp = sum(n for (actual, assigned), n in pairs.items() if assigned == label and actual != label)
        fn = sum(n for (actual, assigned), n in pairs.items() if actual == label and assigned != label)
        per_label[label] = {"tp": tp, "fp": fp, "fn": fn, "precision": ratio(tp, tp + fp),
                            "recall": ratio(tp, tp + fn), "f1": ratio(2 * tp, 2 * tp + fp + fn)}
    totals = {key: sum(stats[key] for stats in per_label.values()) for key in ("tp", "fp", "fn")}
    return {
        "macro_f1": ratio(sum(stats["f1"] for stats in per_label.values()), len(per_label)),
        "micro_f1": ratio(2 * totals["tp"], 2 * totals["tp"] + totals["fp"] + totals["fn"]),
        "coverage": ratio(len(predicted), len(known)) if pairs else None, "labels": per_label,
        "confusion": [{"actual": a, "predicted": b, "count": n} for (a, b), n in pairs.items()],
    }


def prediction_fingerprint(receipt: Receipt | None) -> str | None:
    """Measure repeat agreement on structured values without database IDs or display fields."""
    if receipt is None:
        return None
    return digest([receipt.purchase_date, normalize(receipt.purchase_location), sorted([
        canonical_item(item) for item in receipt.items
    ])])


def canonical_item(item: Item) -> tuple[str, ...]:
    """Return sortable normalized item attributes for the consistency metric."""
    return (normalize(item.normalized_name), str(item.quantity), str(number(item.weight_kg)),
            str(number(item.line_total)), str(item.subcategory_id))
