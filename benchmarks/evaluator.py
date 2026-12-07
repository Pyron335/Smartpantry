"""Score detection, extracted fields, and taxonomy labels independently."""

from collections import Counter
from decimal import Decimal
import re
import unicodedata

from .contracts import Item, Receipt, digest
from .matching import Edge, name_similarity, optimal_matches

MISSING = "missing"
EXTRA = "extra"
UNASSIGNED = "unassigned"
EVALUATOR_VERSION = "2.0.0"


def normalize(text: str | None) -> str:
    """Normalize case, accents, and punctuation while retaining numbers and words."""
    text = ''.join(c for c in unicodedata.normalize("NFKD", (text or "").casefold()) if not unicodedata.combining(c))
    return ' '.join(re.findall(r"\w+", text))



def product_name(text: str | None) -> str:
    """Normalize typography around product quantities without erasing numeric variants."""
    folded = ''.join(c for c in unicodedata.normalize("NFKD", (text or "").casefold()) if not unicodedata.combining(c))
    folded = re.sub(r"(?<=\d)\s*[x×]\s*(?=\d)", " x ", folded)
    tokens = re.findall(r"\d+(?:[.,]\d+)?|[^\W\d_]+", folded)
    return " ".join(
        format(Decimal(token.replace(",", ".")).normalize(), "f") if token[0].isdecimal() else token
        for token in tokens
    )

def compare_fields(reference: Item, prediction: Item) -> dict[str, bool]:
    """Check every attribute separately, including units and the printed line total."""
    names = names_for(reference)
    expected_price = reference.unit_price
    unit_price = prediction.unit_price
    return {
        "name": product_name(prediction.normalized_name) in names,
        "quantity": prediction.quantity == reference.quantity,
        "weight_kg": number(prediction.weight_kg) == number(reference.weight_kg),
        "line_total": number(prediction.line_total) == number(reference.line_total),
        "unit_price": expected_price is None or number(unit_price) == number(expected_price),
        "measure": prediction.measure == reference.measure,
    }


def number(value: Decimal | float | None) -> Decimal | None:
    """Compare decimal amounts without introducing binary float tolerances."""
    return Decimal(str(value)) if value is not None else None


def names_for(item: Item) -> set[str]:
    return {name for value in (item.normalized_name, *item.aliases) if (name := product_name(value))}


def verified_fields(item: Item) -> dict[str, object]:
    """Treat null reference values as unavailable evidence."""
    values = {"name": names_for(item), "quantity": item.quantity, "weight_kg": number(item.weight_kg),
              "line_total": number(item.line_total), "unit_price": number(item.unit_price), "measure": item.measure}
    return {field: value for field, value in values.items() if value is not None and value != set()}


def line_assignments(expected: list[Item], observed: list[Item], threshold: float) -> tuple[dict, list[set]]:
    """Map original indices and report all outcomes compatible with an optimal assignment."""
    expected_order = sorted(range(len(expected)), key=lambda i: (canonical_item(expected[i]), str(expected[i].unit_price), sorted(names_for(expected[i]))))
    observed_order = sorted(range(len(observed)), key=lambda i: (canonical_item(observed[i]), str(observed[i].unit_price)))
    observed_names = [product_name(observed[i].normalized_name) for i in observed_order]
    edges = []
    for i in expected_order:
        reference = expected[i]
        names = names_for(reference)
        evidence = verified_fields(reference)
        row = []
        for j, index in enumerate(observed_order):
            item, name = observed[index], observed_names[j]
            if names and name:
                match = name_similarity(names, name, threshold)
            elif not names and not name and reference.line_total is not None and number(reference.line_total) == number(item.line_total):
                match = (False, 0)
            else:
                match = None
            if match is not None:
                fields = compare_fields(reference, item)
                agreement = sum(fields[key] for key in evidence if key in {"quantity", "weight_kg", "line_total", "unit_price"})
                row.append(Edge(j, *match, agreement))
        edges.append(row)

    chosen, options = optimal_matches(edges, len(observed))
    matches = {i: observed_order[col] for i, col in zip(expected_order, chosen) if col < len(observed)}
    possible = [set() for _ in expected]
    for i, alternatives in zip(expected_order, options):
        possible[i] = {observed_order[col] if col is not None else None for col in alternatives}
    return matches, possible


def match_lines(expected: list[Item], observed: list[Item], threshold: float) -> dict[int, int]:
    """Return one deterministic globally optimal line assignment."""
    matches, _ = line_assignments(expected, observed, threshold)
    return matches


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
