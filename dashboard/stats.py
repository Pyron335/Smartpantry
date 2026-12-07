"""Aggregate recorded benchmark observations, keeping evidence and denominators explicit."""

from collections import Counter, defaultdict
from itertools import combinations
from random import Random
from statistics import median

from benchmarks.analytics import distribution, milliseconds, throughput
from benchmarks.cost import MILLION, rate_for
from benchmarks.contracts import Pricing, digest
from benchmarks.evaluator import classification_summary, ratio

from dashboard.data import UNKNOWN

EXTRACTION_FIELDS = ("name", "quantity", "weight_kg", "unit_price", "line_total", "measure")
CLASS_FIELDS = ("category", "subcategory")
FIELD_LABELS = dict(name="Nombre", quantity="Cantidad", weight_kg="Peso", unit_price="Precio unitario",
                    line_total="Importe", measure="Unidad de medida", category="Categoría", subcategory="Subcategoría")
MISSING = "Sin producto"
UNASSIGNED = "Sin categoría"
STAGES = {"extraction": "Extracción", "classification": "Clasificación", "combined": "Combinada",
          "structured_classification": "Clasificación", "choice_classification": "Clasificación"}


def group_by(rows, *fields):
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row[field] for field in fields)
        groups[key[0] if len(key) == 1 else key].append(row)
    return groups


def prediction_items(row):
    return (row["prediction"] or {}).get("items", [])


def details(row):
    """Join evaluator assignments to their original reference and prediction indices."""
    ref = (row["reference"] or {}).get("items", [])
    pred = prediction_items(row)
    for line in (row["score"] or {}).get("lines", []):
        i, j = line["expected_index"], line["predicted_index"]
        yield line, ref[i] if i < len(ref) else {}, pred[j] if j is not None and j < len(pred) else None


def fully_extracted(line):
    checks = [line["fields"][key] for key in EXTRACTION_FIELDS if key in line["fields"]]
    return (line["predicted_index"] is not None and not line.get("can_be_unmatched") and
            True in checks and all(value in (True, "unverifiable") for value in checks))


def summarize_quality(rows):
    counts, checks, correct, unverifiable, ambiguous = (Counter() for _ in range(5))
    conditional_n, conditional_ok = Counter(), Counter()
    perfect, perfect_n = 0, 0
    for row in rows:
        score = row["score"]
        if score is None:
            continue
        counts["evaluated"] += 1
        if "counts" in score:
            counts.update(score["counts"])
            checks.update(score["field_checks"])
            correct.update(score["fields"])
            for field in CLASS_FIELDS:
                key = f"{field}_correct"
                checks[field] += score["counts"]["expected"]
                correct[field] += score["counts"].get(key, 0)
                conditional_n[field] += score["counts"].get("fully_extracted", 0)
                conditional_ok[field] += score["counts"].get(f"{key}_given_extraction", 0)
            counts["precision_predicted"] += score["counts"]["predicted"]
            counts["precision_expected"] += score["counts"]["expected"]
            counts["precision_matched"] += score["counts"]["matched"]
            perfect += int(score["perfect"])
            perfect_n += 1
            continue
        for key in ("expected", "predicted", "matched", "omitted", "invented", "unjudged_extra"):
            counts[key] += score.get(key) or 0
        if score["items_complete"]:
            counts["precision_predicted"] += score["predicted"]
            counts["precision_expected"] += score["expected"]
            counts["precision_matched"] += score["matched"]
        for field, info in score["fields"].items():
            checks[field] += info["checks"]
            correct[field] += info["correct"]
            unverifiable[field] += info["unverifiable"]
            ambiguous[field] += info["ambiguous"]
        for line in score["lines"]:
            if fully_extracted(line):
                for field in CLASS_FIELDS:
                    value = line["fields"][field]
                    if isinstance(value, bool):
                        conditional_n[field] += 1
                        conditional_ok[field] += value
        verifiable = score["perfect_on_verifiable_fields"]
        if verifiable is not None:
            perfect += verifiable
            perfect_n += 1
    joined = counts["precision_matched"]
    f1_den = counts["precision_expected"] + counts["precision_predicted"]
    return {
        "counts": counts, "precision": (joined, counts["precision_predicted"]),
        "recall": (counts["matched"], counts["expected"]), "f1": (2 * joined, f1_den),
        "perfect": (perfect, perfect_n),
        "fields": {field: (correct[field], checks[field]) for field in FIELD_LABELS},
        "conditional": {field: (conditional_ok[field], conditional_n[field]) for field in CLASS_FIELDS},
        "unverifiable": unverifiable, "ambiguous": ambiguous,
    }


def method(row):
    settings = row["mode"], row["concurrency"], row["source"], row["workload"]
    evaluation = row["evaluator"], row["evaluation"].get("evaluator_sha256"), (
        row["evaluation"].get("name_similarity", row["threshold"]) if row["score"] is not None else None)
    return settings + evaluation + (row["completeness"],)


def summary(rows, successful=True):
    """One row per experiment and profile. Quality KPIs use complete annotations if available."""
    output = []
    for label, group in group_by(rows, "series").items():
        first = group[0]
        latency = distribution(milliseconds(row["latency_ns"]) for row in group if not successful or row["status"] == "ok")
        complete = [row for row in group if row["completeness"] == "Completo"]
        quality_rows = complete or [row for row in group if row["completeness"] == UNKNOWN]
        quality = summarize_quality(quality_rows)
        f1_n, f1_d = quality["f1"]
        cat_n, cat_d = quality["fields"]["subcategory"]
        if first["workload"] == "Clasificación aislada":
            f1_n = f1_d = 0
        if first["workload"] == "Extracción aislada":
            cat_n = cat_d = 0
        costs = [row["usd"] for row in group if row["usd"] is not None]
        successes = sum(row["status"] == "ok" for row in group)
        output.append({key: first[key] for key in (
            "series", "strategy", "profile", "provider", "classification_provider", "extractor", "classifier",
            "independent_classifier", "experiment", "workload", "mode", "source", "concurrency")} | latency | {
            "latency_n": latency["samples"], "runs": len(group), "images": len({row["image_sha"] for row in group}),
            "rated_runs": len(costs), "cost": ratio(sum(costs), len(costs)), "cost_total": sum(costs) if costs else None,
            "extraction_f1": ratio(f1_n, f1_d), "f1_n": f1_n, "f1_d": f1_d,
            "categorization": ratio(cat_n, cat_d), "category_n": cat_n, "category_d": cat_d,
            "evaluated": quality["counts"]["evaluated"], "quality_scope": "Completo" if complete else UNKNOWN,
            "success": ratio(successes, len(group)), "successes": successes,
        })
    return output


def frontier(points, x, y):
    """Minimize x and maximize y while excluding strictly dominated points."""
    eligible = [row for row in points if row.get(x) is not None and row.get(y) is not None]
    return sorted([row for row in eligible if not any(
        other[x] <= row[x] and other[y] >= row[y] and (other[x] < row[x] or other[y] > row[y])
        for other in eligible)], key=lambda row: row[x])


def latency_records(rows, successful, unit):
    for row in rows:
        attempts = row["attempts"] if unit == "attempts" else [row]
        for attempt in attempts:
            if attempt["latency_ns"] is not None and (not successful or attempt["status"] == "ok"):
                yield {**{k: row[k] for k in ("series", "strategy", "provider", "ticket_id", "products", "image_kb",
                                              "resolution_mp", "input_tokens", "output_tokens", "image_sha")},
                       "date": attempt.get("started_ns"), "latency": milliseconds(attempt["latency_ns"]),
                       "attempt_id": attempt["id"]} | (
                           {"input_tokens": None, "output_tokens": None}
                           if attempt["id"] != row["id"] else {})


def stage_allocation(trace):
    """Allocate the full server interval without double-counting nested or overlapping spans."""
    end = trace.get("duration_ns")
    if end is None or end <= 0:
        return {}
    priority = {"provider": (4, "Red y API"), "json_validation": (3, "Validación"),
                "image_decode_validation": (3, "Validación"), "extraction": (2, "Extracción"),
                "classification": (2, "Clasificación"), "combined": (2, "Combinada")}
    intervals = [(max(0, span["start_ns"]), min(end, span["start_ns"] + span["duration_ns"]), priority[span["name"]])
                 for span in trace.get("spans", []) if span["name"] in priority
                 and span["start_ns"] < end and span["start_ns"] + span["duration_ns"] > 0]
    boundaries = sorted({0, end, *(value for interval in intervals for value in interval[:2])})
    times = Counter()
    for left, right in zip(boundaries, boundaries[1:]):
        _, name = max((label for start, finish, label in intervals if start <= left and finish >= right),
                      default=(0, "Backend"))
        times[name] += right - left
    return {name: milliseconds(value) for name, value in times.items()}


def bootstrap(clusters, statistic, samples=400):
    """Percentile bootstrap, sampling whole byte-identical image clusters with replacement."""
    if len(clusters) < 8:
        return None, None
    data = list(clusters)
    rng = Random(42)
    boot = sorted(statistic(rng.choices(data, k=len(data))) for _ in range(samples))
    return boot[int(samples * .025)], boot[int(samples * .975) - 1]


def cost_method(row):
    return digest(row["pricing"]) if row["pricing"] is not None else None


def image_sampling_key(row):
    reference = row["reference"]
    return digest(reference) if reference is not None else None


def paired(rows, baseline, metric, successful=True):
    """Compare image-level statistics on matching methods, reference content, and sample units."""
    grouped = group_by(rows, "series")
    pairs = []

    def eligible(group):
        if metric == "Coste estimado":
            return [r for r in group if r["usd"] is not None]
        if metric == "Latencia":
            return [r for r in group if r["latency_ns"] is not None and (not successful or r["status"] == "ok")]
        if metric == "F1 de extracción":
            return [r for r in group if r["score"] is not None and r["completeness"] == "Completo"
                    and r["workload"] != "Clasificación aislada"]
        return [r for r in group if r["score"] is not None and r["completeness"] == "Completo"
                and r["workload"] != "Extracción aislada"]

    def compare_key(row):
        common = row["image_sha"], row["source"], row["mode"], row["concurrency"], row["workload"]
        if metric == "Latencia":
            return common
        if metric == "Coste estimado":
            return common + (cost_method(row),)
        return common + method(row)[4:] + (image_sampling_key(row),)

    def estimate(group):
        if metric == "Latencia":
            return median(row["latency_ns"] for row in group)
        if metric == "Coste estimado":
            return median(row["usd"] for row in group)
        q = summarize_quality(group)
        pair = q["f1"] if metric == "F1 de extracción" else q["fields"]["subcategory"]
        return ratio(*pair)

    def index(group):
        values = group_by([row | {"pair": compare_key(row)} for row in eligible(group)], "pair")
        return {key: estimate(items) for key, items in values.items()}

    anchor = index(grouped.get(baseline, []))
    for label, group in grouped.items():
        if label == baseline:
            continue
        targets = index(group)
        improvements = []
        for key in sorted(anchor.keys() & targets.keys(), key=str):
            a, b = anchor[key], targets[key]
            if a is not None and b is not None:
                if metric in {"Latencia", "Coste estimado"}:
                    if a:
                        improvements.append(100 * (a - b) / a)
                else:
                    improvements.append(100 * (b - a))
        if improvements:
            low, high = bootstrap(improvements, median)
            pairs.append({"series": label, "provider": group[0]["provider"], "strategy": group[0]["strategy"],
                          "improvement": median(improvements), "images": len(improvements), "low": low, "high": high})
    return pairs


def cluster_intervals(rows, successful):
    """Bootstrap P50/F1/subcategory accuracy by resampling images including their repetitions."""
    for series, group in group_by(rows, "series").items():
        for label, metric in (("P50 (ms)", "latency"), ("F1 completo", "f1"), ("Subcategoría completa", "category")):
            clusters = []
            for items in group_by(group, "image_sha").values():
                if metric == "latency":
                    values = [milliseconds(r["latency_ns"]) for r in items if r["latency_ns"] is not None
                              and (not successful or r["status"] == "ok")]
                    if values:
                        clusters.append(values)
                else:
                    q = summarize_quality([r for r in items if r["completeness"] == "Completo"])
                    numerator, denominator = q["f1"] if metric == "f1" else q["fields"]["subcategory"]
                    if denominator:
                        clusters.append((numerator, denominator))
            if metric == "latency":
                def statistic(samples):
                    return distribution(value for cluster in samples for value in cluster)["p50"]
            else:
                def statistic(samples):
                    return sum(n for n, _ in samples) / sum(d for _, d in samples)
            low, high = bootstrap(clusters, statistic)
            if clusters:
                yield {"Configuración": series, "Métrica": label, "Imágenes": len(clusters),
                       "Valor": statistic(clusters), "IC 95 % inferior": low, "IC 95 % superior": high}


def category_observations(rows, level):
    pairs, labels = Counter(), {}
    for row in rows:
        score = row["score"]
        if score is None:
            continue
        catalog = row["catalog"]
        labels.update({str(cat["id"]): cat["name"] for cat in catalog} if level == "category" else
                      {str(sub["id"]): sub["name"] for cat in catalog for sub in cat["subcategories"]})
        if "counts" in score:
            pairs.update(tuple(pair) for pair in score[f"{level}_pairs"])
            continue
        parents = {leaf["id"]: cat["id"] for cat in catalog for leaf in cat["subcategories"]}
        def key(item):
            if item is None:
                return MISSING
            leaf = item.get("subcategory_id")
            value = parents.get(leaf) if level == "category" else leaf
            return str(value) if value is not None else UNASSIGNED
        predicted = prediction_items(row)
        for line, expected, actual in details(row):
            if not isinstance(line["fields"].get(level), bool):
                continue
            possible = {key(actual), *(key(predicted[j]) for j in line["other_optimal_indices"])}
            if line["can_be_unmatched"]:
                possible.add(MISSING)
            if len(possible) == 1:
                pairs[key(expected), possible.pop()] += 1
        if score["items_complete"]:
            used = {line["predicted_index"] for line in score["lines"]}
            alternatives = {j for line in score["lines"] for j in line["other_optimal_indices"]}
            for j, item in enumerate(predicted):
                if j not in used and j not in alternatives:
                    pairs["Sin referencia", key(item)] += 1
    per_label = classification_summary(pairs, set(labels))["labels"]
    return pairs, labels, per_label


def consistency(rows, between_models=False):
    """Exact fingerprint agreement, stratified by image and experimental cohort."""
    eligible = [r for r in rows if r["prediction_sha256"]]
    keys = ("image_sha", "experiment", "repetition") if between_models else ("image_sha", "series")
    out = defaultdict(Counter)
    image_counts = defaultdict(set)
    for group in group_by(eligible, *keys).values():
        for left, right in combinations(group, 2):
            different = left["series"] != right["series"]
            if different != between_models:
                continue
            if between_models and (left["extractor"], left["classifier"]) == (right["extractor"], right["classifier"]):
                continue
            key = " ↔ ".join(sorted([left["series"], right["series"]])) if different else left["series"]
            out[key]["matching"] += left["prediction_sha256"] == right["prediction_sha256"]
            out[key]["pairs"] += 1
            image_counts[key].add(left["image_sha"])
    return [{"series": key, **values, "images": len(image_counts[key]),
             "rate": ratio(values["matching"], values["pairs"])} for key, values in out.items()]


def cost_components(call, rate_card):
    """Reconstruct the ledger components only when the original pricing and usage reconcile."""
    if rate_card is None or call["usd"] is None:
        return None
    rate = rate_for(rate_card, call["model"], call["provider"])
    if rate is None:
        return None
    cached = call["cached_tokens"] if rate.cached_input is not None else 0
    input_count = call["input_tokens"]
    output_count = call["output_tokens"]
    reasoning_count = call["reasoning_tokens"]
    if (input_count is None or cached is None or not 0 <= cached <= input_count
            or (rate.output and output_count is None) or (rate.reasoning and reasoning_count is None)):
        return None
    components = {"Entrada": (input_count - cached) * rate.input, "Caché": cached * (rate.cached_input or 0),
                  "Salida": (output_count or 0) * rate.output, "Razonamiento": (reasoning_count or 0) * rate.reasoning}
    amounts = {key: float(value / MILLION) for key, value in components.items()}
    return amounts if abs(sum(amounts.values()) - call["usd"]) < 1e-10 else None


def price_card(plan):
    return Pricing.model_validate(plan) if plan is not None else None


def economic_efficiency(rows):
    priced = [row for row in rows if row["usd"] is not None]
    predictions = sum(len(prediction_items(row)) for row in priced)
    evaluated = [row for row in priced if row["score"] is not None and row["completeness"] == "Completo"]
    both = 0
    for row in evaluated:
        if "counts" in row["score"]:
            both += row["score"]["counts"].get("global_correct", 0)
        else:
            both += sum(fully_extracted(line) and line["fields"]["subcategory"] is True
                        for line in row["score"]["lines"])
    quality = summarize_quality(evaluated)
    perfect, _ = quality["perfect"]
    spend = sum(row["usd"] for row in priced)
    evaluated_spend = sum(row["usd"] for row in evaluated)
    return {"runs": len(rows), "priced": len(priced), "evaluated_priced": len(evaluated),
            "extracted": predictions, "extracted_and_classified": both, "perfect": perfect,
            "USD / producto extraído": ratio(spend, predictions),
            "USD / producto correcto": ratio(evaluated_spend, both),
            "USD / ticket perfecto": ratio(evaluated_spend, perfect)}


def observed_throughput(rows, full_cohort):
    """Use only fully selected concurrency batches; never time gaps between batches."""
    selected = {row["run_id"] for row in rows}
    all_batches = defaultdict(set)
    for row in full_cohort:
        for attempt in row["attempts"]:
            all_batches[attempt["batch"]].add(row["run_id"])
    attempts = [attempt for row in rows for attempt in row["attempts"] if all_batches[attempt["batch"]] <= selected]
    return throughput(attempts) | {"attempts": len(attempts)}
