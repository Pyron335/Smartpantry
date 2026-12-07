"""Read benchmark and independent evaluation snapshots without mutating SQLite."""

from collections import defaultdict
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from benchmarks.contracts import digest
from benchmarks.dataset import contained
from benchmarks.store import Store

ROOT = Path(__file__).resolve().parents[1]
STRATEGIES = {
    "combined": "Single Call", "split_structured": "Two Calls", "split_choice": "Closed Choice",
    "flash-single": "Single Call", "flash-two-calls": "Two Calls", "flash-decision": "Closed Choice",
}
UNKNOWN = "Sin registrar"
WORKLOADS = {
    "end_to_end": "End-to-end", "extraction": "Extracción aislada",
    "classification": "Clasificación aislada", "isolated_extraction": "Extracción aislada",
    "isolated_classification": "Clasificación aislada",
}
TOKENS = ("input_tokens", "output_tokens", "reasoning_tokens", "cached_tokens")


def decode(value, default=None):
    if not value:
        return default
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return default


def connect(path):
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
    db.row_factory = sqlite3.Row
    return db


class Snapshot(Store):
    """Reuse the existing benchmark queries on a consistent, read-only snapshot."""

    def __init__(self, path):
        self.db = connect(path)
        self.db.execute("BEGIN")


def locations(configured):
    current = ROOT / "storage"
    historic = ROOT.parent / "benchmarking" / "storage"
    recent = sorted({*current.glob("seven-fotos-*/benchmark-*.sqlite3"), *current.glob("benchmark-*.sqlite3")},
                    key=lambda path: path.stat().st_mtime_ns, reverse=True)
    databases = [*recent, Path(configured), historic / "benchmark.sqlite3"]
    replays = sorted({*current.rglob("evaluation.sqlite3"), *historic.glob("reevaluations/*/evaluation.sqlite3")})
    return list(dict.fromkeys(path.resolve() for path in databases if path.is_file())), replays


def fingerprints(path):
    result = []
    for item in (Path(path), Path(str(path) + "-wal"), Path(path).with_name("ground_truth.json")):
        try:
            stat = item.stat()
            result.append((stat.st_mtime_ns, stat.st_size))
        except FileNotFoundError:
            result.append(None)
    return tuple(result)


def read_replay(path):
    with closing(connect(path)) as db:
        db.execute("BEGIN")
        meta = db.execute("SELECT * FROM evaluation").fetchone()
        if meta is None:
            raise ValueError("Evaluación vacía")
        provenance = json.loads(meta["provenance_json"])
        raw = Path(path).with_name("ground_truth.json").read_bytes()
        if provenance["ground_truth_version"] != "sha256:" + sha256(raw).hexdigest():
            raise ValueError("SHA-256 del ground truth incorrecto")
        refs = {ref["image_sha256"]: ref for ref in json.loads(raw)["receipts"]}
        scores = {row["run_id"]: dict(row) for row in db.execute("SELECT * FROM scores")}
        return dict(meta) | {"provenance": provenance, "references": refs, "scores": scores, "path": str(path)}


def read_database(path):
    with Snapshot(path) as db:
        rows, resources, experiments = [], [], {}
        entries = {row["id"]: row for row in db.rows("SELECT id,reference_sha256 FROM tickets")}
        ticket_by_run = {row["id"]: entries[row["ticket"]] for row in db.rows("SELECT id,ticket FROM runs")}
        for exp in db.rows("SELECT * FROM experiments ORDER BY created_at DESC"):
            key = f"{exp['id']} · {Path(path).parent.name}/{Path(path).name} · {digest(str(path))[:6]}"
            plan = json.loads(exp["plan_json"])
            experiments[key] = exp | {"plan": plan, "path": str(path)}
            attempts, calls = defaultdict(list), defaultdict(list)
            for attempt in db.all_attempts(exp["id"]):
                attempts[attempt["run_id"]].append(attempt)
            for call in db.provider_calls(exp["id"]):
                calls[call["run_id"]].append(call)
            resources.extend(record | {"experiment": key} for record in
                             db.rows("SELECT * FROM resources WHERE experiment=?", (exp["id"],)))
            results = db.result_rows(exp["id"])
            source_fields = [{"run_id": row["run_id"], "ticket_id": row["ticket_id"],
                              "metadata_json": row["ticket_json"], "architecture": row["architecture"],
                              "commit_sha": row["commit_sha"], "catalog_json": row["catalog_json"],
                              "attempt_id": row["id"], "response": row["response"], "status": row["status"],
                              "http_schema_valid": row["http_schema_valid"], "original_metrics": row["metrics_json"]}
                             for row in results]
            experiments[key]["attempts_sha256"] = digest(source_fields)
            traced = {row["attempt"]: row["trace_json"] for row in db.rows(
                "SELECT tr.attempt,tr.trace_json FROM traces tr JOIN attempts a ON a.id=tr.attempt "
                "JOIN runs r ON r.id=a.run_id WHERE r.experiment=?", (exp["id"],))}
            for values in attempts.values():
                for attempt in values:
                    attempt["trace"] = decode(traced.get(attempt["id"]), {})
            catalogs = {}
            for result in results:
                version_id = result["version_id"]
                if version_id not in catalogs:
                    catalogs[version_id] = json.loads(result["catalog_json"])
                run = result["run_id"]
                rows.append(project(result, key, experiments[key], attempts[run], calls[run], traced,
                                    ticket_by_run[run]["reference_sha256"], catalogs[version_id]))
        return rows, experiments, resources


def project(row, experiment, exp, attempts, calls, traced, reference_hash, catalog):
    settings = exp["plan"]["settings"]
    entry, version = json.loads(row["ticket_json"]), json.loads(row["version_json"])
    profile = version.get("profile") or {}
    configured_provider = version.get("provider")
    provider = "google" if configured_provider == "gemini" else configured_provider or UNKNOWN
    models = version.get("models") or {}
    strategy_key = profile.get("strategy") or version.get("variant") or row["architecture"]
    strategy = STRATEGIES.get(strategy_key, strategy_key)
    image = profile.get("image") or {"provider": provider, "model": models.get("image", UNKNOWN)}
    split = profile.get("classification") or (
        {"provider": provider, "model": models["classification"]} if models.get("classification") else None)
    classifier = image if strategy == "Single Call" else split
    classifier = classifier or {"provider": UNKNOWN, "model": UNKNOWN}
    response = decode(row["response"], {})
    prediction = response.get("extraction") if isinstance(response, dict) and row["http_schema_valid"] else None
    if row["status"] not in {"ok", "partial"}:
        prediction = None
    priced = [call["usd"] for call in calls]
    usd = sum(priced) if attempts and all(a["id"] in traced for a in attempts) and None not in priced else None
    final_calls = [call for call in calls if call["attempt"] == row["id"]]
    prompt = version.get("prompt_sha256")
    prompts = tuple(sorted({c["prompt_sha256"] for c in final_calls if c["prompt_sha256"]}))
    name = f"{row['architecture']} · {row['version_id'][:7]} · {digest(experiment)[:6]}"
    date = datetime.fromtimestamp(row["started_ns"] / 1e9, tz=timezone.utc) if row["started_ns"] is not None else None
    return row | {
        "entry": entry, "image_sha": entry["sha256"], "version": version, "strategy": strategy,
        "extractor": f"{image['provider']}/{image['model']}",
        "classifier": f"{classifier['provider']}/{classifier['model']}",
        "provider": image["provider"], "classification_provider": classifier["provider"],
        "independent_classifier": split is not None, "profile": row["architecture"], "series": name,
        "experiment": experiment, "date": date, "dataset": settings.get("manifest"),
        "dataset_version": exp["dataset_version"], "mode": settings.get("mode"),
        "workload": WORKLOADS.get(settings.get("workload", "end_to_end"), UNKNOWN),
        "concurrency": settings.get("concurrency"), "source": settings.get("source"),
        "threshold": settings.get("name_similarity"), "pricing": exp["plan"].get("pricing"),
        "prompt": prompt or UNKNOWN, "stage_prompts": prompts, "reference_hash": reference_hash,
        "supermarket": entry.get("supermarket") or UNKNOWN, "products": entry.get("product_count"),
        "difficulty": entry.get("difficulty") or UNKNOWN,
        "resolution_mp": entry["width"] * entry["height"] / 1e6, "image_kb": entry["size_bytes"] / 1000,
        "response_data": response, "prediction": prediction, "catalog": catalog,
        "trace": decode(row["trace_json"], {}), "attempts": attempts, "calls": calls, "final_calls": final_calls,
        "usd": usd,
        **{token: sum(call[token] for call in final_calls)
           if final_calls and all(call[token] is not None for call in final_calls) else None for token in TOKENS},
    }


def applicable(exp, replay):
    p = replay["provenance"]
    return (p["source_experiment"] == exp["id"] and p["source_plan_sha256"] == exp["plan_sha256"]
            and p["source_attempts_sha256"] == exp["attempts_sha256"])


def annotate(row, replay=None):
    ref = decode(row["ground_truth_json"])
    score = decode(row["metrics_json"])
    provenance = {}
    method = "Original · versión sin registrar" if score is not None else UNKNOWN
    review = "Revisado" if row["entry"].get("reviewed") else "Pendiente"
    gt = row["dataset_version"] if ref is not None else UNKNOWN
    if replay:
        record = replay["scores"].get(row["run_id"])
        if record and (record["attempt_id"], record["image_sha256"], record["ticket_id"],
                       record["architecture"], record["source_status"]) == (
                            row["id"], row["image_sha"], row["ticket_id"], row["architecture"], row["status"]):
            ref = replay["references"][row["image_sha"]]
            score = json.loads(record["score_json"])
            provenance = replay["provenance"]
            method = provenance["evaluator_version"]
            gt = provenance["ground_truth_version"]
            review = "Revisado" if provenance["ground_truth_review_status"] == "verified" else "Provisional"
    complete = score.get("items_complete") if score is not None else (ref or {}).get("items_complete")
    caption = {True: "Completo", False: "Parcial"}.get(complete, UNKNOWN)
    return row | {
        "reference": ref, "score": score, "evaluator": method, "ground_truth": gt, "review": review,
        "evaluation": provenance, "evaluation_id": replay["id"] if provenance else None,
        "completeness": caption, "supermarket": (ref or {}).get("purchase_location") or row["supermarket"],
        "products": len(ref["items"]) if ref is not None else row["products"],
    }


def image_bytes(row):
    """Return original bytes only when they still match the recorded SHA-256."""
    if not row["dataset"]:
        raise ValueError("Ruta del manifiesto sin registrar")
    manifest = Path(row["dataset"])
    if not manifest.is_absolute():
        manifest = ROOT / manifest
    path = contained(manifest.parent, Path(row["entry"]["image"]))
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != row["image_sha"]:
        raise ValueError("La imagen cambió desde el benchmark")
    return raw
