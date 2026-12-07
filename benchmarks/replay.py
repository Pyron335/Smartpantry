"""Replay stored terminal responses against an independent ground-truth version."""

import argparse
from contextlib import closing
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from importlib.metadata import version
from pathlib import Path
from platform import python_version
import sqlite3
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from .contracts import Digest, Receipt, UploadResponse, canonical, digest
from .evaluator import EVALUATOR_VERSION
from .reference_scores import score_reference, summarize_scores


class ReferenceReceipt(Receipt):
    image_sha256: Digest
    items_complete: bool = Field(strict=True)


class GroundTruth(BaseModel):
    schema_version: Literal[1]
    receipts: list[ReferenceReceipt] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_images(self):
        if len({receipt.image_sha256 for receipt in self.receipts}) != len(self.receipts):
            raise ValueError("Ground truth contains duplicate image hashes.")
        return self


def source_rows(path: Path, experiment: str) -> tuple[dict, list[dict]]:
    """Read one consistent snapshot through a connection that cannot write to SQLite."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        baseline = db.execute("SELECT id,status,plan_json,plan_sha256 FROM experiments WHERE id=?", (experiment,)).fetchone()
        if baseline is None or baseline["status"] != "complete":
            raise ValueError("The baseline experiment must exist and be complete.")
        rows = [dict(row) for row in db.execute("""
            SELECT r.id AS run_id, t.ticket_id, t.metadata_json, v.architecture, v.commit_sha, v.catalog_json,
                   a.id AS attempt_id, a.response, a.status, a.http_schema_valid,
                   e.metrics_json AS original_metrics
            FROM runs r JOIN tickets t ON t.id=r.ticket JOIN versions v ON v.id=r.version_id
            JOIN attempts a ON a.run_id=r.id AND a.number=(
                SELECT MAX(previous.number) FROM attempts previous WHERE previous.run_id=r.id)
            LEFT JOIN evaluations e ON e.run_id=r.id
            WHERE r.experiment=? AND r.state='complete' ORDER BY r.position
        """, (experiment,))]
        scheduled = db.execute("SELECT count(*) FROM runs WHERE experiment=?", (experiment,)).fetchone()[0]
        if len(rows) != scheduled or not rows:
            raise ValueError("The baseline does not have one terminal attempt for every run.")
        return dict(baseline), rows


def replay(database: Path, experiment: str, ground_truth: Path, output: Path, review_status: str) -> dict:
    """Save a fresh SQLite evaluation, report and exact reference snapshot in a new directory."""
    if output.exists():
        raise FileExistsError(f"Evaluation output already exists: {output}")
    raw_reference = ground_truth.read_bytes()
    dataset = GroundTruth.model_validate_json(raw_reference)
    by_hash = {receipt.image_sha256: receipt for receipt in dataset.receipts}
    baseline, rows = source_rows(database, experiment)
    plan = json.loads(baseline["plan_json"])
    if digest(plan) != baseline["plan_sha256"]:
        raise ValueError("The baseline execution plan does not match its stored hash.")
    threshold = plan["settings"]["name_similarity"]
    expected_hashes = {json.loads(row["metadata_json"])["sha256"] for row in rows}
    if set(by_hash) != expected_hashes:
        raise ValueError("Reference hashes must cover exactly the images of the original experiment.")
    evaluator_files = ("contracts.py", "evaluator.py", "matching.py", "reference_scores.py", "replay.py")
    implementation = {name: sha256(Path(__file__).with_name(name).read_text(encoding="utf-8").encode()).hexdigest()
                      for name in evaluator_files}
    provenance = {
        "source_experiment": experiment,
        "source_plan_sha256": baseline["plan_sha256"],
        "source_attempts_sha256": digest(rows),
        "architecture_commits": plan["commits"],
        "name_similarity": threshold,
        "ground_truth_version": f"sha256:{sha256(raw_reference).hexdigest()}",
        "ground_truth_schema_version": dataset.schema_version,
        "ground_truth_review_status": review_status,
        "evaluator_version": EVALUATOR_VERSION,
        "evaluator_sha256": digest(implementation),
        "runtime": {"python": python_version(), "rapidfuzz": version("rapidfuzz"), "pydantic": version("pydantic")},
        "implementation_files_sha256": implementation,
    }
    eval_id = f"reval-{digest(provenance)[:24]}"
    created = datetime.now(timezone.utc).isoformat()
    evaluations = []
    grouped = defaultdict(list)
    original_counts = defaultdict(int)
    catalog_parents = {}
    for row in rows:
        key = row["architecture"]
        if row["commit_sha"] != plan["commits"][key]:
            raise ValueError(f"{key} does not match the baseline commit.")
        if key not in catalog_parents:
            catalog = json.loads(row["catalog_json"])
            catalog_parents[key] = {sub["id"]: category["id"] for category in catalog for sub in category["subcategories"]}
        parents = catalog_parents[key]
        image_hash = json.loads(row["metadata_json"])["sha256"]
        reference = by_hash[image_hash]
        unknown = {item.subcategory_id for item in reference.items if item.subcategory_id is not None} - parents.keys()
        if unknown:
            raise ValueError(f"Reference {row['ticket_id']} uses unknown category IDs: {sorted(unknown)}")
        valid = row["http_schema_valid"] and row["status"] in {"ok", "partial"}
        body = UploadResponse.model_validate_json(row["response"]) if valid else None
        score = score_reference(reference, body.extraction if body else None, parents, threshold,
                                reference.items_complete, body.classification_incomplete if body else False)
        evaluations.append((row["run_id"], row["attempt_id"], row["ticket_id"], image_hash, key,
                            row["status"], canonical(score)))
        grouped[key].append(score)
        original_counts[key] += row["original_metrics"] is not None
    report = {
        "evaluation": eval_id, "created_at": created, "provenance": provenance,
        "architectures": {
            name: {"source_evaluated_runs": original_counts[name],
                   "all": summarize_scores(scores),
                   "complete": summarize_scores([score for score in scores if score["items_complete"]]),
                   "partial": summarize_scores([score for score in scores if not score["items_complete"]])}
            for name, scores in grouped.items()
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "evaluation"
        staging.mkdir()
        (staging / "ground_truth.json").write_bytes(raw_reference)
        (staging / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        with closing(sqlite3.connect(staging / "evaluation.sqlite3")) as db, db:
            db.executescript("""
                CREATE TABLE evaluation (
                    id TEXT PRIMARY KEY, created_at TEXT NOT NULL, provenance_json TEXT NOT NULL
                );
                CREATE TABLE scores (
                    run_id INTEGER PRIMARY KEY, attempt_id TEXT NOT NULL UNIQUE, ticket_id TEXT NOT NULL,
                    image_sha256 TEXT NOT NULL, architecture TEXT NOT NULL, source_status TEXT NOT NULL,
                    score_json TEXT NOT NULL
                );
            """)
            db.execute("INSERT INTO evaluation VALUES(?,?,?)", (eval_id, created, canonical(provenance)))
            db.executemany("INSERT INTO scores VALUES(?,?,?,?,?,?,?)", evaluations)
        staging.rename(output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review-status", choices=("provisional", "verified"), default="provisional",
                        help="Use verified only when a person has checked the annotations against the images.")
    args = parser.parse_args()
    report = replay(args.database, args.experiment, args.ground_truth, args.output, args.review_status)
    print(canonical({"evaluation": report["evaluation"], "output": str(args.output.resolve())}))


if __name__ == "__main__":
    main()
