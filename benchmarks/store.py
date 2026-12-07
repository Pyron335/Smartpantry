"""Persist resumable units of work and export normalized benchmark observations."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from time import time

from .contracts import Pricing, canonical, digest
from .cost import TOKENS, calculate
from .dataset import Sample


def now() -> str:
    """Return an ISO 8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


class Store:
    """Maintain experiment leases, results, and immutable input snapshots in SQLite."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=10)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode = WAL")
        self.db.executescript(Path(__file__).with_name("schema.sql").read_text(encoding="utf-8"))

    def __enter__(self) -> 'Store':
        return self

    def __exit__(self, *_: object) -> None:
        self.db.close()

    def rows(self, sql: str, values: tuple = ()) -> list[dict]:
        """Materialize SQLite rows for use by analytics and the dashboard."""
        return [dict(row) for row in self.db.execute(sql, values)]

    def experiment(self, experiment: str) -> dict:
        """Read the immutable configuration and current state of an experiment."""
        rows = self.rows("SELECT * FROM experiments WHERE id=?", (experiment,))
        if not rows:
            raise ValueError(f"Unknown experiment {experiment}.")
        return rows[0]

    def initialize(self, experiment: str, plan: dict, dataset_version: str, versions: dict, samples: list[Sample],
                   schedule: list[tuple[str, str, int]]) -> None:
        """Atomically create tickets, version snapshots, and unique scheduled runs."""
        existing = self.rows("SELECT plan_sha256 FROM experiments WHERE id=?", (experiment,))
        if existing:
            if existing[0]["plan_sha256"] != digest(plan):
                raise ValueError("The experiment configuration or its inputs changed; start a new experiment.")
            return
        with self.db:
            self.db.execute("INSERT INTO experiments(id,created_at,dataset_version,plan_json,plan_sha256) VALUES(?,?,?,?,?)",
                            (experiment, now(), dataset_version, canonical(plan), digest(plan)))
            keys = {}
            for name, metadata in versions.items():
                self.db.execute("INSERT OR IGNORE INTO architectures VALUES(?,?)", (name, metadata["branch"]))
                key = digest(metadata)
                keys[name] = key
                self.db.execute("INSERT OR IGNORE INTO versions VALUES(?,?,?,?,?,?)", (
                    key, name, metadata["branch"], metadata["commit"], canonical(metadata["service"]),
                    canonical(metadata["catalog"]),
                ))
            tickets = {}
            for sample in samples:
                self.db.execute("INSERT OR IGNORE INTO tickets(dataset_version,ticket_id,metadata_json,reference_sha256,"
                                "ground_truth_json) VALUES(?,?,?,?,?)", (
                                    dataset_version, sample.entry.id, sample.entry.model_dump_json(), sample.reference_sha256,
                                    sample.ground_truth.model_dump_json() if sample.ground_truth is not None else None,
                                ))
                tickets[sample.entry.id] = self.db.execute("SELECT id FROM tickets WHERE dataset_version=? AND ticket_id=?",
                                                           (dataset_version, sample.entry.id)).fetchone()[0]
            self.db.executemany("INSERT INTO runs(experiment,version_id,ticket,repetition,position) VALUES(?,?,?,?,?)", (
                (experiment, keys[name], tickets[ticket], repetition, index)
                for index, (name, ticket, repetition) in enumerate(schedule)
            ))

    @contextmanager
    def lease(self, experiment: str, owner: str) -> Iterator[None]:
        """Prevent concurrent resumers and leave unfinished trials recoverable."""
        stamp = time()
        with self.db:
            cursor = self.db.execute("UPDATE experiments SET lease_owner=?,lease_until=?,status='running' "
                                     "WHERE id=? AND (lease_until IS NULL OR lease_until < ?)",
                                     (owner, stamp + 30, experiment, stamp))
            if cursor.rowcount != 1:
                raise ValueError("This experiment is already running. A crashed lease expires after 30 seconds.")
            self.db.execute("UPDATE attempts SET status='interrupted',error='interrupted_before_response_persisted' "
                            "WHERE status='running' AND run_id IN (SELECT id FROM runs WHERE experiment=?)", (experiment,))
        try:
            yield
        finally:
            with self.db:
                self.db.execute("UPDATE experiments SET lease_owner=NULL,lease_until=NULL,status=CASE WHEN EXISTS "
                                "(SELECT 1 FROM runs WHERE experiment=? AND state='pending') THEN 'interrupted' "
                                "ELSE 'complete' END WHERE id=? AND lease_owner=?", (experiment, experiment, owner))

    def heartbeat(self, experiment: str, owner: str) -> None:
        """Keep the lease alive while awaiting network operations."""
        with self.db:
            if not self.db.execute("UPDATE experiments SET lease_until=? WHERE id=? AND lease_owner=?",
                                   (time() + 30, experiment, owner)).rowcount:
                raise RuntimeError("The experiment lease was lost.")

    def pending(self, experiment: str) -> list[dict]:
        """Return only incomplete runs in the original deterministic order."""
        return self.rows("SELECT r.id,t.ticket_id,v.architecture,r.repetition FROM runs r JOIN tickets t ON t.id=r.ticket "
                         "JOIN versions v ON v.id=r.version_id WHERE r.state='pending' AND r.experiment=? ORDER BY r.position",
                         (experiment,))

    def start_attempt(self, run_id: int, correlation: str, batch: str, started_ns: int, perf_ns: int) -> int:
        """Persist dispatch intent before the HTTP request is issued."""
        with self.db:
            number = self.db.execute("SELECT COALESCE(MAX(number),0)+1 FROM attempts WHERE run_id=?", (run_id,)).fetchone()[0]
            self.db.execute("INSERT INTO attempts(id,run_id,number,batch,started_ns,started_monotonic_ns) VALUES(?,?,?,?,?,?)",
                            (correlation, run_id, number, batch, started_ns, perf_ns))
        return number

    def save_attempt(self, correlation: str, run_id: int, outcome: dict, trace: dict | None, pricing: Pricing,
                     evaluation: dict | None, terminal: bool) -> None:
        """Commit each attempt and its related trace, usage, and score as one unit."""
        fields = ("completed_ns", "completed_monotonic_ns", "latency_ns", "status", "http_status", "response", "error", "http_json_valid",
                  "http_schema_valid", "prediction_sha256", "classification_incomplete")
        with self.db:
            self.db.execute(f"UPDATE attempts SET {','.join(k+'=?' for k in fields)} WHERE id=?",
                            (*[outcome.get(field) for field in fields], correlation))
            if trace is not None:
                self._save_trace(correlation, trace, pricing)
            if terminal:
                self.db.execute("UPDATE runs SET state='complete' WHERE id=?", (run_id,))
                if evaluation is not None:
                    self.db.execute("INSERT OR REPLACE INTO evaluations VALUES(?,?,?,?)",
                                    (run_id, correlation, now(), canonical(evaluation)))

    def _save_trace(self, correlation: str, trace: dict, pricing: Pricing) -> None:
        self.db.execute("INSERT INTO traces VALUES(?,?,?,?,?)", (correlation, trace.get("runtime_id"), trace.get("ordinal"),
                                                                trace.get("duration_ns"), canonical(trace)))
        for i, span in enumerate(trace.get("spans", [])):
            info = span["attributes"]
            self.db.execute("INSERT INTO spans VALUES(?,?,?,?,?,?)", (correlation, i, span["name"], span["start_ns"],
                                                                     span["duration_ns"], canonical(info)))
            if span["name"] == "provider":
                usage = info.get("usage", {})
                self.db.execute("INSERT INTO provider_calls VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                    correlation, i, info["stage"], info["model"], info.get("reported_model"), info["endpoint"],
                    span["duration_ns"], info.get("status"), info.get("retries"), info.get("error"),
                    info.get("prompt_sha256"), info.get("input_kind"), *[usage.get(key) for key in TOKENS.values()],
                    calculate(info["model"], usage, pricing, info.get("provider"), endpoint=info["endpoint"]),
                ))

    def progress(self, experiment: str) -> dict:
        """Report progress independently of the running client process."""
        state = self.experiment(experiment)["status"]
        rows = self.rows("SELECT state,COUNT(*) AS count FROM runs WHERE experiment=? GROUP BY state", (experiment,))
        return {"experiment": experiment, "status": state, **{row["state"]: row["count"] for row in rows}}

    def resources(self, experiment: str, architecture: str, batch: str, cpu: float | None,
                  peak_rss: int | None, samples: int) -> None:
        """Store process-level resource observations separately from upload timings."""
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO resources VALUES(?,?,?,?,?,?)",
                            (experiment, architecture, batch, cpu, peak_rss, samples))

    def result_rows(self, experiment: str) -> list[dict]:
        """Return final attempts for analytics, including failures and their raw data."""
        return self.rows("""
            SELECT r.id AS run_id,r.version_id,r.repetition,r.position,t.ticket_id,t.metadata_json AS ticket_json,t.ground_truth_json,
                   v.architecture,v.branch,v.commit_sha,v.metadata_json AS version_json,v.catalog_json,
                   a.*,tr.duration_ns AS internal_ns,tr.ordinal AS runtime_ordinal,tr.trace_json,e.metrics_json
            FROM runs r JOIN versions v ON v.id=r.version_id JOIN tickets t ON r.ticket=t.id
            JOIN attempts a ON a.run_id=r.id AND a.number=(SELECT MAX(other.number) FROM attempts other WHERE other.run_id=r.id)
            LEFT JOIN traces tr ON tr.attempt=a.id LEFT JOIN evaluations e ON e.run_id=r.id
            WHERE r.experiment=? AND r.state='complete' ORDER BY r.position
        """, (experiment,))

    def all_attempts(self, experiment: str) -> list[dict]:
        """Fetch all attempts for reliability and export, including interrupted requests."""
        return self.rows("SELECT a.*,v.architecture FROM attempts a JOIN runs r ON r.id=a.run_id "
                         "JOIN versions v ON v.id=r.version_id WHERE r.experiment=? ORDER BY a.started_ns", (experiment,))

    def provider_calls(self, experiment: str) -> list[dict]:
        """Fetch provider observations across all HTTP attempts."""
        return self.rows("""
            SELECT p.*, a.run_id, v.architecture, COALESCE(json_extract(s.attributes_json,'$.provider'),'google') AS provider,
                   json_extract(s.attributes_json,'$.usage') AS usage_json
            FROM provider_calls p JOIN attempts a ON a.id=p.attempt
            JOIN runs r ON r.id=a.run_id JOIN versions v ON v.id=r.version_id
            LEFT JOIN spans s ON s.attempt=p.attempt AND s.position=p.position
            WHERE r.experiment=?
        """, (experiment,))


    def reevaluate(self, run_id: int, attempt: str, score: dict) -> None:
        """Save a new calculation against the original immutable annotation."""
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO evaluations VALUES(?,?,?,?)", (run_id, attempt, now(), canonical(score)))
