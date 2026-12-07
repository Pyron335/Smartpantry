PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY, created_at TEXT NOT NULL, dataset_version TEXT NOT NULL,
    plan_json TEXT NOT NULL, plan_sha256 TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'planned',
    lease_owner TEXT, lease_until REAL
);
CREATE TABLE IF NOT EXISTS architectures (id TEXT PRIMARY KEY, branch TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS versions (
    id TEXT PRIMARY KEY, architecture TEXT NOT NULL REFERENCES architectures(id),
    branch TEXT NOT NULL, commit_sha TEXT NOT NULL, metadata_json TEXT NOT NULL, catalog_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tickets (
    id INTEGER PRIMARY KEY, dataset_version TEXT NOT NULL, ticket_id TEXT NOT NULL,
    metadata_json TEXT NOT NULL, reference_sha256 TEXT, ground_truth_json TEXT,
    UNIQUE(dataset_version, ticket_id)
);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY, experiment TEXT NOT NULL REFERENCES experiments(id),
    version_id TEXT NOT NULL REFERENCES versions(id), ticket INTEGER NOT NULL REFERENCES tickets(id),
    repetition INTEGER NOT NULL, position INTEGER NOT NULL, state TEXT NOT NULL DEFAULT 'pending',
    UNIQUE (experiment, version_id, ticket, repetition), UNIQUE(experiment, position)
);
CREATE TABLE IF NOT EXISTS attempts (
    id TEXT PRIMARY KEY, run_id INTEGER NOT NULL REFERENCES runs(id), number INTEGER NOT NULL,
    batch TEXT NOT NULL, started_ns INTEGER NOT NULL, started_monotonic_ns INTEGER NOT NULL,
    completed_ns INTEGER, completed_monotonic_ns INTEGER, latency_ns INTEGER,
    status TEXT NOT NULL DEFAULT 'running', http_status INTEGER, response TEXT, error TEXT,
    http_json_valid INTEGER, http_schema_valid INTEGER, prediction_sha256 TEXT, classification_incomplete INTEGER,
    UNIQUE(run_id, number)
);
CREATE TABLE IF NOT EXISTS traces (
    attempt TEXT PRIMARY KEY REFERENCES attempts(id), runtime_id TEXT, ordinal INTEGER,
    duration_ns INTEGER, trace_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS spans (
    attempt TEXT NOT NULL REFERENCES traces(attempt), position INTEGER NOT NULL,
    name TEXT NOT NULL, start_ns INTEGER NOT NULL, duration_ns INTEGER NOT NULL, attributes_json TEXT NOT NULL,
    PRIMARY KEY (attempt, position)
);
CREATE TABLE IF NOT EXISTS provider_calls (
    attempt TEXT NOT NULL REFERENCES traces(attempt), position INTEGER NOT NULL, stage TEXT NOT NULL,
    model TEXT NOT NULL, reported_model TEXT, endpoint TEXT NOT NULL, duration_ns INTEGER NOT NULL,
    http_status INTEGER, retries INTEGER, error TEXT, prompt_sha256 TEXT, input_kind TEXT,
    input_tokens INTEGER, output_tokens INTEGER, cached_tokens INTEGER, reasoning_tokens INTEGER, usd REAL,
    PRIMARY KEY (attempt, position)
);
CREATE TABLE IF NOT EXISTS evaluations (
    run_id INTEGER PRIMARY KEY REFERENCES runs(id), attempt TEXT NOT NULL REFERENCES attempts(id),
    evaluated_at TEXT NOT NULL, metrics_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS resources (
    experiment TEXT NOT NULL REFERENCES experiments(id), architecture TEXT NOT NULL REFERENCES architectures(id),
    batch TEXT NOT NULL, cpu_seconds REAL, peak_rss_bytes INTEGER, samples INTEGER NOT NULL,
    PRIMARY KEY (experiment, architecture, batch)
);
CREATE INDEX IF NOT EXISTS runs_by_experiment ON runs(experiment, state, position);
CREATE INDEX IF NOT EXISTS attempts_by_run ON attempts(run_id, number DESC);
