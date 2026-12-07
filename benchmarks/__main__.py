"""Launch, run, resume, inspect and export the centralized benchmark."""

import argparse
import asyncio
import csv
import json
import logging
from pathlib import Path
import sqlite3
import sys
from uuid import uuid4

import httpx

from .analytics import reevaluate, summarize
from .contracts import Config, canonical
from .dataset import import_pairs, review_labels
from .runner import execute, load_inputs
from .services import serve
from .store import Store


def selected(names: list[str], config: Config) -> list[str]:
    """Resolve named architectures in a stable order and validate user input."""
    if names == ["all"]:
        return list(config.architectures)
    if unknown := set(names) - set(config.architectures):
        raise ValueError(f"Unknown architectures: {', '.join(sorted(unknown))}.")
    return list(dict.fromkeys(names))


def settings_from(args: argparse.Namespace, config: Config) -> dict:
    """Freeze workload and retry settings so an experiment can be replayed."""
    mode = args.mode or ("load" if args.concurrency is not None else "latency")
    concurrency = args.concurrency if args.concurrency is not None else 1
    timeout = args.timeout if args.timeout is not None else config.timeout_seconds
    retries = args.retries if args.retries is not None else config.retries
    if concurrency not in config.concurrency_levels or (mode == "latency" and concurrency != 1):
        raise ValueError(f"Latency requires concurrency 1; load levels are {config.concurrency_levels}.")
    if args.repetitions < 1 or (args.limit is not None and args.limit < 1) or timeout <= 0 or retries < 0:
        raise ValueError("Repetitions, limits and timeouts must be positive; retries must be non-negative.")
    return {"architectures": selected(args.architectures, config), "manifest": str((args.manifest or config.dataset).resolve()),
            "split": args.split, "tickets": args.tickets, "limit": args.limit, "repetitions": args.repetitions,
            "seed": args.seed, "concurrency": concurrency, "mode": mode, "source": "live", "timeout_seconds": timeout,
            "trace_timeout_seconds": config.trace_timeout_seconds, "retries": retries,
            "retry_statuses": config.retry_statuses, "retry_backoff_seconds": config.retry_backoff_seconds,
            "name_similarity": config.name_similarity}


def workload(parser: argparse.ArgumentParser) -> None:
    """Register the options shared by planning and running an experiment."""
    parser.add_argument("--architectures", nargs="+", default=["all"])
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--split", choices=("all", "development", "test"), default="all")
    parser.add_argument("--tickets", nargs="*", default=[])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=("latency", "load"))
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--retries", type=int)


def parser_for_cli() -> argparse.ArgumentParser:
    """Build the CLI commands for services, data, and experiment operations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--database", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    service = commands.add_parser("serve", help="start isolated architecture worktrees on their configured ports")
    service.add_argument("--architectures", nargs="+", default=["all"])
    service.add_argument("--prompt-api-keys", action="store_true", help="prompt for missing provider keys without echo")
    workload(commands.add_parser("plan", help="estimate calls and cost before a live run"))
    run = commands.add_parser("run", help="run a live HTTP experiment")
    workload(run)
    run.add_argument("--resume", metavar="EXPERIMENT", help="use the saved settings and run only incomplete trials")
    for name in ("progress", "evaluate", "export"):
        command = commands.add_parser(name)
        command.add_argument("--experiment", required=True)
    export = commands.choices["export"]
    export.add_argument("--format", choices=("csv", "json"), required=True)
    export.add_argument("--table", choices=("runs", "attempts", "calls"), default="runs", help="CSV table to export")
    export.add_argument("--output", type=Path)
    dataset = commands.add_parser("dataset", help="manage the local annotated dataset")
    subcommands = dataset.add_subparsers(dest="operation", required=True)
    importer = subcommands.add_parser("import")
    importer.add_argument("--source", type=Path, required=True)
    importer.add_argument("--manifest", type=Path)
    importer.add_argument("--split", choices=("development", "test"), default="development")
    importer.add_argument("--reviewed", action="store_true", help="certify that supplied JSON labels were manually verified")
    importer.add_argument("--provenance")
    importer.add_argument("--country")
    importer.add_argument("--currency")
    importer.add_argument("--variant", choices=("original", "normalized", "robustness"), default="original")
    importer.add_argument("--of", help="existing original ticket ID for an image variant")
    review = subcommands.add_parser("review", help="mark manually checked annotation files as reviewed")
    review.add_argument("--tickets", nargs="+", required=True)
    review.add_argument("--manifest", type=Path)
    subcommands.add_parser("list")
    return parser


def export_results(store: Store, args: argparse.Namespace, directory: Path) -> Path:
    """Export all experiment tables as JSON or flatten one record type into CSV."""
    experiment = store.experiment(args.experiment)
    rows = store.result_rows(args.experiment)
    tables = {"runs": [{key: value for key, value in row.items() if key != "catalog_json"} for row in rows],
              "attempts": store.all_attempts(args.experiment), "calls": store.provider_calls(args.experiment)}
    path = args.output or directory / "exports" / f"{args.experiment}-{args.table}.{args.format}"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output:
        if args.format == "json":
            safe = {key: value for key, value in experiment.items() if not key.startswith("lease_")}
            for table, records in tables.items():
                tables[table] = [{key.removesuffix("_json"): json.loads(value) if key.endswith("_json") and value is not None
                                  else value for key, value in row.items()} for row in records]
            bundle = {"experiment": safe, "plan": json.loads(safe.pop("plan_json")), "summary": summarize(store, args.experiment),
                      **tables, "resources": store.rows("SELECT * FROM resources WHERE experiment=?", (args.experiment,))}
            json.dump(bundle, output, ensure_ascii=False, indent=2)
            output.write("\n")
        else:
            records = tables[args.table]
            if records:
                writer = csv.DictWriter(output, fieldnames=list(records[0]))
                writer.writeheader()
                for row in records:
                    # Preserve data in JSON while keeping spreadsheet exports inert.
                    writer.writerow({key: "'" + val if isinstance(val, str) and val.startswith(("=", "+", "-", "@", "\t", "\r"))
                                     else val for key, val in row.items()})
    return path


def run_command(args: argparse.Namespace, config: Config) -> object:
    """Dispatch the selected action while keeping non-network commands offline."""
    if args.command == "serve":
        return serve(config, selected(args.architectures, config), prompt_api_keys=args.prompt_api_keys)
    if args.command == "plan":
        version, samples, _, estimate = load_inputs(settings_from(args, config), config)
        return {"dataset_version": version, "images": len(samples), "reviewed": sum(sample.ground_truth is not None
                                                                                   for sample in samples), "estimate": estimate}
    if args.command == "dataset":
        if args.operation == "import":
            manifest = args.manifest or config.dataset
            changes = import_pairs(args.source, manifest, args.split, args.reviewed, args.country, args.currency,
                                   args.provenance, variant=args.variant, original=args.of)
            return {"manifest": str(manifest), "added": [entry.id for entry in changes],
                    "reviewed": sum(entry.reviewed for entry in changes)}
        if args.operation == "review":
            manifest = args.manifest or config.dataset
            return {"manifest": str(manifest), "reviewed": review_labels(manifest, set(args.tickets))}
        return json.loads(config.dataset.read_bytes())
    with Store(config.database) as store:
        if args.command == "run":
            experiment = args.resume or f"exp-{uuid4().hex}"
            options = (json.loads(store.experiment(experiment)["plan_json"])["settings"]
                       if args.resume else settings_from(args, config))
            return asyncio.run(execute(experiment, options, config, store))
        if args.command == "progress":
            return store.progress(args.experiment)
        if args.command == "evaluate":
            return {"evaluated": reevaluate(store, args.experiment), "summary": summarize(store, args.experiment)}
        return {"export": str(export_results(store, args, config.database.parent))}


def main() -> int:
    """Run CLI operations with structured progress and bounded diagnostics."""
    args = parser_for_cli().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        config = Config.load(args.config.resolve())
        if args.database:
            config.database = args.database.resolve()
        outcome = run_command(args, config)
        if outcome is not None:
            print(canonical(outcome))
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, sqlite3.Error, httpx.HTTPError) as error:
        print(f"Benchmark error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
