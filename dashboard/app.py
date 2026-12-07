"""Explore the central benchmark database without making provider requests."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.analytics import accuracy, distribution, economic, milliseconds, reliability, throughput
from benchmarks.contracts import Config
from benchmarks.dataset import contained
from benchmarks.store import Store


def decorate(result: dict, experiment: dict, settings: dict) -> dict:
    """Project immutable trial fields into the dashboard filter and chart dimensions."""
    entry = json.loads(result["ticket_json"])
    version = json.loads(result["version_json"])
    series = f"{result['architecture']} · {result['commit_sha'][:7]}"
    if version.get("profile"):
        series += f" · {result['version_id'][:7]}"
    return result | {"experiment": experiment["id"], "date": pd.to_datetime(result["started_ns"], unit="ns", utc=True),
                     "dataset": settings["manifest"], "concurrency": settings["concurrency"],
                     "series": series,
                     "models": sorted(set(version["models"].values())),
                     "resolution_mp": entry["width"] * entry["height"] / 1e6, "image_kb": entry["size_bytes"] / 1000,
                     "products": entry["product_count"], "supermarket": entry["supermarket"] or "Unspecified",
                     "difficulty": entry["difficulty"] or "Unspecified", "latency_ms": milliseconds(result["latency_ns"])}


def filters(rows: list[dict]) -> list[dict]:
    """Apply intersecting experiment, version, workload, and date filters."""
    for label, field in (("Architecture", "architecture"), ("Commit", "commit_sha"),
                         ("Supermarket", "supermarket"), ("Difficulty", "difficulty")):
        options = sorted({row[field] for row in rows})
        picked = st.sidebar.multiselect(label, options, key=field)
        if picked:
            rows = [row for row in rows if row[field] in picked]
    models = st.sidebar.multiselect("Model", sorted({model for row in rows for model in row["models"]}))
    if models:
        rows = [row for row in rows if set(models).intersection(row["models"])]
    counts = sorted({row["products"] for row in rows if row["products"] is not None})
    picked_counts = st.sidebar.multiselect("Products", counts)
    if picked_counts:
        rows = [row for row in rows if row["products"] in picked_counts]
    if rows:
        days = [row["date"].date() for row in rows]
        dates = st.sidebar.date_input("Dates (UTC)", (min(days), max(days)), min_value=min(days), max_value=max(days))
        if isinstance(dates, (list, tuple)) and len(dates) == 2:
            rows = [row for row in rows if dates[0] <= row["date"].date() <= dates[1]]
    return rows


def group_report(rows: list[dict], attempts: list[dict], calls: list[dict], traces: set[str]) -> tuple[pd.DataFrame, dict]:
    """Calculate every score on the current filter selection."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["series"]].append(row)
    records, details = [], {}
    for name, group in groups.items():
        ids = {row["run_id"] for row in group}
        observed = [row for row in attempts if row["run_id"] in ids]
        provider = [row for row in calls if row["run_id"] in ids]
        catalog = json.loads(group[0]["catalog_json"])
        scores = accuracy(group, catalog)
        costs = economic(group, observed, provider, traces)
        reliability_scores = reliability(group, observed, provider)
        client = distribution(row["latency_ms"] for row in group)
        server = distribution(milliseconds(row["internal_ns"]) for row in group)
        details[name] = {"accuracy": scores, "cost": costs, "reliability": reliability_scores, "catalog": catalog}
        records.append({"architecture": name, "trials": len(group), "reviewed": scores["reviewed_runs"],
                        "p50_ms": client["p50"], "p95_ms": client["p95"], "server_p50_ms": server["p50"],
                        "p90_ms": client["p90"], "p99_ms": client["p99"], "mean_ms": client["mean"],
                        "min_ms": client["minimum"], "max_ms": client["maximum"], "stddev_ms": client["stddev"],
                        "extraction_f1": scores["f1"], "global_accuracy": scores["global_item_accuracy"],
                        "subcategory_accuracy": scores["subcategory_accuracy"],
                        "success_rate": reliability_scores["success_rate"], "usd_per_ticket": costs["usd_per_ticket"],
                        "priced_tickets": costs["priced_tickets"]})
    return pd.DataFrame(records), details


def overview(summary: pd.DataFrame) -> None:
    """Show a comparison and the observed latency/accuracy Pareto frontier."""
    st.dataframe(summary[["architecture", "trials", "reviewed", "p50_ms", "server_p50_ms", "global_accuracy",
                          "extraction_f1", "subcategory_accuracy", "success_rate", "usd_per_ticket", "priced_tickets"]],
                 hide_index=True)
    eligible = summary.dropna(subset=["p50_ms", "global_accuracy"]).sort_values(["p50_ms", "global_accuracy"],
                                                                               ascending=[True, False])
    if eligible.empty:
        st.info("Reviewed annotations are required for an accuracy comparison.")
        return
    figure = px.scatter(eligible, x="p50_ms", y="global_accuracy", color="architecture", size="trials",
                        labels={"p50_ms": "Client median (ms)", "global_accuracy": "Correct products / expected"})
    frontier = eligible[eligible["global_accuracy"] > eligible["global_accuracy"].cummax().shift(fill_value=-1)]
    figure.add_scatter(x=frontier["p50_ms"], y=frontier["global_accuracy"], mode="lines", name="Pareto frontier")
    st.plotly_chart(figure)


def timing(frame: pd.DataFrame, summary: pd.DataFrame, rows: list[dict]) -> None:
    """Show clock-specific distributions and a timeline built from measured offsets."""
    st.dataframe(summary[["architecture", "mean_ms", "stddev_ms", "min_ms", "p50_ms", "p90_ms", "p95_ms",
                          "p99_ms", "max_ms", "server_p50_ms"]], hide_index=True)
    measured = frame.dropna(subset=["latency_ms"])
    if not measured.empty:
        left, right = st.columns(2)
        left.plotly_chart(px.box(measured, x="series", y="latency_ms", color="series", title="Client latency"))
        right.plotly_chart(px.histogram(measured, x="latency_ms", color="series", barmode="overlay", title="Distribution"))
        st.plotly_chart(px.ecdf(measured, x="latency_ms", color="series", title="Cumulative latency distribution"))
        factors = {"products": "Product count", "image_kb": "Image size (KB)", "resolution_mp": "Resolution (MP)"}
        factor = st.selectbox("Latency by", list(factors), format_func=factors.get)
        st.plotly_chart(px.scatter(measured, x=factor, y="latency_ms", color="series", hover_data=["ticket_id"],
                                   labels={factor: factors[factor], "latency_ms": "Client latency (ms)"}))
        trend = measured.groupby(["experiment", "series"], as_index=False).agg(date=("date", "min"), latency=("latency_ms", "median"))
        st.plotly_chart(px.line(trend.sort_values("date"), x="date", y="latency", color="series", markers=True,
                               title="Median latency across experiments"))
    traces = {f"{row['series']} / {row['ticket_id']} / run {row['run_id']}": row for row in rows if row["trace_json"]}
    if not traces:
        return
    record = traces[st.selectbox("Trace timeline", list(traces))]
    trace = json.loads(record["trace_json"])
    figure = go.Figure()
    for i, span in enumerate(trace["spans"]):
        attributes = span["attributes"]
        suffix = ' / ' + attributes["stage"] if "stage" in attributes else ""
        figure.add_bar(base=[milliseconds(span["start_ns"])], x=[milliseconds(span["duration_ns"])],
                       y=[f"{i + 1} {span['name']}{suffix}"], orientation="h", name=span["name"], showlegend=False)
    figure.update_layout(title="Backend stage timeline", xaxis_title="Milliseconds since backend request", yaxis_autorange="reversed")
    st.plotly_chart(figure)
    st.caption(f"This process handled benchmark upload {trace['ordinal']}. Startup measured in ms: {milliseconds(trace.get('startup_ns'))}.")


def quality(details: dict, rows: list[dict]) -> None:
    """Show overall and conditional quality and the catalog's confusion matrices."""
    name = st.selectbox("Quality series", list(details))
    group = details[name]
    scores = group["accuracy"]
    st.json({key: value for key, value in scores.items() if key not in {"categories", "subcategories"}}, expanded=False)
    if scores["reviewed_runs"] == 0:
        st.info("No manually reviewed labels are included in this selection.")
        return
    level = st.radio("Catalog level", ["categories", "subcategories"], horizontal=True)
    names = {str(c["id"]): c["name"] for c in group["catalog"]} if level == "categories" else {
        str(s["id"]): s["name"] for c in group["catalog"] for s in c["subcategories"]
    }
    confusion = pd.DataFrame(scores[level]["confusion"])
    if not confusion.empty:
        axes = sorted(set(confusion["actual"]) | set(confusion["predicted"]))
        matrix = confusion.pivot(index="actual", columns="predicted", values="count").reindex(index=axes, columns=axes).fillna(0)
        matrix = matrix.rename(index=names, columns=names)
        st.plotly_chart(px.imshow(matrix, text_auto=True, labels={"x": "Predicted", "y": "Reference"}, title="Confusion matrix"))
    labels = [{"category": names.get(key, key), **value} for key, value in scores[level]["labels"].items()]
    st.dataframe(labels, hide_index=True)
    st.caption(f"Macro-F1: {scores[level]['macro_f1']} · Micro-F1: {scores[level]['micro_f1']} · Catalog coverage: {scores[level]['coverage']}")
    mistakes = []
    for row in rows:
        if row["series"] == name and row["metrics_json"]:
            counts = json.loads(row["metrics_json"])["counts"]
            mistakes.append({"supermarket": row["supermarket"], "omitted": counts.get("omitted", 0),
                             "invented": counts.get("invented", 0),
                             "incorrect": counts.get("expected", 0) - counts.get("global_correct", 0)})
    if mistakes:
        st.plotly_chart(px.bar(pd.DataFrame(mistakes).groupby("supermarket", as_index=False).sum(), x="supermarket",
                               y=["omitted", "invented", "incorrect"], barmode="group", title="Errors by supermarket"))


def costs(details: dict) -> None:
    """Display model/step spend, token usage, and projected volumes with priced counts."""
    rows = [{"architecture": name, **{k: v for k, v in data["cost"].items() if k not in {"breakdown", "projections_usd"}}}
            for name, data in details.items()]
    st.dataframe(rows, hide_index=True)
    st.dataframe([{"architecture": name, **{f"{volume:,} tickets": value
                                          for volume, value in data["cost"]["projections_usd"].items()}}
                  for name, data in details.items()], hide_index=True)
    breakdown = pd.DataFrame([{"architecture": name, **row} for name, data in details.items() for row in data["cost"]["breakdown"]])
    if not breakdown.empty:
        st.plotly_chart(px.bar(breakdown.dropna(subset=["priced_usd"]), x="architecture", y="priced_usd", color="stage",
                               hover_data=["model", "priced_calls"], title="Priced requests by stage"))
        st.dataframe(breakdown, hide_index=True)


def reliable(details: dict, rows: list[dict], attempts: list[dict], resource_rows: list[dict]) -> None:
    """Show failures, repeat consistency, resources, and measured load throughput."""
    for name, group in details.items():
        with st.expander(name):
            st.json(group["reliability"], expanded=False)
    profiles = defaultdict(list)
    for row in rows:
        profiles[(row["series"], row["concurrency"], row["experiment"])].append(row)
    output = []
    for (name, concurrency, experiment), group in profiles.items():
        ids = {row["run_id"] for row in group}
        output.append({"series": name, "concurrency": concurrency, "experiment": experiment,
                       **throughput([attempt for attempt in attempts if attempt["run_id"] in ids])})
    if output:
        st.plotly_chart(px.scatter(pd.DataFrame(output), x="concurrency", y="successful_per_second", color="series",
                                   hover_data=["experiment"], title="Observed successful throughput"))
        st.dataframe(output, hide_index=True)
    if resource_rows:
        st.dataframe(resource_rows, hide_index=True)


def inspect(rows: list[dict], experiments: list[dict], attempts: list[dict]) -> None:
    """Inspect an experiment, immutable references, and raw responses side by side."""
    st.dataframe([{k: row[k] for k in ("id", "created_at", "status", "dataset_version")} for row in experiments], hide_index=True)
    experiment_ids = {row["experiment"] for row in rows}
    configs = {row["id"]: json.loads(row["plan_json"])["settings"] for row in experiments if row["id"] in experiment_ids}
    with st.expander("Experiment settings"):
        st.json(configs, expanded=False)
    tickets = {f"{row['experiment']} / {row['ticket_id']} / repetition {row['repetition']}" for row in rows}
    label = st.selectbox("Ticket comparison", sorted(tickets))
    selected = [row for row in rows if f"{row['experiment']} / {row['ticket_id']} / repetition {row['repetition']}" == label]
    first = selected[0]
    entry = json.loads(first["ticket_json"])
    manifest = Path(first["dataset"])
    try:
        image = contained(manifest.parent, Path(entry["image"])).read_bytes()
        if sha256(image).hexdigest() != entry["sha256"]:
            raise ValueError("dataset file changed")
    except (OSError, ValueError):
        st.warning("The original dataset image for this run is unavailable.")
    else:
        st.image(image, width=420)
    with st.expander("Reviewed ground truth"):
        if first["ground_truth_json"]:
            st.json(json.loads(first["ground_truth_json"]))
        else:
            st.info("No reviewed annotation was available for this run.")
    for row in selected:
        with st.expander(row["series"]):
            st.write(row["status"], row["error"] or "")
            st.dataframe([{k: attempt[k] for k in ("id", "number", "status", "http_status", "error")}
                          for attempt in attempts if attempt["run_id"] == row["run_id"]], hide_index=True)
            if row["http_json_valid"]:
                st.json(json.loads(row["response"]), expanded=2)
            elif row["response"]:
                st.code(row["response"])
            if row["metrics_json"]:
                st.json(json.loads(row["metrics_json"]), expanded=False)


def main() -> None:
    """Connect Streamlit to the selected local SQLite database."""
    st.set_page_config(page_title="SmartPantry Benchmarks", layout="wide")
    st.title("SmartPantry Benchmarks")
    config = Config.load(ROOT / "config.yaml")
    path = Path(st.sidebar.text_input("SQLite database", str(config.database)))
    if not path.is_file():
        st.info("Run a benchmark to create the SQLite database.")
        return
    with Store(path) as store:
        experiments = store.rows("SELECT * FROM experiments ORDER BY created_at DESC")
        plans = {row["id"]: json.loads(row["plan_json"])["settings"] for row in experiments}
        source = st.sidebar.radio("Measurements", ["live", "mock"])
        mode = st.sidebar.radio("Experiment type", ["latency", "load"])
        if source == "mock":
            st.warning("Mock provider measurements are for testing the benchmark workflow.")
        eligible = [row["id"] for row in experiments if plans[row["id"]]["source"] == source and plans[row["id"]]["mode"] == mode]
        chosen = st.sidebar.multiselect("Experiments", eligible, default=eligible[:1])
        rows = filters([decorate(result, row, plans[row["id"]]) for row in experiments if row["id"] in chosen
                        for result in store.result_rows(row["id"])])
        attempts = [attempt for experiment in chosen for attempt in store.all_attempts(experiment)]
        calls = [call for experiment in chosen for call in store.provider_calls(experiment)]
        traces = {row["attempt"] for row in store.rows("SELECT attempt FROM traces")}
        resource_rows = [row for experiment in chosen for row in store.rows(
            "SELECT * FROM resources WHERE experiment=?", (experiment,))]
    if not rows:
        st.info("No completed runs match the current filters.")
        return
    summary, details = group_report(rows, attempts, calls, traces)
    frame = pd.DataFrame(rows)
    pages = st.tabs(["Overview", "Performance", "Accuracy", "Cost", "Reliability", "Experiments"])
    with pages[0]:
        overview(summary)
    with pages[1]:
        timing(frame, summary, rows)
    with pages[2]:
        quality(details, rows)
    with pages[3]:
        costs(details)
    with pages[4]:
        reliable(details, rows, attempts, resource_rows)
    with pages[5]:
        inspect(rows, [row for row in experiments if row["id"] in chosen], attempts)


main()
