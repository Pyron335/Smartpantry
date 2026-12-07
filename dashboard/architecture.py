"""Compare execution profiles, role bindings, and processing strategies."""

import plotly.graph_objects as go
import streamlit as st

from dashboard.overview import deltas, pareto_chart
from dashboard.stats import cost_method, group_by, method
from dashboard.visual import FORMATS, table

METRICS = {
    "p50": ("P50", "latency_n", FORMATS["ms"]), "extraction_f1": ("F1 de extracción", "f1_d", ".3f"),
    "categorization": ("Exactitud de subcategoría", "category_d", ".2%"),
    "cost": ("Coste medio (USD)", "rated_runs", FORMATS["USD"]), "success": ("Éxito", "runs", ".2%"),
}


def architecture(rows, stats, visual, ctx):
    workloads = sorted({row["workload"] for row in stats})
    workload = st.radio("Trabajo", ["End-to-end", "Extracción aislada", "Clasificación aislada"],
                        horizontal=True, key="architecture-workload")
    if workload not in workloads:
        st.info(f"No hay experimentos de {workload.lower()} en el alcance seleccionado.")
        return
    rows = [r for r in rows if r["workload"] == workload]
    stats = [r for r in stats if r["workload"] == workload]
    table([{k: r[k] for k in ("series", "profile", "strategy", "extractor", "classifier",
                             "independent_classifier", "experiment", "runs", "images")} for r in stats],
          "CSV · perfiles y modelos por etapa", "architecture-profiles")
    mode = st.radio("Vista de arquitectura", ["Modelo × arquitectura", "Extractor × clasificador", "Interacción",
                                             "Dentro de un proveedor", "Baseline", "Pareto"],
                    horizontal=True, key="architecture-view")
    if mode == "Baseline":
        deltas(rows, visual, ctx, "architecture")
        return
    if mode == "Pareto":
        quality = "categorization" if workload == "Clasificación aislada" else "extraction_f1"
        pareto_chart(rows, stats, visual, "p50", "architecture-latency", y=quality)
        pareto_chart(rows, stats, visual, "cost", "architecture-cost", y=quality)
        return
    options = [key for key in METRICS if (key, workload) not in {
        ("extraction_f1", "Clasificación aislada"), ("categorization", "Extracción aislada")}]
    key = st.selectbox("Métrica de arquitectura", options, format_func=lambda key: METRICS[key][0])
    metric, label, formatting = METRICS[key]
    records = [row | {"binding": f"{row['extractor']} → {row['classifier']}", "n": row[label]} for row in stats]
    if mode == "Modelo × arquitectura":
        x, y = "strategy", "binding"
    elif mode == "Extractor × clasificador":
        x, y = "classifier", "extractor"
        visible = st.multiselect("Estrategias con dos llamadas", ["Two Calls", "Closed Choice"],
                                 default=["Two Calls", "Closed Choice"])
        records = [r for r in records if r["independent_classifier"] and r["strategy"] in visible]
    elif mode == "Dentro de un proveedor":
        providers = sorted({r["provider"] for r in records if r["provider"] == r["classification_provider"]})
        if not providers:
            st.info("No hay perfiles con ambas etapas en un mismo proveedor.")
            return
        choice = st.selectbox("Proveedor de ambas etapas", providers)
        records = [r for r in records if r["provider"] == r["classification_provider"] == choice]
        visual.bars(records, "strategy", key, "architecture-provider", f"{metric} por estrategia", y_format=formatting)
        table(records, "CSV · comparación intraproveedor", "architecture-provider-csv")
        return
    else:
        methods = {method(r)[:-1] for r in rows}
        rates = {cost_method(r) for r in rows}
        same = len(methods) == 1 and (key != "cost" or len(rates) == 1)
        if key in {"extraction_f1", "categorization"}:
            same = same and len({r["ground_truth"] for r in rows}) == 1
        series = go.Figure()
        for (binding, exp), group in group_by(records, "binding", "experiment").items():
            ordered = sorted(group, key=lambda row: ["Single Call", "Two Calls", "Closed Choice"].index(row["strategy"])
                             if row["strategy"] in {"Single Call", "Two Calls", "Closed Choice"} else 3)
            color = visual.style(ordered[0]["series"])[0]
            if same and len(ordered) > 1 and len({r["strategy"] for r in group}) == len(group):
                series.add_scatter(x=[r["strategy"] for r in ordered], y=[r[key] for r in ordered],
                                   mode="lines", line=dict(color=color), showlegend=False, hoverinfo="skip")
            for row in ordered:
                color, symbol, _, _ = visual.style(row["series"])
                series.add_scatter(x=[row["strategy"]], y=[row[key]], mode="markers", name=row["series"],
                                   marker=dict(color=color, symbol=symbol, size=11), customdata=[row["n"]],
                                   hovertemplate="%{x}<br>%{y:" + formatting + "}<br>n = %{customdata}<extra>%{fullData.name}</extra>")
        series.update_xaxes(categoryorder="array", categoryarray=["Single Call", "Two Calls", "Closed Choice"])
        series.update_yaxes(title=metric, tickformat=formatting)
        if any(r[key] is not None for r in records):
            visual.chart(series, "architecture-interaction", f"Interacción entre modelos y estrategia · {metric}")
        else:
            st.info("No hay observaciones para este indicador.")
        table(records, "CSV · interacción entre configuraciones", "architecture-interaction-csv")
        return
    included = []
    for (axis_x, axis_y), points in group_by(records, x, y).items():
        if len(points) == 1:
            included.extend(points)
            continue
        selected = st.selectbox(f"{axis_y} · {axis_x}", ["—", *[row["series"] for row in points]],
                                key=f"matrix-{mode}-{axis_x}-{axis_y}")
        included.extend(row for row in points if row["series"] == selected)
    visual.heatmap(included, x, y, key, "architecture-map", metric, format=formatting)
    table(records, "CSV · matriz de configuraciones", "architecture-map-csv")
