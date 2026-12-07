"""Latency distributions, explicit call durations, and individual request traces."""

from collections import Counter

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from benchmarks.analytics import distribution, milliseconds
from dashboard.overview import percentile_note
from dashboard.stats import STAGES, group_by, latency_records, stage_allocation
from dashboard.visual import FORMATS, STAGE_COLORS, table


def waterfall(visual, row, key):
    trace = row["trace"]
    spans = trace.get("spans", [])
    if not spans:
        st.info("Este intento no conserva una traza.")
        return
    records = []
    kinds = {"provider": "Red y API", "json_validation": "Validación", "image_decode_validation": "Validación",
             **STAGES}
    for i, span in enumerate(spans, 1):
        attributes = span["attributes"]
        stage = STAGES.get(attributes.get("stage"), attributes.get("stage"))
        label = f"{i:02} · {span['name']}" + (f" · {stage}" if stage else "")
        records.append(dict(name=label, start=milliseconds(span["start_ns"]),
                            duration=milliseconds(span["duration_ns"]), model=attributes.get("model"),
                            stage=kinds.get(span["name"], "Backend"), error=attributes.get("error")))
    fig = go.Figure()
    for stage, group in group_by(records, "stage").items():
        fig.add_bar(y=[r["name"] for r in group], x=[r["duration"] for r in group],
                    base=[r["start"] for r in group], orientation="h", name=stage,
                    marker_color=STAGE_COLORS[stage], customdata=[[r["start"], r["model"]] for r in group],
                    hovertemplate="%{y}<br>Inicio %{customdata[0]:.3f} ms<br>Duración %{x:.3f} ms"
                                  "<br>Modelo %{customdata[1]}<extra>%{fullData.name}</extra>")
    fig.update_yaxes(categoryorder="array", categoryarray=[r["name"] for r in records], autorange="reversed")
    fig.update_xaxes(title="Milisegundos desde que el backend recibe la petición", tickformat=",.1f")
    visual.chart(fig, key, "Traza del intento", height=max(420, 160 + len(records) * 29))
    table(records, "CSV · traza", f"{key}-csv")


def stage_chart(rows, visual, successful):
    eligible = [r for r in rows if not successful or r["status"] == "ok"]
    fig = go.Figure()
    values = []
    for label, group in group_by(eligible, "series").items():
        times = Counter()
        traced = [allocation for row in group if (allocation := stage_allocation(row["trace"]))]
        for allocation in traced:
            times.update(allocation)
        for stage, value in times.items():
            values.append(dict(series=label, stage=stage, mean_ms=value / len(traced), traces=len(traced)))
    if values:
        for stage, group in group_by(values, "stage").items():
            fig.add_bar(x=[r["series"] for r in group], y=[r["mean_ms"] for r in group], name=stage,
                        marker_color=STAGE_COLORS[stage], marker_pattern_shape=[visual.style(r["series"])[3] for r in group],
                        customdata=[r["traces"] for r in group],
                        hovertemplate="%{x}<br>%{y:,.3f} ms<br>Trazas %{customdata}<extra>%{fullData.name}</extra>")
        fig.update_layout(barmode="stack")
        fig.update_yaxes(title="Media de latencia interna (ms)")
        visual.chart(fig, "performance-stages", "Tiempo interno por etapa")
        st.caption("Las franjas se asignan una vez. Red/API y validación tienen prioridad sobre la etapa que las contiene. "
                   "La suma equivale al tiempo medio de backend de las trazas disponibles.")
        table(values, "CSV · etapas del backend", "performance-stages-csv")
    else:
        st.info("No hay trazas internas para calcular la distribución por etapa.")
    calls = [{**{k: row[k] for k in ("series", "ticket_id", "strategy", "provider")},
              "stage": STAGES.get(call["stage"], call["stage"]), "model": call["model"],
              "latency": milliseconds(call["duration_ns"])} for row in eligible for call in row["final_calls"]]
    records = [dict(series=series, stage=stage, model=model, **distribution(c["latency"] for c in group))
               for (series, stage, model), group in group_by(calls, "series", "stage", "model").items()]
    if records:
        visual.bars([r | {"call": f"{r['stage']} · {r['model']}", "n": r["samples"]} for r in records],
                    "call", "p50", "performance-provider", "P50 medido de cada llamada al proveedor", y_title="ms")
        table(records, "CSV · llamadas al proveedor", "performance-provider-csv")


def performance(rows, stats, visual, ctx):
    scope = st.radio("Unidad de medición", ["Resultado final por ticket", "Todos los intentos HTTP registrados"],
                     horizontal=True, key="latency-unit")
    unit = "attempts" if scope.startswith("Todos") else "final"
    records = list(latency_records(rows, ctx["successful"], unit))
    st.caption(f"{len(records)} observaciones con tiempo. "
               f"{'Solo intentos exitosos.' if ctx['successful'] else 'Incluye intentos fallidos con tiempo registrado.'}")
    if not records:
        st.info("La selección no contiene latencias medidas.")
        return
    distributions = {key: distribution(item["latency"] for item in group) for key, group in group_by(records, "series").items()}
    mode = st.radio("Vista de rendimiento", ["Resumen", "Distribución", "Etapas y llamadas", "Traza", "Factores", "Evolución"],
                    horizontal=True, key="perf-view")
    if mode == "Resumen":
        aggregates = [{"series": name, "statistic": metric, "ms": data[key], "n": data["samples"]}
                      for name, data in distributions.items()
                      for key, metric in (("mean", "Media"), ("p50", "P50"), ("p90", "P90"), ("p95", "P95"), ("p99", "P99"))]
        visual.bars(aggregates, "statistic", "ms", "performance-percentiles", "Latencia por configuración", y_title="ms")
        percentile_note([item["samples"] for item in distributions.values()])
        table(aggregates, "CSV · percentiles", "performance-percentiles-csv")
        model_rows = [r | {"model": f"{r['extractor']} / {r['classifier']}", "samples": distributions[r["series"]]["samples"],
                           "p50": distributions[r["series"]]["p50"]}
                      for r in stats if r["series"] in distributions]
        heat = [dict(architecture=strategy, model=model, p50=group[0]["p50"], n=group[0]["samples"])
                for (strategy, model), group in group_by(model_rows, "strategy", "model").items() if len(group) == 1]
        if len(heat) < len(model_rows):
            st.caption("Se omiten celdas compartidas por varias configuraciones. Filtra por experimento para inspeccionarlas.")
        visual.heatmap(heat, "architecture", "model", "p50", "performance-map", "P50 por modelo y arquitectura (ms)", format=",.1f")
        table(model_rows, "CSV · comparación por modelo", "performance-map-csv")
    elif mode == "Distribución":
        kind = st.radio("Distribución de latencia", ["ECDF", "Boxplot", "Violín", "Histograma"], horizontal=True)
        visual.distribution(records, "latency", "performance-distribution", f"{kind} de latencia", kind, "Latencia (ms)")
        table(records, "CSV · latencias", "performance-distribution-csv")
    elif mode == "Etapas y llamadas":
        st.caption("Las trazas y llamadas de esta vista corresponden a los intentos finales.")
        stage_chart(rows, visual, ctx["successful"])
    elif mode == "Traza":
        options = [row for row in rows if row["trace"].get("spans") and (not ctx["successful"] or row["status"] == "ok")]
        if options:
            index = st.selectbox("Intento final", range(len(options)),
                                 format_func=lambda i: f"{options[i]['ticket_id']} · {options[i]['series']} · rep. {options[i]['repetition']}")
            waterfall(visual, options[index], "performance-waterfall")
        else:
            st.info("No hay trazas para el alcance seleccionado.")
    elif mode == "Factores":
        factors = {"products": "Productos anotados", "image_kb": "Tamaño de imagen (kB)", "resolution_mp": "Resolución (MP)",
                   "input_tokens": "Tokens de entrada", "output_tokens": "Tokens de salida"}
        available = [field for field in factors if any(r[field] is not None for r in records)]
        if available:
            field = st.selectbox("Factor de latencia", available, format_func=factors.get)
            visual.scatter(records, field, "latency", "performance-factors", f"Latencia y {factors[field].lower()}",
                           factors[field], "Latencia (ms)", y_format=FORMATS["ms"])
            table([row for row in records if row[field] is not None], "CSV · factores de latencia", "performance-factors-csv")
    else:
        temporal = [row | {"date": pd.to_datetime(row["date"], unit="ns", utc=True).tz_convert("Europe/Madrid")}
                    for row in records if row["date"] is not None]
        visual.scatter(temporal, "date", "latency", "performance-trend", "Latencia en el tiempo", "Hora de Madrid",
                       "Latencia (ms)", lines=True, y_format=FORMATS["ms"])
        table(temporal, "CSV · evolución", "performance-trend-csv")
    if any(row["trace"].get("spans") for row in rows):
        telem = []
        for row in rows:
            for span in row["trace"].get("spans", []):
                if span["name"] != "provider":
                    continue
                attrs = span["attributes"]
                for key, factor, label in (("ttft_ns", 1e6, "TTFT (ms)"),
                                           ("generation_tokens_per_second", 1, "Generación (tokens/s)")):
                    measured = attrs.get(key)
                    if isinstance(measured, (int, float)) and not isinstance(measured, bool):
                        telem.append({"series": row["series"], "metric": label, "value": measured / factor})
        if telem:
            table(telem, "CSV · telemetría de generación", "performance-generation")
        else:
            st.caption("TTFT y velocidad de generación carecen de instrumentación en las trazas seleccionadas.")
