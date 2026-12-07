"""Overview and views reused by Architecture Lab and Economics."""

import plotly.graph_objects as go
import streamlit as st

from dashboard.data import UNKNOWN
from dashboard.stats import cluster_intervals, frontier, group_by, method, paired
from dashboard.visual import FORMATS, STATUS, number, table

KPI = (
    ("P50", "p50", " ms", "latency_n", False, 1), ("P95", "p95", " ms", "latency_n", False, 1),
    ("F1 extracción", "extraction_f1", "", "f1_d", True, 3),
    ("Subcategoría", "categorization", "", "category_d", True, 3),
    ("Coste medio", "cost", " USD", "rated_runs", False, 6),
    ("Éxito", "success", "", "runs", True, 3),
)


def percentile_note(counts):
    if any(n < 100 for n in counts if n):
        st.caption("Percentiles por rango más próximo. P95 es inestable con menos de 20 observaciones y P99 con menos de 100; "
                   "pueden coincidir con el máximo. Consulta n antes de comparar.")


def pareto_chart(rows, stats, visual, x, key, *, y="extraction_f1"):
    y_title = "Subcategorías correctas" if y == "categorization" else "F1 de extracción"
    relevant = [row for row in stats if row.get(x) is not None and row.get(y) is not None]
    compatibility = {method(row)[:-1] for row in rows if row["series"] in {point["series"] for point in relevant}
                     and row["score"] is not None}
    versions = {row["ground_truth"] for row in rows if row["series"] in {point["series"] for point in relevant}
                and row["ground_truth"] != UNKNOWN}
    optimal = frontier(relevant, x, y) if len(compatibility) <= 1 and len(versions) <= 1 else None
    label = "P50 (ms)" if x == "p50" else "Coste estimado por ticket (USD)"
    visual.scatter(relevant, x, y, key, f"{label} y {y_title.lower()}", label, y_title, optimal=optimal,
                   y_format=".2%" if y == "categorization" else ".3f", x_format=FORMATS["ms" if x == "p50" else "USD"])
    if relevant and optimal is None:
        st.caption("Frontera oculta para cohortes con métodos o versiones del ground truth distintos.")
    if relevant:
        table([{k: row[k] for k in ("series", x, y, "runs", "images", "latency_n", "rated_runs",
                                    "f1_d", "category_d")} for row in relevant], "CSV · Pareto", f"{key}-csv")


def deltas(rows, visual, ctx, prefix):
    st.subheader("Mejora frente al baseline")
    if ctx["baseline"] is None:
        st.caption("Selecciona el baseline en los filtros globales.")
        return
    metric = st.selectbox("Métrica emparejada", ["Latencia", "Coste estimado", "F1 de extracción", "Subcategoría"],
                          key=f"{prefix}-paired-metric")
    values = paired(rows, ctx["baseline"], metric, ctx["successful"])
    if not values:
        st.info("No hay imágenes emparejadas con observaciones y metodología compatibles.")
        return
    title = "Mejora relativa (%)" if metric in {"Latencia", "Coste estimado"} else "Mejora absoluta (puntos porcentuales)"
    fig = go.Figure()
    for row in values:
        value = row["improvement"]
        low, high = row["low"], row["high"]
        color = STATUS["success"] if value >= 0 else STATUS["error"]
        _, _, _, pattern = visual.style(row["series"])
        errors = dict(type="data", symmetric=False, array=[max(0, high - value)],
                      arrayminus=[max(0, value - low)]) if low is not None else None
        fig.add_bar(y=[row["series"]], x=[value], name=row["series"], orientation="h",
                    marker_color=color, marker_pattern_shape=pattern, error_x=errors, customdata=[row["images"]],
                    hovertemplate="%{x:+.2f}<br>Imágenes emparejadas %{customdata}<extra>%{y}</extra>")
    fig.update_xaxes(title=title)
    visual.chart(fig, f"{prefix}-paired", title, legend=False)
    st.caption("Mediana de las mejoras por imagen. Se agrupan las repeticiones antes de comparar. "
               "IC del 95 % con bootstrap por imagen desde ocho imágenes comunes. En coste, ambas cohortes deben usar la misma tarifa.")
    table(values, "CSV · comparaciones emparejadas", f"{prefix}-paired-csv")


def radar(stats, visual):
    available = [field for _, field, _, _, _, _ in KPI if any(row[field] is not None for row in stats)]
    if len(available) < 3:
        st.info("Se necesitan al menos tres métricas con datos para el radar.")
        return
    ordered = [spec for spec in KPI if spec[1] in available]
    reference = {field: min(row[field] for row in stats if row[field] is not None)
                 for _, field, _, _, higher, _ in ordered if not higher}
    fig = go.Figure()
    theta = [label for label, *_ in ordered]
    for row in stats:
        normalized, raw = [], []
        for _, field, _, denom, higher, _ in ordered:
            value = row[field]
            if higher or value is None:
                normalized.append(value)
            elif value == 0:
                normalized.append(1)
            else:
                normalized.append(reference[field] / value)
            raw.append([value, row[denom]])
        color, symbol, dash, _ = visual.style(row["series"])
        fig.add_scatterpolar(r=[*normalized, normalized[0]], theta=[*theta, theta[0]], name=row["series"],
                             customdata=[*raw, raw[0]], mode="lines+markers", marker=dict(color=color, symbol=symbol),
                             line=dict(color=color, dash=dash), hovertemplate=(
                                 "%{theta}<br>Normalizado %{r:.3f}<br>Valor %{customdata[0]}<br>n = %{customdata[1]}"
                                 "<extra>%{fullData.name}</extra>"))
    fig.update_polars(radialaxis=dict(range=[0, 1], gridcolor=visual.grid), angularaxis=dict(gridcolor=visual.grid),
                      bgcolor=visual.panel)
    visual.chart(fig, "overview-radar", "Perfil normalizado", height=430)
    st.caption("F1, subcategoría y éxito conservan su escala de 0 a 1. Para latencia y coste se divide el mejor "
               "valor disponible por el de cada configuración. Si el mínimo es cero, los ceros obtienen 1 y los positivos 0.")


def overview(rows, stats, visual, ctx):
    columns = st.columns(3)
    for i, (label, field, suffix, denominator, higher, digits) in enumerate(KPI):
        eligible = [row for row in stats if row[field] is not None]
        best = (max if higher else min)(eligible, key=lambda row: row[field]) if eligible else None
        with columns[i % 3]:
            value = best[field] if best else None
            if field in {"categorization", "success"} and value is not None:
                shown = f"{value:.1%}"
            else:
                shown = number(value, suffix, digits)
            st.metric(label, shown)
            if best:
                st.caption(f"{best['profile']} · n = {best[denominator]}")
    percentile_note([row["latency_n"] for row in stats])
    st.subheader("Comparación de configuraciones")
    st.caption("Los indicadores de calidad usan tickets completos. Las evaluaciones originales sin cobertura anotada "
               "aparecen identificadas en la tabla. El denominador de F1 suma líneas de referencia y predichas.")
    cols = {"series": "Configuración", "strategy": "Arquitectura", "extractor": "Modelo de extracción",
            "classifier": "Modelo de clasificación", "workload": "Trabajo", "runs": "Ejecuciones", "images": "Imágenes",
            "latency_n": "n latencias", "p50": "P50 (ms)", "p95": "P95 (ms)", "quality_scope": "Cobertura de calidad",
            "extraction_f1": "F1", "f1_n": "2 × emparejados", "f1_d": "n F1",
            "categorization": "Exactitud de subcategoría", "category_n": "Subcategorías correctas",
            "category_d": "Subcategorías verificables", "cost": "USD por ticket", "rated_runs": "Tickets con coste",
            "success": "Tasa de éxito", "successes": "Éxitos"}
    table([{name: row[field] for field, name in cols.items()} for row in stats], "CSV · configuración", "overview-summary")
    with st.expander("Intervalos de confianza del 95 %"):
        st.caption("Bootstrap por imagen, manteniendo juntas sus repeticiones. Se requieren ocho imágenes con datos por métrica.")
        table(list(cluster_intervals(rows, ctx["successful"])), "CSV · intervalos", "overview-ci")
    kind = st.radio("Visualización comparativa", ["Radar", "Pareto de latencia", "Pareto de coste", "Burbujas", "Mapa de calor"],
                    horizontal=True, key="overview-chart")
    if kind == "Radar":
        radar(stats, visual)
    elif kind in {"Pareto de latencia", "Pareto de coste"}:
        metric = st.radio("Calidad", ["F1", "Subcategoría"], horizontal=True, key="overview-quality")
        pareto_chart(rows, stats, visual, "p50" if kind.endswith("latencia") else "cost", "overview-pareto",
                     y="extraction_f1" if metric == "F1" else "categorization")
    elif kind == "Burbujas":
        data = [row | {"Tickets con coste": row["rated_runs"]} for row in stats if row["cost"] is not None]
        visual.scatter(data, "cost", "extraction_f1", "overview-bubble", "Coste, calidad y tamaño de muestra",
                       "Coste por ticket (USD)", "F1 de extracción", size="Tickets con coste", x_format=FORMATS["USD"])
    else:
        available = {"F1 de extracción": ("extraction_f1", "f1_d"), "Subcategoría": ("categorization", "category_d"),
                     "Éxito": ("success", "runs"), "P50": ("p50", "latency_n")}
        metrics = st.multiselect("Métricas", list(available), default=list(available)[:3])
        data = [dict(series=row["series"], metric=label, value=row[available[label][0]], n=row[available[label][1]])
                for row in stats for label in metrics if label != "P50"]
        if data:
            visual.heatmap(data, "metric", "series", "value", "overview-map", "Calidad y fiabilidad", format=".2%")
        if "P50" in metrics:
            visual.heatmap([dict(series=r["series"], metric="P50", value=r["p50"], n=r["latency_n"]) for r in stats],
                           "metric", "series", "value", "overview-p50-map", "P50 en milisegundos", format=".1f")
        table(data + ([dict(series=r["series"], metric="P50", value=r["p50"], n=r["latency_n"]) for r in stats]
                      if "P50" in metrics else []), "CSV · mapa de calor", "overview-heatmap")
    deltas(rows, visual, ctx, "overview")
