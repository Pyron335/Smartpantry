"""Observe estimated usage cost and project ticket volume."""

from collections import Counter

import plotly.graph_objects as go
import streamlit as st

from dashboard.data import TOKENS
from dashboard.overview import pareto_chart
from dashboard.stats import STAGES, cost_components, economic_efficiency, group_by, price_card
from dashboard.visual import FORMATS, STAGE_COLORS, table

TOKEN_LABELS = dict(input_tokens="Entrada", output_tokens="Salida", reasoning_tokens="Razonamiento", cached_tokens="Caché")
COMPONENTS = {"Entrada": "#3B82F6", "Salida": "#14B8A6", "Razonamiento": "#8B5CF6",
              "Caché": "#D97706", "Escritura de caché": "#B45309"}


def call_totals(rows):
    costs, split, usage = [], [], []
    for series, group in group_by(rows, "series").items():
        calls = [call for row in group for call in row["calls"]]
        for (stage, provider, model), items in group_by(calls, "stage", "provider", "model").items():
            priced = [call["usd"] for call in items if call["usd"] is not None]
            label = STAGES.get(stage, stage)
            costs.append(dict(series=series, stage=label, provider=provider, model=model, calls=len(items),
                              priced_calls=len(priced), usd=sum(priced) if priced else None))
            for key in TOKENS:
                known = [call[key] for call in items if call[key] is not None]
                usage.append(dict(series=series, stage=label, provider=provider, model=model, token=TOKEN_LABELS[key],
                                  tokens=sum(known) if known else None, n=len(known), calls=len(items)))
        plans = {}
        breakdown = Counter()
        known = 0
        for row in group:
            card = row["pricing"]
            if card is None:
                continue
            key = row["experiment"]
            if key not in plans:
                plans[key] = price_card(card)
            for call in row["calls"]:
                parts = cost_components(call, plans[key])
                if parts is not None:
                    known += 1
                    breakdown.update(parts)
        for token, value in breakdown.items():
            split.append(dict(series=series, token=token, usd=value, n=known, calls=len(calls)))
    return costs, split, usage


def stack(visual, records, column, colors, key, title):
    valid = [row for row in records if row["usd"] is not None]
    if not valid:
        st.info("No hay datos de facturación o uso para esta vista.")
        return
    fig = go.Figure()
    for part, group in group_by(valid, column).items():
        fig.add_bar(x=[r["series"] for r in group], y=[r["usd"] for r in group], name=part, marker_color=colors.get(part),
                    marker_pattern_shape=[visual.style(r["series"])[3] for r in group],
                    customdata=[[r.get("n", r.get("priced_calls")), r["calls"], r.get("model", ""),
                                 r.get("provider", "")] for r in group],
                    hovertemplate="%{x}<br>%{y:$.7f}<br>n = %{customdata[0]}/%{customdata[1]}"
                                  "<br>%{customdata[2]} %{customdata[3]}<extra>%{fullData.name}</extra>")
    fig.update_layout(barmode="stack")
    fig.update_yaxes(tickformat=FORMATS["USD"])
    visual.chart(fig, key, title)


def economics(rows, stats, visual, ctx):
    st.caption("Coste estimado en USD con el consumo registrado y la tarifa del experimento. "
               "SQLite no contiene facturas. Un precio desconocido permanece vacío; cero indica un coste calculable de cero.")
    priced = [row for row in rows if row["usd"] is not None]
    metrics = st.columns(3)
    metrics[0].metric("Tickets con estimación", f"{len(priced)} / {len(rows)}")
    metrics[1].metric("Estimación total", f"{sum(r['usd'] for r in priced):.6f} USD" if priced else "—")
    metrics[2].metric("Tickets con factura vinculada", "—")
    mode = st.radio("Vista económica", ["Por ticket", "Etapas y tokens", "Eficiencia", "Factores y Pareto", "Simulador"],
                    horizontal=True, key="cost-mode")
    if mode == "Por ticket":
        view = [{k: row[k] for k in ("series", "provider", "ticket_id", "usd", "products", "image_kb")} for row in priced]
        visual.bars([r | {"metric": "Media", "n": r["rated_runs"]} for r in stats],
                    "metric", "cost", "cost-mean", "Coste medio estimado por ticket", y_title="USD", y_format=FORMATS["USD"])
        table([{k: r[k] for k in ("series", "runs", "rated_runs", "cost", "cost_total")} for r in stats],
              "CSV · coste por configuración", "cost-mean-csv")
        if view:
            visual.distribution(view, "usd", "cost-distribution", "Distribución del coste estimado", "Boxplot", "USD por ticket")
            table(view, "CSV · coste por ticket", "cost-by-ticket")
        models = [r | {"binding": f"{r['extractor']} / {r['classifier']}", "n": r["rated_runs"]} for r in stats]
        heat = [g[0] for g in group_by(models, "strategy", "binding").values() if len(g) == 1]
        if len(heat) < len(models):
            st.caption("Filtra por experimento para desambiguar las celdas compartidas por varias configuraciones.")
        visual.heatmap(heat, "strategy", "binding", "cost", "cost-map", "Coste medio por modelo y arquitectura", format=FORMATS["USD"])
    elif mode == "Etapas y tokens":
        calls, parts, tokens = call_totals(rows)
        st.caption("Los totales por etapa incluyen las llamadas de reintentos HTTP que tienen observaciones. "
                   "Una etapa con cobertura parcial muestra el subtotal conocido.")
        stack(visual, calls, "stage", STAGE_COLORS, "cost-stages", "Estimación por etapa")
        table(calls, "CSV · coste por etapa", "cost-stages-csv")
        if parts:
            stack(visual, parts, "token", COMPONENTS, "cost-components", "Coste estimado por componente de tarifa")
            table(parts, "CSV · coste por tipo de token", "cost-components-csv")
        st.caption("Los tipos de token reproducen los contadores del proveedor. Caché y razonamiento pueden ser "
                   "subconjuntos de otros contadores según la API. El reparto de coste solo se muestra si concilia con el total.")
        summaries = []
        for (series, token), group in group_by(tokens, "series", "token").items():
            valid = [row for row in group if row["tokens"] is not None]
            summaries.append(dict(series=series, token=token, tokens=sum(row["tokens"] for row in valid) if valid else None,
                                  n=sum(row["n"] for row in group), calls=sum(row["calls"] for row in group)))
        visual.bars(summaries, "token", "tokens", "cost-token-usage", "Consumo registrado por tipo de token", y_title="Tokens")
        table(tokens, "CSV · tokens por etapa", "cost-tokens-csv")
    elif mode == "Eficiencia":
        st.caption("El coste por producto usa tickets con coste conocido. Los cocientes de calidad usan solo tickets completos "
                   "con coste y evaluación. Correcto exige extracción y subcategoría correctas en campos verificables.")
        indicators = [{"series": series, **economic_efficiency(group)} for series, group in group_by(rows, "series").items()]
        table(indicators, "CSV · economía unitaria", "cost-efficiency")
        values = [dict(series=r["series"], metric=label, usd=r[label], n=r[denom])
                  for r in indicators for label, denom in (("USD / producto extraído", "extracted"),
                                                          ("USD / producto correcto", "extracted_and_classified"),
                                                          ("USD / ticket perfecto", "perfect"))]
        visual.bars(values, "metric", "usd", "cost-efficiency-bars", "Coste por resultado", y_title="USD", y_format=FORMATS["USD"])
    elif mode == "Factores y Pareto":
        factors = {"image_kb": "Tamaño de imagen (kB)", "products": "Productos anotados"}
        factor = st.radio("Factor de coste", list(factors), format_func=factors.get, horizontal=True)
        view = [{k: r[k] for k in ("series", "ticket_id", "usd", factor)} for r in priced if r[factor] is not None]
        visual.scatter(view, factor, "usd", "cost-factor", "Coste estimado por factor", factors[factor], "USD por ticket",
                       y_format=FORMATS["USD"])
        table(view, "CSV · factores de coste", "cost-factor-csv")
        metric = st.radio("Indicador de calidad", ["extraction_f1", "categorization"],
                          format_func={"extraction_f1": "F1 de extracción", "categorization": "Exactitud de subcategoría"}.get,
                          horizontal=True)
        pareto_chart(rows, stats, visual, "cost", "cost-pareto", y=metric)
    else:
        volume = st.number_input("Tickets por volumen", min_value=1, max_value=100_000_000, value=10_000, step=100)
        table([dict(Configuración=r["series"], Tickets=volume, n=r["rated_runs"],
                    Coste_estimado_USD=r["cost"] * volume if r["cost"] is not None else None) for r in stats],
              "CSV · proyección", "cost-projection")
        st.caption("Proyección lineal basada en el coste medio estimado. No incluye descuentos por volumen, "
                   "cambios de tarifas ni supuestos sobre tickets sin observación.")
