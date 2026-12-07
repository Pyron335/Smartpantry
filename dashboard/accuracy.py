"""Accuracy views computed from the recorded evaluator scores."""

from collections import Counter

import plotly.graph_objects as go
import streamlit as st

from benchmarks.evaluator import ratio
from dashboard.data import UNKNOWN, annotate, applicable
from dashboard.stats import FIELD_LABELS, category_observations, consistency, group_by, summarize_quality
from dashboard.visual import STATUS, table


def rate_record(series, name, pair):
    n, total = pair
    return {"series": series, "metric": name, "rate": ratio(n, total), "numerator": n if total else None,
            "denominator": total}


def quality_report(rows, visual, workload, completeness):
    metrics, fields, coverage, cat, perfect = [], [], [], [], []
    for series, group in group_by(rows, "series").items():
        score = summarize_quality(group)
        counts = score["counts"]
        if counts["evaluated"] == 0:
            continue
        if workload != "Clasificación aislada":
            selected = ("recall",) if completeness == "Parcial" else ("precision", "recall", "f1")
            metrics.extend(rate_record(series, field, score[field]) for field in selected)
            fields.extend(rate_record(series, FIELD_LABELS[field], score["fields"][field]) |
                          {"No verificables": score["unverifiable"][field], "Ambiguos": score["ambiguous"][field]}
                          for field in FIELD_LABELS if field not in {"category", "subcategory"})
            coverage.append({"series": series, "Evaluaciones": counts["evaluated"], "Referencia": counts["expected"],
                             "Predichos": counts["predicted"], "Asociados": counts["matched"], "Omitidos": counts["omitted"],
                             "Sin correspondencia": counts["unjudged_extra"] if completeness == "Parcial" else counts["invented"]})
        if workload != "Extracción aislada":
            for field in ("category", "subcategory"):
                cat.append(rate_record(series, f"{FIELD_LABELS[field]} · global", score["fields"][field]) |
                           {"No verificables": score["unverifiable"][field], "Ambiguos": score["ambiguous"][field]})
                if workload != "Clasificación aislada":
                    cat.append(rate_record(series, f"{FIELD_LABELS[field]} · condicionada", score["conditional"][field]))
        if completeness != "Parcial":
            perfect.append(rate_record(series, "Ticket perfecto", score["perfect"]))
    if metrics:
        visual.bars(metrics, "metric", "rate", "accuracy-prf", "Extracción de líneas", y_format=".0%")
        table(metrics, "CSV · precision, recall y F1", "accuracy-prf-csv")
        visual.bars(fields, "metric", "rate", "accuracy-fields", "Exactitud de los campos", y_format=".0%")
        table(fields, "CSV · campos verificables", "accuracy-fields-csv")
    if coverage:
        fig = go.Figure()
        for field, color in (("Asociados", STATUS["success"]), ("Omitidos", STATUS["error"]),
                             ("Sin correspondencia", STATUS["warning"])):
            fig.add_bar(x=[r["series"] for r in coverage], y=[r[field] for r in coverage], name=field, marker_color=color,
                        offsetgroup="predicciones" if field == "Sin correspondencia" else "referencia",
                        marker_pattern_shape=[visual.style(r["series"])[3] for r in coverage],
                        customdata=[[r["Referencia"], r["Predichos"], r["Evaluaciones"]] for r in coverage],
                        hovertemplate="%{x}<br>%{y} líneas<br>Referencia %{customdata[0]}<br>Predichos %{customdata[1]}"
                                      "<br>Tickets evaluados %{customdata[2]}<extra>%{fullData.name}</extra>")
        fig.update_layout(barmode="stack")
        visual.chart(fig, "accuracy-coverage", "Asociaciones, omisiones y predicciones sin correspondencia")
        st.caption("Las predicciones sin correspondencia de tickets parciales quedan sin juzgar. "
                   "Una predicción sin pareja puede deberse al emparejamiento o al etiquetado.")
        table(coverage, "CSV · cobertura", "accuracy-coverage-csv")
    if cat:
        visual.bars(cat, "metric", "rate", "accuracy-category", "Exactitud de categoría y subcategoría", y_format=".0%")
        st.caption("Global usa las etiquetas verificables de la referencia. Condicionada usa las líneas con extracción correcta "
                   "en los campos verificables y excluye las asignaciones ambiguas que podrían cambiar la corrección.")
        table(cat, "CSV · categorización", "accuracy-category-csv")
    if perfect:
        visual.bars(perfect, "metric", "rate", "accuracy-perfect", "Tickets perfectos", y_format=".0%")
        table(perfect, "CSV · tickets perfectos", "accuracy-perfect-csv")


def confusion_view(rows, visual):
    selected = st.selectbox("Configuración", sorted({row["series"] for row in rows}), key="confusion-series")
    group = [row for row in rows if row["series"] == selected]
    catalogs = {row["version"].get("catalog_sha256") for row in group}
    if len(catalogs) > 1:
        st.warning("Hay más de una versión de catálogo en la configuración seleccionada.")
    level = st.radio("Nivel de catálogo", ["category", "subcategory"],
                     format_func=FIELD_LABELS.get, horizontal=True)
    pairs, labels, scores = category_observations(group, level)
    if not pairs:
        st.info("No hay asignaciones con etiquetas determinadas para esta matriz.")
        return
    def label(key):
        return f"{labels[key]} ({key})" if key in labels else key
    support = Counter()
    for (expected, observed), count in pairs.items():
        support[expected] += count
        if observed != expected:
            support[observed] += count
    visible = st.slider("Máximo de etiquetas en la matriz", 4, max(5, len(support)), min(20, max(5, len(support))))
    included = {key for key, _ in support.most_common(visible)}
    display = [{"expected": label(a), "observed": label(b), "count": n, "n": sum(pairs.values())}
               for (a, b), n in pairs.items()]
    axis = {key: label(key) for key in included}
    actual_codes = sorted({a for a, _ in pairs if a in included}, key=axis.get)
    observed_codes = sorted({b for _, b in pairs if b in included}, key=axis.get)
    matrix = [{"expected": label(a), "observed": label(b), "count": pairs[a, b], "n": sum(pairs.values())}
              for a in actual_codes for b in observed_codes]
    visual.heatmap(matrix, "observed", "expected", "count", "accuracy-confusion", "Referencia × predicción", format="d")
    table(display, "CSV · matriz de confusión completa", "accuracy-confusion-csv")
    per_class = [{"Etiqueta": label(code), **data, "Soporte": data["tp"] + data["fn"]} for code, data in scores.items()]
    table(sorted(per_class, key=lambda item: (-item["Soporte"], item["Etiqueta"])),
          "CSV · F1 y soporte por etiqueta", "accuracy-support")
    st.caption("La matriz excluye etiquetas de referencia no verificables y asignaciones sin una etiqueta predicha inequívoca. "
               "El CSV incluye las etiquetas que quedan fuera del límite visual.")
    failures = [r for r in display if r["observed"] != r["expected"]]
    if failures:
        failures.sort(key=lambda row: -row["count"])
        cumulative, total = 0, sum(row["count"] for row in failures)
        for row in failures:
            cumulative += row["count"]
            row["cumulative"] = cumulative / total
            row["error"] = f"{row['expected']} → {row['observed']}"
        visible_errors = failures[:15]
        fig = go.Figure(go.Bar(x=[r["error"] for r in visible_errors], y=[r["count"] for r in visible_errors],
                               name="Errores", marker_color=STATUS["error"]))
        fig.add_scatter(x=[r["error"] for r in visible_errors], y=[r["cumulative"] for r in visible_errors],
                        yaxis="y2", name="Proporción acumulada", mode="lines+markers", line_color=visual.ink)
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", range=[0, 1], tickformat=".0%"))
        visual.chart(fig, "accuracy-errors", f"Pareto de errores de categorización · {total} observaciones", height=470)
        table(failures, "CSV · clasificación de errores", "accuracy-errors-csv")


def accuracy_factors(rows, visual, workload):
    metrics = {"recall": "Recall de extracción", "f1": "F1 de extracción", "subcategory": "Exactitud de subcategoría"}
    if workload == "Clasificación aislada":
        allowed = ["subcategory"]
    elif workload == "Extracción aislada":
        allowed = ["recall", "f1"]
    else:
        allowed = list(metrics)
    chosen = st.selectbox("Indicador", allowed, format_func=metrics.get)
    fields = {"supermarket": "Supermercado", "products": "Número de productos", "difficulty": "Dificultad"}
    field = st.selectbox("Factor de calidad", list(fields), format_func=fields.get)
    values = []
    for (series, segment), group in group_by(rows, "series", field).items():
        if segment in {None, UNKNOWN}:
            continue
        score = summarize_quality(group)
        numer, denom = score["fields"][chosen] if chosen == "subcategory" else score[chosen]
        values.append(dict(series=series, segment=segment, rate=ratio(numer, denom), n=denom, evaluated=score["counts"]["evaluated"]))
    if field == "supermarket":
        visual.heatmap(values, "segment", "series", "rate", "accuracy-market", f"{metrics[chosen]} por supermercado", format=".2%")
    elif field == "products":
        visual.scatter(values, "segment", "rate", "accuracy-products", f"{metrics[chosen]} por longitud",
                       "Número de productos", metrics[chosen], y_format=".2%")
    else:
        visual.bars(values, "segment", "rate", "accuracy-difficulty", f"{metrics[chosen]} por dificultad", y_format=".0%")
    table(values, "CSV · factores de calidad", "accuracy-factors-csv")


def sensitivity(rows, ctx):
    snapshots = []
    for exp, group in group_by(rows, "experiment").items():
        known = [r for r in ctx["evaluations"] if applicable(ctx["experiments"][exp], r)]
        by_gt = group_by([record | {"gt": record["provenance"]["ground_truth_version"],
                                  "evaluator": record["provenance"]["evaluator_sha256"]} for record in known],
                         "gt", "evaluator")
        for (gt, evaluator), versions in by_gt.items():
            thresholds = {r["provenance"]["name_similarity"]: r for r in versions}
            if len(thresholds) < 2:
                continue
            for threshold, replay in sorted(thresholds.items()):
                for series, cohort in group_by(group, "series").items():
                    scored = [a for row in cohort if (a := annotate(row, replay))["evaluation_id"] == replay["id"]]
                    for completeness, stratum in group_by(scored, "completeness").items():
                        q = summarize_quality(stratum)
                        snapshots.append(dict(Configuración=series, Cobertura=completeness, Referencia=gt,
                                              Evaluador=evaluator, Umbral=threshold, n=q["counts"]["evaluated"],
                                              F1=ratio(*q["f1"]), Recall=ratio(*q["recall"])))
    if snapshots:
        table(snapshots, "CSV · sensibilidad de emparejamiento", "accuracy-sensitivity")
    else:
        st.caption("Sensibilidad pendiente: se necesitan reevaluaciones con distintos umbrales sobre las mismas respuestas, "
                   "etiquetas y versión del evaluador.")


def accuracy(rows, stats, visual, ctx):
    evaluated = [row for row in rows if row["score"] is not None]
    st.caption(f"{len(evaluated)} de {len(rows)} ejecuciones tienen evaluación.")
    if not evaluated:
        st.info("No existen puntuaciones para las fuentes seleccionadas.")
        return
    workload = st.radio("Trabajo evaluado", sorted({r["workload"] for r in evaluated}), horizontal=True, key="accuracy-workload")
    evaluated = [row for row in evaluated if row["workload"] == workload]
    sections = sorted({row["completeness"] for row in evaluated}, key=lambda v: {"Completo": 0, "Parcial": 1}.get(v, 2))
    completeness = st.radio("Cobertura evaluada", sections, horizontal=True, key="accuracy-completeness")
    evaluated = [row for row in evaluated if row["completeness"] == completeness]
    coverage = len({row["image_sha"] for row in evaluated})
    st.caption(f"{len(evaluated)} evaluaciones · {coverage} imágenes en este estrato.")
    if completeness == UNKNOWN:
        st.warning("La evaluación original no registró cobertura completa o parcial. Sus métricas siguen el cálculo original.")
    views = ["Métricas", "Factores", "Repeticiones y sensibilidad"]
    if workload != "Extracción aislada":
        views.insert(1, "Confusión y errores")
    mode = st.radio("Vista de calidad", views, horizontal=True)
    if mode == "Métricas":
        quality_report(evaluated, visual, workload, completeness)
    elif mode == "Confusión y errores":
        confusion_view(evaluated, visual)
    elif mode == "Factores":
        accuracy_factors(evaluated, visual, workload)
    else:
        st.subheader("Consistencia y concordancia exacta")
        st.caption("La comparación usa la huella estructurada de la predicción. Entre modelos se emparejan "
                   "imagen, repetición y experimento. Cada par cuenta una vez.")
        table(consistency(evaluated), "CSV · repeticiones", "accuracy-repeat")
        table(consistency(evaluated, between_models=True), "CSV · concordancia de modelos", "accuracy-agreement")
        sensitivity(evaluated, ctx)
