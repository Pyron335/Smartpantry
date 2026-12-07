"""Audit outcome, retry, validation, consistency, and throughput observations."""

from collections import Counter

import pandas as pd
import streamlit as st

from benchmarks.analytics import distribution, milliseconds
from benchmarks.evaluator import ratio
from dashboard.stats import consistency, group_by, observed_throughput, prediction_items
from dashboard.visual import table


def defects(rows):
    for series, group in group_by(rows, "series").items():
        attempts = [a for row in group for a in row["attempts"] if a["status"] not in {"running", "interrupted"}]
        calls = [c for row in group for c in row["calls"]]
        attributes = [span["attributes"] for attempt in attempts for span in attempt["trace"].get("spans", [])
                      if span["name"] == "json_validation"]
        statuses = [a["http_status"] for a in attempts if a["http_status"] is not None]
        provider_statuses = [call["http_status"] for call in calls if call["http_status"] is not None]
        provider_retries = [call["retries"] for call in calls if call["retries"] is not None]

        def flag_fraction(records, key, *, conditional=None):
            relevant = [row[key] for row in records if row.get(key) is not None and
                        (conditional is None or row.get(conditional) in (True, 1))]
            return sum(not value for value in relevant), len(relevant)

        valid_catalogs = {}
        invalid, checked = 0, 0
        for row in group:
            version = row["version_id"]
            if version not in valid_catalogs:
                valid_catalogs[version] = {sub["id"] for cat in row["catalog"] for sub in cat["subcategories"]}
            for item in prediction_items(row):
                category = item.get("subcategory_id")
                if category is not None and valid_catalogs[version]:
                    checked += 1
                    invalid += category not in valid_catalogs[version]
        truncated = [span["attributes"]["truncated"] for attempt in attempts for span in attempt["trace"].get("spans", [])
                     if span["name"] == "provider" and isinstance(span["attributes"].get("truncated"), bool)]
        items = {
            "Éxitos finales": (sum(row["status"] == "ok" for row in group), len(group)),
            "Errores HTTP del backend": (sum(code >= 400 for code in statuses), len(statuses)),
            "Errores HTTP del proveedor": (sum(code >= 400 for code in provider_statuses), len(provider_statuses)),
            "Timeout HTTP": (sum(a["status"] == "timeout" for a in attempts), len(attempts)),
            "Timeout del proveedor": (sum("timeout" in (c["error"] or "").lower() for c in calls), len(calls)),
            "Llamadas al proveedor con reintentos registrados": (sum(n > 0 for n in provider_retries), len(provider_retries)),
            "Ejecuciones con reintentos HTTP": (sum(any(a["number"] > 1 for a in r["attempts"]) for r in group), len(group)),
            "Intentos con JSON HTTP inválido": flag_fraction(attempts, "http_json_valid"),
            "Esquema HTTP inválido": flag_fraction(attempts, "http_schema_valid", conditional="http_json_valid"),
            "Respuestas del proveedor con JSON inválido": flag_fraction(attributes, "json_valid"),
            "Esquema del proveedor inválido": flag_fraction(attributes, "schema_valid", conditional="json_valid"),
            "Identificadores inválidos en la predicción final": (invalid, checked),
            "Truncaciones registradas": (sum(truncated), len(truncated)),
        }
        for label, (found, total) in items.items():
            yield {"series": series, "metric": label, "numerator": found if total else None,
                   "denominator": total, "rate": ratio(found, total)}


def http_status_rows(rows):
    """Report known HTTP codes separately for the backend and each observed provider."""
    for series, group in group_by(rows, "series").items():
        back = [attempt for row in group for attempt in row["attempts"]]
        upstream = group_by([call for row in group for call in row["calls"]], "provider")
        datasets = [("Backend", "", back), *(("Proveedor", provider, calls) for provider, calls in upstream.items())]
        for layer, provider, attempts in datasets:
            observed = Counter(attempt["http_status"] for attempt in attempts if attempt["http_status"] is not None)
            known = sum(observed.values())
            for code, count in sorted(observed.items()):
                yield dict(series=series, layer=layer, provider=provider, code=code, count=count, n=known,
                           attempts=len(attempts), metric=f"{layer} · {provider + ' · ' if provider else ''}HTTP {code}")


def reliability(rows, stats, visual, ctx):
    view = st.radio("Vista de fiabilidad", ["Resultados y validación", "Evolución de errores", "Carga y concurrencia", "Consistencia"],
                    horizontal=True, key="reliability-view")
    if view == "Resultados y validación":
        rates = list(defects(rows))
        visual.bars([r for r in rates if r["metric"] == "Éxitos finales"],
                    "metric", "rate", "reliability-success", "Tasa de éxito final", y_format=".0%")
        codes = list(http_status_rows(rows))
        rejected = Counter()
        for code in codes:
            if code["layer"] == "Proveedor" and code["code"] == 401:
                rejected[code["provider"]] += code["count"]
        if rejected:
            providers = ", ".join(f"{name} {count}" for name, count in sorted(rejected.items()))
            st.warning(f"Los proveedores devolvieron HTTP 401 en {sum(rejected.values())} llamadas ({providers}). "
                       "Consulta el código del backend en la tabla de respuestas.")
        if codes:
            errors = [record for record in codes if record["code"] >= 400]
            if errors:
                visual.bars(errors, "metric", "count", "reliability-http-codes",
                            "Códigos HTTP de error por capa", y_title="Respuestas")
            table(codes, "CSV · códigos HTTP de backend y proveedor", "reliability-http-codes-csv")
        failures = [r for r in rates if r["metric"] != "Éxitos finales"]
        with_data = sorted({r["metric"] for r in failures if r["denominator"]})
        if with_data:
            picked = st.multiselect("Indicadores de error visibles", with_data, default=with_data)
            visual.bars([r for r in failures if r["metric"] in picked], "metric", "rate", "reliability-errors",
                        "Errores y reintentos observados", y_format=".0%")
        table(rates, "CSV · tasas y disponibilidad", "reliability-rates")
        st.caption("El estado HTTP requiere un código registrado. El esquema se verifica tras validar el JSON. "
                   "Los IDs se contrastan con el catálogo de la versión y se limitan a etiquetas presentes en predicciones finales.")
        if not any(r["denominator"] for r in rates if r["metric"] == "Truncaciones registradas"):
            st.caption("Las trazas seleccionadas no registran truncación de forma explícita.")
        state_rows = [dict(series=series, status=state, n=n, scope=scope)
                      for series, cohort in group_by(rows, "series").items()
                      for scope, statuses in (("Resultado final", Counter(r["status"] for r in cohort)),
                                              ("Intentos HTTP", Counter(a["status"] for r in cohort for a in r["attempts"])))
                      for state, n in statuses.items()]
        table(state_rows, "CSV · estados por alcance", "reliability-statuses")
    elif view == "Evolución de errores":
        observations = []
        for row in rows:
            for attempt in row["attempts"]:
                if attempt["started_ns"] is not None and attempt["status"] not in {"running", "interrupted"}:
                    start = pd.to_datetime(attempt["started_ns"], unit="ns", utc=True).tz_convert("Europe/Madrid")
                    observations.append(dict(series=row["series"], bucket=start.floor("10min"), error=attempt["status"] != "ok"))
        recent = []
        for (series, stamp), items in group_by(observations, "series", "bucket").items():
            failed = sum(r["error"] for r in items)
            recent.append(dict(series=series, date=stamp, rate=failed / len(items), n=len(items), errors=failed))
        st.caption("Bloques de 10 minutos en hora de Madrid. Error es cualquier resultado HTTP registrado distinto de éxito.")
        visual.scatter(recent, "date", "rate", "reliability-trend", "Tasa de error en el tiempo", "Hora de Madrid",
                       "Intentos con error", lines=True, y_format=".2%")
        table(recent, "CSV · evolución de errores", "reliability-trend-csv")
    elif view == "Carga y concurrencia":
        samples = []
        entire = group_by(ctx["scope"], "series")
        load_rows = [row for row in rows if row["mode"] == "load"
                     and ctx["experiments"][row["experiment"]]["status"] == "complete"]
        for series, group in group_by(load_rows, "series").items():
            durations = distribution(milliseconds(row["latency_ns"]) for row in group
                                     if not ctx["successful"] or row["status"] == "ok")
            samples.append(dict(series=series, concurrency=group[0]["concurrency"], p50=durations["p50"],
                                n=durations["samples"], **observed_throughput(group, entire[series])))
        if not samples:
            st.info("Selecciona experimentos de carga finalizados para estudiar concurrencia y throughput.")
            return
        st.caption("El throughput usa ventanas monotónicas de lotes seleccionados íntegramente. "
                   "La latencia P50 conserva el filtro global de éxito.")
        visual.scatter(samples, "concurrency", "successful_per_second", "reliability-throughput",
                       "Throughput observado bajo carga", "Concurrencia configurada", "Éxitos por segundo")
        visual.scatter(samples, "concurrency", "p50", "reliability-concurrency", "Latencia frente a concurrencia",
                       "Concurrencia configurada", "P50 (ms)")
        table(samples, "CSV · concurrencia y throughput", "reliability-load-csv")
        active = {(row["experiment"], row["profile"]) for row in rows if row["mode"] == "load"}
        table([r for r in ctx["resources"] if (r["experiment"], r["architecture"]) in active],
              "CSV · recursos del proceso", "reliability-resources")
    else:
        results = consistency(rows)
        st.caption("Coincidencia exacta de huellas estructuradas entre repeticiones de la misma imagen y configuración.")
        visual.bars([r | {"metric": "Huellas idénticas", "n": r["pairs"]} for r in results],
                    "metric", "rate", "reliability-consistency", "Consistencia entre repeticiones", y_format=".0%")
        table(results, "CSV · consistencia", "reliability-consistency-csv")
