"""Inspect collection coverage and drill into the evidence for individual runs."""

from collections import Counter

import plotly.graph_objects as go
import streamlit as st

from benchmarks.analytics import milliseconds
from benchmarks.contracts import digest
from dashboard.data import UNKNOWN, decode, image_bytes
from dashboard.performance import waterfall
from dashboard.stats import FIELD_LABELS, details, group_by, prediction_items
from dashboard.visual import STAGE_COLORS, table


def unique_references(rows):
    return [items[0] for items in group_by(rows, "dataset_version", "ground_truth", "image_sha").values()]


def dataset_metadata(rows):
    return [{
        "ticket_id": row["ticket_id"], "supermarket": row["supermarket"], "products": row["products"],
        "width": row["entry"]["width"], "height": row["entry"]["height"], "size_bytes": row["entry"]["size_bytes"],
        "resolution_mp": row["resolution_mp"], "image_kb": row["image_kb"], "difficulty": row["difficulty"],
        "completeness": row["completeness"], "review": row["review"], "image_sha": row["image_sha"],
        "dataset_version": row["dataset_version"], "ground_truth": row["ground_truth"],
        "reference_hash": row["reference_hash"], "variant": row["entry"]["variant"],
    } for row in rows]


def distribution_chart(rows, field, visual, title, *, histogram=False):
    known = [row[field] for row in rows if row[field] is not None]
    if not known:
        st.info("Este atributo no tiene valores registrados.")
        return
    if histogram:
        fig = go.Figure(go.Histogram(x=known, marker_color=STAGE_COLORS["Extracción"],
                                     name=f"n={len(known)}", xbins=dict(size=1) if field == "products" else None,
                                     hovertemplate="%{x}<br>Imágenes %{y}<extra></extra>"))
    else:
        counts = Counter(known)
        fig = go.Figure(go.Bar(x=list(counts), y=list(counts.values()), marker_color=STAGE_COLORS["Extracción"],
                               hovertemplate="%{x}<br>Imágenes %{y}<extra></extra>"))
        fig.update_xaxes(categoryorder="total descending")
    fig.update_yaxes(title="Imágenes")
    visual.chart(fig, f"dataset-{field}", f"{title} · n={len(known)} de {len(rows)}", legend=False)


def catalog_view(rows, visual):
    catalogs = {}
    for row in rows:
        key = row["version"].get("catalog_sha256") or digest(row["catalog"])
        if row["catalog"]:
            catalogs[key] = row["catalog"]
    if not catalogs:
        st.info("No se guardó un catálogo para esta selección.")
        return
    key = st.selectbox("Versión del catálogo", sorted(catalogs))
    related = [row for row in rows if (row["version"].get("catalog_sha256") or digest(row["catalog"])) == key]
    versions = sorted({row["ground_truth"] for row in related if row["reference"] is not None})
    if not versions:
        st.info("La versión del catálogo no tiene referencias evaluables en la selección.")
        return
    selected = st.selectbox("Ground truth para la cobertura", versions)
    references = unique_references([r for r in related if r["ground_truth"] == selected and r["reference"] is not None])
    labels = Counter(item.get("subcategory_id") for row in references for item in row["reference"]["items"])
    records, ids, names, parents, sizes = [], [], [], [], []
    covered, all_leaves, mapped = 0, 0, 0
    for cat in catalogs[key]:
        parent = f"cat:{cat['id']}"
        cat_count = sum(labels[sub["id"]] for sub in cat["subcategories"])
        if cat_count:
            ids.append(parent)
            names.append(cat["name"])
            parents.append("")
            sizes.append(cat_count)
        for sub in cat["subcategories"]:
            n = labels[sub["id"]]
            all_leaves += 1
            covered += n > 0
            mapped += n
            records.append(dict(Categoría=cat["name"], Subcategoría=sub["name"], ID=sub["id"], Líneas=n))
            if n:
                ids.append(f"sub:{sub['id']}")
                names.append(sub["name"])
                parents.append(parent)
                sizes.append(n)
    st.metric("Subcategorías con ejemplos", f"{covered} / {all_leaves}")
    st.caption(f"{len(references)} imágenes con referencia · {mapped} de {sum(labels.values())} líneas con etiqueta del catálogo.")
    if ids:
        fig = go.Figure(go.Treemap(ids=ids, labels=names, parents=parents, values=sizes, branchvalues="total",
                                  marker=dict(colorscale="Blues", colors=sizes),
                                  hovertemplate="%{label}<br>%{value} líneas<extra></extra>"))
        visual.chart(fig, "dataset-treemap", "Categorías y subcategorías anotadas", height=510, legend=False)
    table(records, "CSV · cobertura del catálogo", "dataset-catalog-csv")


def dataset_explorer(rows, stats, visual, ctx):
    unique = unique_references(rows)
    records = dataset_metadata(unique)
    st.caption(f"{len(records)} registros de dataset y referencia · {len({r['image_sha'] for r in unique})} imágenes distintas. "
               "Se deduplican perfiles y repeticiones dentro de cada versión.")
    view = st.radio("Vista del dataset", ["Composición", "Catálogo y cobertura", "Imágenes", "Revisión y versiones"],
                    horizontal=True, key="dataset-view")
    if view == "Composición":
        distribution_chart(records, "supermarket", visual, "Supermercados")
        distribution_chart(records, "completeness", visual, "Cobertura de los tickets")
        distribution_chart(records, "products", visual, "Productos por ticket", histogram=True)
        table(records, "CSV · registros del dataset", "dataset-composition-csv")
    elif view == "Catálogo y cobertura":
        catalog_view(rows, visual)
    elif view == "Imágenes":
        distribution_chart(records, "resolution_mp", visual, "Resolución (MP)", histogram=True)
        distribution_chart(records, "image_kb", visual, "Tamaño de imagen (kB)", histogram=True)
        table(records, "CSV · características de las imágenes", "dataset-images-csv")
    else:
        versions = [dict(Dataset=dataset, Referencia=gt, Imágenes=len(entries),
                         Completas=sum(r["completeness"] == "Completo" for r in entries),
                         Parciales=sum(r["completeness"] == "Parcial" for r in entries),
                         Revisadas=sum(r["review"] == "Revisado" for r in entries))
                    for (dataset, gt), entries in group_by(records, "dataset_version", "ground_truth").items()]
        table(versions, "CSV · versiones y revisión", "dataset-versions")
        flags = []
        for row in unique:
            reference = row["reference"]
            if row["review"] != "Revisado" or reference is None:
                flags.append(dict(ticket_id=row["ticket_id"], state=row["review"], field="Referencia",
                                  reason="Referencia pendiente de validación" if reference else "Referencia no disponible"))
            if reference is None:
                continue
            for line, item in enumerate(reference["items"], 1):
                for reason in item.get("review_reasons", []):
                    flags.append(dict(ticket_id=row["ticket_id"], state=row["review"], field=f"Línea {line}", reason=reason))
                if item.get("needs_review") and not item.get("review_reasons"):
                    flags.append(dict(ticket_id=row["ticket_id"], state=row["review"], field=f"Línea {line}", reason="Marcada para revisión"))
            examples = (row["score"] or {}).get("fields", {})
            for field, counts in examples.items():
                if isinstance(counts, dict) and counts["unverifiable"]:
                    flags.append(dict(ticket_id=row["ticket_id"], state=row["review"], field=FIELD_LABELS.get(field, field),
                                      reason=f"{counts['unverifiable']} líneas sin valor verificable"))
        table(flags, "CSV · revisión de anotaciones", "dataset-review")


def differences(row):
    """Use stored evaluator evidence for differences, including uncertainty."""
    score = row["score"]
    if score is None:
        return [], [], []
    diff, omitted, extras = [], [], []
    used = set()
    catalog = {sub["id"]: sub["name"] for cat in row["catalog"] for sub in cat["subcategories"]}
    parents = {sub["id"]: cat["name"] for cat in row["catalog"] for sub in cat["subcategories"]}
    keys = {"name": "normalized_name", "quantity": "quantity", "weight_kg": "weight_kg", "unit_price": "unit_price",
            "line_total": "line_total", "subcategory": "subcategory_id", "measure": "measure", "category": "subcategory_id"}
    for line, expected, actual in details(row):
        number = line["expected_index"] + 1
        j = line["predicted_index"]
        if actual is None:
            omitted.append(dict(Línea=number, Producto=expected.get("normalized_name"), Importe=expected.get("line_total"),
                                Alternativas=[index + 1 for index in line.get("other_optimal_indices", [])]))
        else:
            used.add(j)
        fields = dict(line["fields"])
        if "counts" in score:
            fields.update({key: line[f"expected_{key}"] == line[f"predicted_{key}"]
                           for key in ("category", "subcategory") if f"expected_{key}" in line})
        for field, check in fields.items():
            raw_key = keys.get(field, field)
            expected_value, actual_value = expected.get(raw_key), (actual or {}).get(raw_key)
            display = catalog if field == "subcategory" else parents if field == "category" else {}
            if display:
                expected_value = display.get(expected_value, expected_value)
                actual_value = display.get(actual_value, actual_value)
            diff.append(dict(Línea=number, Predicción=(j + 1 if j is not None else None), Campo=FIELD_LABELS.get(field, field),
                             Referencia=str(expected_value) if expected_value is not None else None,
                             Valor=str(actual_value) if actual_value is not None else None,
                             Resultado={True: "Correcto", False: "Diferencia", "ambiguous": "Ambiguo",
                                        "unverifiable": "No verificable"}.get(check, UNKNOWN)))
    for index, item in enumerate(prediction_items(row)):
        if index not in used:
            extras.append(dict(Línea=index + 1, Producto=item.get("normalized_name"), Importe=item.get("line_total"),
                               Subcategoría=catalog.get(item.get("subcategory_id"), item.get("subcategory_id"))))
    return diff, omitted, extras


def experiment_explorer(rows, stats, visual, ctx):
    grouped = group_by(rows, "image_sha")
    selected = st.selectbox("Imagen del ticket", sorted(grouped, key=lambda sha: (grouped[sha][0]["ticket_id"], sha)),
                            format_func=lambda sha: f"{grouped[sha][0]['ticket_id']} · {grouped[sha][0]['supermarket']} · {sha[:12]}")
    sample = grouped[selected]
    source, references, configurations = st.columns([1, 1, 1.5])
    with source:
        st.subheader("Imagen original")
        for row in unique_references(sample):
            try:
                raw = image_bytes(row)
            except (OSError, ValueError):
                continue
            st.image(raw, width="stretch", caption=f"SHA-256 verificado · {row['ticket_id']}")
            break
        else:
            st.warning("No hay una copia local que coincida con el SHA-256 de esta imagen.")
    with references:
        st.subheader("Ground truth")
        refs = {row["ground_truth"]: row for row in sample if row["reference"] is not None}
        for key, row in refs.items():
            with st.expander(f"{row['completeness']} · {key[:20]}", expanded=len(refs) == 1):
                st.json(row["reference"], expanded=False)
                st.caption(f"{row['review']} · {key}")
        if not refs:
            st.info("No hay una referencia revisada disponible.")
    grouped_runs = group_by(sample, "series")
    with configurations:
        st.subheader("Predicciones")
        options = sorted(grouped_runs)
        chosen = st.multiselect("Configuraciones de esta imagen", options, default=options[:2])
        repeats = sorted({row["repetition"] for row in sample if row["series"] in chosen})
        if not repeats:
            return
        repeat = st.selectbox("Repetición de la comparación", repeats)
    compared = [row for row in sample if row["series"] in chosen and row["repetition"] == repeat]
    if len(compared) < len(chosen):
        st.caption("Algunas configuraciones carecen de resultado para esta repetición.")
    for i in range(0, len(compared), 2):
        chunk = compared[i:i + 2]
        for col, row in zip(st.columns(len(chunk)), chunk):
            with col:
                st.markdown(f"**{row['series']}**")
                st.caption(f"{row['status']} · {row['extractor']} / {row['classifier']}")
                if row["prediction"] is not None:
                    st.json(row["prediction"], expanded=False)
                else:
                    st.info("No hay una predicción estructurada utilizable.")
    selected_run = st.selectbox("Configuración para inspección detallada", [row["series"] for row in compared])
    row = next(item for item in compared if item["series"] == selected_run)
    view = st.radio("Evidencia del ticket", ["Diferencias", "Respuesta original", "Traza y costes", "Configuración"],
                    horizontal=True, key="experiment-evidence")
    if view == "Diferencias":
        if row["score"] is None:
            st.info("Esta ejecución no dispone de evaluación.")
            return
        diff, missing, extras = differences(row)
        show = st.checkbox("Incluir campos correctos", value=False)
        kinds = st.selectbox("Filtrar campos", ["Todos", "Categoría y subcategoría"])
        values = [r for r in diff if (show or r["Resultado"] != "Correcto") and
                  (kinds == "Todos" or r["Campo"] in {"Categoría", "Subcategoría"})]
        table(values, "CSV · diferencias por campo", "experiment-differences")
        st.subheader(f"Productos omitidos ({len(missing)})")
        table(missing, "CSV · productos omitidos", "experiment-missing")
        st.subheader(f"Predicciones sin correspondencia ({len(extras)})")
        if row["completeness"] == "Parcial":
            st.caption("La referencia parcial no permite juzgar estas predicciones.")
        table(extras, "CSV · predicciones sin correspondencia", "experiment-extras")
    elif view in {"Respuesta original", "Traza y costes"}:
        attempts = row["attempts"]
        index = st.selectbox("Intento HTTP", range(len(attempts)), index=len(attempts) - 1,
                             format_func=lambda i: f"{attempts[i]['number']} · {attempts[i]['status']} · {attempts[i]['id']}")
        attempt = attempts[index]
        st.caption(f"HTTP {attempt['http_status'] if attempt['http_status'] is not None else UNKNOWN} · "
                   f"{attempt['error'] or attempt['status']}")
        if view == "Respuesta original":
            if attempt["response"]:
                saved = decode(attempt["response"])
                if saved is not None:
                    st.json(saved, expanded=False)
                else:
                    st.code(attempt["response"])
                st.download_button("Descargar respuesta HTTP original", attempt["response"],
                                   file_name=f"{attempt['id']}.{'json' if attempt['http_json_valid'] else 'txt'}")
            else:
                st.info("SQLite no conserva un cuerpo de respuesta para este intento.")
        else:
            waterfall(visual, attempt, "experiment-waterfall")
            calls = [call | {"duration_ms": milliseconds(call["duration_ns"])} for call in row["calls"]
                     if call["attempt"] == attempt["id"]]
            table(calls, "CSV · llamadas, tokens y costes", "experiment-calls")
    else:
        exp = ctx["experiments"][row["experiment"]]
        st.json({"commit": row["commit_sha"], "branch": row["branch"], "profile": row["version"], "plan": exp["plan"],
                 "dataset_version": row["dataset_version"], "ground_truth": row["ground_truth"],
                 "evaluation_id": row["evaluation_id"], "evaluation": row["evaluation"],
                 "provider_models": [{k: call[k] for k in ("stage", "provider", "model", "reported_model", "prompt_sha256")}
                                     for call in row["final_calls"]]}, expanded=False)
