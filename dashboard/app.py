"""Explore local Smart Pantry benchmark results with Streamlit."""

from pathlib import Path
import sqlite3
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from benchmarks.contracts import Config
from dashboard.data import UNKNOWN, annotate, applicable, fingerprints, locations, read_database, read_replay
from dashboard.overview import overview
from dashboard.stats import method, summary
from dashboard.visual import Visual


@st.cache_data(show_spinner=False, max_entries=16)
def cached_database(path, revision):
    return read_database(path)


@st.cache_data(show_spinner=False, max_entries=24)
def cached_replay(path, revision):
    return read_replay(path)


def load_sources(cohort):
    default = Config.load(ROOT / "config.yaml").database
    databases, replays = locations(default)
    manual = st.sidebar.text_input("SQLite de benchmark", placeholder=str(default))
    if manual.strip():
        chosen = [Path(manual.strip()).expanduser()]
    else:
        cohort_paths = [path for path in databases if path.parent.name == cohort]
        chosen = st.sidebar.multiselect("Bases de benchmark", databases, default=cohort_paths or databases[:1],
                                        format_func=lambda path: f"{path.parent.name}/{path.name}")
    extras = st.sidebar.text_input("SQLite de reevaluación adicional", placeholder="Ruta a evaluation.sqlite3")
    if extras.strip():
        replays = [*replays, Path(extras.strip()).expanduser()]
    results, experiments, resources, evaluations = [], {}, [], []
    for path in chosen:
        try:
            if not path.is_file():
                raise FileNotFoundError("El archivo SQLite no existe")
            entries, plans, resource = cached_database(str(path.resolve()), fingerprints(path))
            results.extend(entries)
            experiments.update(plans)
            resources.extend(resource)
        except (OSError, sqlite3.Error, ValueError, KeyError) as error:
            st.warning(f"{path.name} · {error}")
    for path in dict.fromkeys(replays):
        try:
            evaluations.append(cached_replay(str(path.resolve()), fingerprints(path)))
        except (OSError, sqlite3.Error, ValueError, KeyError) as error:
            st.warning(f"{path.parent.name} · {error}")
    return results, experiments, resources, evaluations


def pick_evaluations(experiments, chosen, evaluations):
    selected = {}
    with st.sidebar.expander("Fuentes de evaluación"):
        for exp in chosen:
            available = sorted([replay for replay in evaluations if applicable(experiments[exp], replay)],
                               key=lambda replay: (replay["provenance"]["ground_truth_review_status"] == "verified",
                                                   replay["created_at"]), reverse=True)
            labels = {f"{Path(item['path']).parent.name} · {item['id']}": item for item in available}
            selected_id = st.selectbox(f"Evaluación · {exp}", [*labels, "Evaluación original"], key=f"evaluation:{exp}")
            selected[exp] = labels.get(selected_id)
    return selected


def slice_rows(rows):
    with st.sidebar:
        fields = (
            ("Trabajo", "workload"), ("Arquitectura", "strategy"), ("Proveedor de imagen", "provider"),
            ("Proveedor de clasificación", "classification_provider"), ("Modelo de extracción", "extractor"),
            ("Modelo de clasificación", "classifier"), ("Perfil de ejecución", "profile"),
        )
        advanced = (
            ("Commit", "commit_sha"), ("Versión del prompt", "prompt"), ("Versión del ground truth", "ground_truth"),
            ("Versión del evaluador", "evaluator"), ("Supermercado", "supermarket"), ("Número de productos", "products"),
            ("Dificultad", "difficulty"), ("Cobertura del ticket", "completeness"), ("Repetición", "repetition"),
        )
        active = {}
        for label, field in fields:
            options = sorted({row[field] for row in rows if row[field] is not None})
            active[field] = st.multiselect(label, options, key=f"filter:{field}")
        providers = sorted({value for row in rows for value in (row["provider"], row["classification_provider"])})
        any_provider = st.multiselect("Proveedor en cualquier etapa", providers)
        with st.expander("Dataset y trazabilidad"):
            for label, field in advanced:
                candidates = {row[field] if row[field] is not None else UNKNOWN for row in rows}
                if field == "prompt":
                    candidates.update(prompt for row in rows for prompt in row["stage_prompts"])
                active[field] = st.multiselect(label, sorted(candidates, key=lambda x: (isinstance(x, str), x)),
                                               key=f"filter:{field}")
            zone = ZoneInfo("Europe/Madrid")
            days = [row["date"].astimezone(zone).date() for row in rows if row["date"]]
            dates = st.date_input("Fecha en Madrid", (), min_value=min(days), max_value=max(days)) if days else ()
    filtered = []
    for row in rows:
        if any_provider and not {row["provider"], row["classification_provider"]}.intersection(any_provider):
            continue
        if any(selected and (row[field] if row[field] is not None else UNKNOWN) not in selected
               and not (field == "prompt" and set(selected).intersection(row["stage_prompts"]))
               for field, selected in active.items()):
            continue
        if len(dates) == 2 and (row["date"] is None or not dates[0] <= row["date"].astimezone(zone).date() <= dates[1]):
            continue
        filtered.append(row)
    return filtered


def navigation():
    # Keep only the selected page active so charts and drilldowns are evaluated lazily.
    from dashboard.performance import performance
    from dashboard.accuracy import accuracy
    from dashboard.economics import economics
    from dashboard.architecture import architecture
    from dashboard.reliability import reliability
    from dashboard.explorers import dataset_explorer, experiment_explorer

    return {"Overview": overview, "Performance": performance, "Accuracy": accuracy, "Economics": economics,
            "Architecture Lab": architecture, "Reliability": reliability, "Dataset Explorer": dataset_explorer,
            "Experiment Explorer": experiment_explorer}


def main():
    st.set_page_config(page_title="Smart Pantry · Benchmarking", page_icon="📊", layout="wide")
    st.sidebar.header("Filtros globales")
    cohort = st.query_params.get("cohort")
    base_rows, experiments, resources, evaluations = load_sources(cohort)
    source = st.sidebar.radio("Mediciones", ["live", "mock"], format_func=lambda value: "Reales" if value == "live" else "Simuladas")
    modes = st.sidebar.multiselect("Modo de medición", ["latency", "load"], key="benchmark-modes")
    eligible = {row["experiment"] for row in base_rows if row["source"] == source and (not modes or row["mode"] in modes)}
    options = sorted(eligible, key=lambda exp: experiments[exp]["created_at"], reverse=True)
    latest = {}
    for exp in options:
        path = Path(experiments[exp]["path"])
        if path.parent.name == cohort:
            latest.setdefault(path, exp)
    chosen = st.sidebar.multiselect("Experimentos", options, default=list(latest.values()) or options[:1])
    active = pick_evaluations(experiments, chosen, evaluations) if chosen else {}
    scope = [annotate(row, active[row["experiment"]]) for row in base_rows if row["experiment"] in active]
    rows = slice_rows(scope) if scope else []
    successful = st.sidebar.radio("Latencia de ejecuciones", [True, False],
                                  format_func=lambda value: "Solo éxitos" if value else "Todos los resultados finales")
    labels = sorted({row["series"] for row in rows})
    baseline = st.sidebar.selectbox("Baseline de referencia", [None, *labels], format_func=lambda value: value or "Sin baseline")
    with st.sidebar.expander("Apariencia y exportación"):
        theme = st.radio("Tema", ["Claro", "Oscuro"], horizontal=True)
        export = st.radio("Formato de imagen", ["png", "svg"], horizontal=True)
    visual = Visual(theme, export, rows)
    visual.install()

    st.title("Smart Pantry Benchmarking")
    if source == "mock":
        st.warning("Mediciones simuladas para pruebas. No representan resultados de proveedores.")
    if not rows:
        st.info("No hay ejecuciones finalizadas para los filtros seleccionados.")
        return

    visual.legend()
    actions = navigation()
    start_page = st.query_params.get("page", "Overview")
    pages = list(actions)
    page = st.radio("Página de benchmark", pages, index=pages.index(start_page) if start_page in actions else 0,
                    horizontal=True, label_visibility="collapsed", key="benchmark-page")
    st.header(page)
    st.caption(f"{len(rows)} ejecuciones · {len({r['image_sha'] for r in rows})} imágenes distintas · "
               f"{len(labels)} configuraciones · {len({r['experiment'] for r in rows})} experimentos")
    scopes = {method(row)[:-1] for row in rows}
    labels_versions = {row["ground_truth"] for row in rows if row["ground_truth"] != UNKNOWN}
    if len(scopes) > 1 or len(labels_versions) > 1:
        st.warning("La selección contiene diferencias de metodología o etiquetado. Las series conservan su cohorte. "
                   "Las comparaciones emparejadas aplican controles adicionales por métrica.")
    actions[page](rows, summary(rows, successful), visual, {
        "successful": successful, "baseline": baseline, "scope": scope, "experiments": experiments,
        "evaluations": evaluations, "resources": resources,
    })


main()
