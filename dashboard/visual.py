"""Shared Streamlit and Plotly presentation for benchmark measurements."""

import pandas as pd

import plotly.graph_objects as go
import streamlit as st

PROVIDERS = {"google": "#4285F4", "openai": "#10A37F", "anthropic": "#D97757", "xai": "#8B5CF6"}
STRATEGIES = {
    "Single Call": ("circle", "solid", ""),
    "Two Calls": ("square", "dash", "/"),
    "Closed Choice": ("diamond", "dot", "x"),
}
STAGE_COLORS = {"Extracción": "#3B82F6", "Clasificación": "#14B8A6", "Combinada": "#2563EB",
                "Validación": "#8B5CF6", "Red y API": "#06B6D4", "Backend": "#64748B"}
STATUS = {"success": "#10A37F", "warning": "#D97706", "error": "#E05252"}
NEUTRAL = "#64748B"
FORMATS = {"ms": ",.2f", "USD": "$.7f", "percent": ".2%", "pp": "+.2f"}


class Visual:
    def __init__(self, mode, export, rows):
        self.dark = mode == "Oscuro"
        self.export = export
        self.series = {row["series"]: row for row in rows}
        self.ink = "#E8F0FB" if self.dark else "#13243E"
        self.background = "#101927" if self.dark else "#F5F8FC"
        self.panel = "#172436" if self.dark else "#FFFFFF"
        self.grid = "#314256" if self.dark else "#DDE6F0"
        self.muted = "#AEBFD5" if self.dark else "#435975"

    def install(self):
        st.markdown(f"""<style>
        .stApp, [data-testid="stHeader"] {{background: {self.background}; color: {self.ink};}}
        [data-testid="stSidebar"] {{background: {self.panel}; border-right: 1px solid {self.grid};}}
        [data-testid="stMain"] > div:first-child {{padding-top: 2rem;}}
        .stApp [data-testid="stMarkdownContainer"] > :is(h1,h2,h3,p,li),
        .stApp [data-testid="stWidgetLabel"] p, .stApp [data-testid="stMetricValue"],
        .stApp [role="tab"] p, .stApp [data-testid="stCaptionContainer"] p,
        .stApp [data-testid="stSidebar"] label p {{color: {self.ink};}}
        .stApp [data-testid="stCaptionContainer"] p {{color: {self.muted};}}
        .stApp [data-testid="stMetric"] {{
            box-sizing: border-box; border: 1px solid {self.grid}; border-radius: 14px;
            padding: 14px 15px; background: {self.panel}; min-height: 100px;
        }}
        .stApp [data-testid="stMetricValue"] {{font-size: clamp(1.1rem, 3vw, 1.65rem); letter-spacing: -.025em;}}
        .stApp [data-testid="stPlotlyChart"] {{
            border: 1px solid {self.grid}; border-radius: 15px; overflow: hidden; background: {self.panel};
        }}
        .sp-key {{display:inline-flex; gap:.3em; align-items:center; margin-right:1rem;
                  font-size:.86rem; white-space:nowrap; color:{self.muted};}}
        .sp-dot {{display:inline-block; width:.6em; height:.6em; border-radius:50%;}}
        </style>""", unsafe_allow_html=True)

    def legend(self):
        names = {"google": "Google Gemini", "openai": "OpenAI", "anthropic": "Anthropic", "xai": "xAI"}
        bits = [f'<span class="sp-key"><span class="sp-dot" style="background:{color}"></span>{names[key]}</span>'
                for key, color in PROVIDERS.items()]
        bits += [f'<span class="sp-key">{mark} {name}</span>'
                 for mark, name in zip(("●", "■", "◆"), STRATEGIES)]
        st.markdown("".join(bits), unsafe_allow_html=True)

    def style(self, name):
        row = self.series.get(name, {})
        color = PROVIDERS.get(row.get("provider"), NEUTRAL)
        symbol, dash, pattern = STRATEGIES.get(row.get("strategy"), ("circle-open", "dashdot", "."))
        return color, symbol, dash, pattern

    def chart(self, fig, key, title, *, height=380, legend=True):
        fig.update_layout(
            title=dict(text=title, x=.035, xanchor="left", font=dict(size=17)), height=height,
            template="plotly_dark" if self.dark else "plotly_white", paper_bgcolor=self.panel,
            plot_bgcolor=self.panel, font=dict(color=self.ink, family="Inter, Segoe UI, sans-serif", size=12),
            margin=dict(t=65, b=62, l=65, r=32), showlegend=legend, hovermode="closest",
            legend=dict(orientation="h", x=0, y=-.25), hoverlabel=dict(namelength=-1),
        )
        fig.update_xaxes(gridcolor=self.grid, zerolinecolor=self.grid, automargin=True)
        fig.update_yaxes(gridcolor=self.grid, zerolinecolor=self.grid, automargin=True)
        st.plotly_chart(fig, width="stretch", key=key, theme=None,
                        config={"displaylogo": False, "scrollZoom": True,
                                "toImageButtonOptions": {"format": self.export, "filename": key, "scale": 2}})

    def scatter(self, rows, x, y, key, title, x_title, y_title, *, size=None, lines=False, optimal=None,
                y_format=None, x_format=None):
        data = pd.DataFrame([row for row in rows if row.get(x) is not None and row.get(y) is not None])
        if data.empty:
            st.info("Sin observaciones para esta comparación.")
            return
        fig = go.Figure()
        for name, group in data.groupby("series", sort=False):
            if lines:
                group = group.sort_values(x)
            color, symbol, dash, _ = self.style(name)
            cols = [field for field in ("ticket_id", "images", "runs", "latency_n", "f1_d", "category_d", "rated_runs", "n")
                    if field in group and field not in {x, y}]
            labels = {"ticket_id": "Ticket", "images": "Imágenes", "runs": "Ejecuciones",
                      "latency_n": "Latencias", "f1_d": "Líneas en denominador F1", "category_d": "Subcategorías verificables",
                      "rated_runs": "Tickets con coste", "n": "Observaciones"}
            hover = "".join(f"<br>{labels[c]} %{{customdata[{i}]}}" for i, c in enumerate(cols))
            marker = {"color": color, "symbol": symbol, "size": 9, "line": {"color": self.panel, "width": 1}}
            if size:
                marker.update(size=group[size], sizemode="area", sizeref=max(data[size].max(), 1) / 650, sizemin=6)
                hover += f"<br>{size} %{{marker.size}}"
            values = "%{x" + (":" + x_format if x_format else "") + "} · %{y" + (":" + y_format if y_format else "") + "}"
            fig.add_scatter(x=group[x], y=group[y], marker=marker, name=name, line={"color": color, "dash": dash},
                            mode="lines+markers" if lines else "markers", customdata=group[cols],
                            hovertemplate=values + hover + "<extra>%{fullData.name}</extra>")
        if optimal:
            fig.add_scatter(x=[row[x] for row in optimal], y=[row[y] for row in optimal],
                            mode="lines", name="Frontera de Pareto", line=dict(color=self.ink, dash="dot"),
                            hoverinfo="skip")
        fig.update_xaxes(title=x_title, tickformat=x_format)
        fig.update_yaxes(title=y_title, tickformat=y_format)
        self.chart(fig, key, title)

    def bars(self, rows, x, y, key, title, *, stack=False, y_title=None, y_format=None):
        data = pd.DataFrame([row for row in rows if row.get(y) is not None])
        if data.empty:
            st.info("Sin observaciones para este gráfico.")
            return
        fig = go.Figure()
        for name, group in data.groupby("series", sort=False):
            color, _, _, pattern = self.style(name)
            columns = [field for field in ("n", "numerator", "denominator") if field in group]
            context = "".join(f"<br>{label} %{{customdata[{i}]}}" for i, label in enumerate(columns))
            fig.add_bar(x=group[x], y=group[y], name=name, marker_color=color, marker_pattern_shape=pattern,
                        customdata=group[columns], hovertemplate="%{x}<br>%{y}" + context + "<extra>%{fullData.name}</extra>")
        fig.update_layout(barmode="stack" if stack else "group")
        fig.update_yaxes(title=y_title, tickformat=y_format)
        self.chart(fig, key, title)

    def heatmap(self, rows, x, y, z, key, title, *, format=".3f"):
        records = [row for row in rows if row.get(z) is not None]
        if not records:
            st.info("Sin observaciones para esta matriz.")
            return
        xs = list(dict.fromkeys(row[x] for row in records))
        ys = list(dict.fromkeys(row[y] for row in records))
        index = {(row[x], row[y]): row for row in records}
        matrix = [[index.get((i, j), {}).get(z) for i in xs] for j in ys]
        counts = [[index.get((i, j), {}).get("n") for i in xs] for j in ys]
        fig = go.Figure(go.Heatmap(x=xs, y=ys, z=matrix, customdata=counts, colorscale="Blues",
                                   texttemplate="%{z:" + format + "}" if len(xs) * len(ys) <= 144 else None,
                                   hovertemplate="%{x}<br>%{y}<br>%{z:" + format + "}<br>n = %{customdata}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        self.chart(fig, key, title, height=max(385, min(780, 235 + 25 * len(ys))), legend=False)

    def distribution(self, rows, value, key, title, kind, axis):
        fig = go.Figure()
        for name, group in pd.DataFrame(rows).dropna(subset=[value]).groupby("series", sort=False):
            color, symbol, dash, pattern = self.style(name)
            values = sorted(group[value])
            label = f"{name} · n={len(values)}"
            if kind == "ECDF":
                fig.add_scatter(x=values, y=[(i + 1) / len(values) for i in range(len(values))], name=label,
                                mode="lines+markers", marker=dict(color=color, size=4, symbol=symbol),
                                line=dict(color=color, shape="hv", dash=dash), hovertemplate="%{x}<br>%{y:.2%}<extra>%{fullData.name}</extra>")
            elif kind == "Histograma":
                fig.add_histogram(x=values, marker_color=color, marker_pattern_shape=pattern, name=label, opacity=.55)
            else:
                trace = go.Box if kind == "Boxplot" else go.Violin
                fig.add_trace(trace(x=values, name=label, marker=dict(color=color, symbol=symbol), line_color=color,
                                    orientation="h", **({"boxpoints": "outliers"} if kind == "Boxplot" else {"points": "all"})))
        fig.update_xaxes(title=axis)
        if kind == "ECDF":
            fig.update_yaxes(title="Proporción acumulada", tickformat=".0%")
        fig.update_layout(barmode="overlay")
        self.chart(fig, key, title)


def table(rows, caption, key, *, formats=None):
    if len(rows) == 0:
        st.info("Sin observaciones para esta tabla.")
        return
    frame = pd.DataFrame(rows)
    st.dataframe(frame, hide_index=True, width="stretch", column_config=formats or {})
    export_frame = frame.map(escape_csv_text)
    st.download_button(caption, export_frame.to_csv(index=False).encode("utf-8-sig"), f"{key}.csv", "text/csv", key=key)


def escape_csv_text(value):
    """Keep arbitrary strings literal in spreadsheet applications."""
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return chr(39) + value
    return value


def number(value, suffix="", digits=2):
    return "—" if value is None or pd.isna(value) else f"{value:,.{digits}f}{suffix}"
