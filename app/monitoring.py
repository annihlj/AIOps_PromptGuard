"""PromptGuard monitoring. Run from the repository with python -m streamlit run app/monitoring.py."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))
from monitoring_metrics import daily_metrics, read_log, summary  # noqa: E402
from request_log import DECISIONS, log_path  # noqa: E402

LATENCY_TARGET = 100
ERROR_REFERENCE = 0.02  # visual reference from the dashboard design, not a model release criterion
COLORS = ["#43b887", "#e7b749", "#ec697a", "#8698b2"]
MODEL_COLORS = {"v1": "#ffb46e", "v2": "#66a8ff", "Local": "#b79bf8", "Unknown": "#a7b6cc"}
CSS = """
<style>
.stMainBlockContainer {max-width: 1540px; padding-top: 3rem; padding-bottom: 2rem;}
.pg-head h1 {font-size: clamp(1.85rem,3vw,2.65rem); letter-spacing: -.03em; padding: 0 0 .45rem;}
.pg-head p, .pg-detail, .pg-empty {color: #acbbcf; font-size: .85rem;}
.pg-head p {margin: 0 0 .6rem;}
.pg-kpis {display: grid; grid-template-columns: 1fr 1.38fr 1fr 1fr 1.14fr; gap: .75rem; margin-bottom: .65rem;}
.pg-card {background: #16253b; border: 1px solid #293c56; border-radius: 12px; padding: 1rem;
          display: flex; flex-direction: column; justify-content: space-between; gap: .55rem;}
.pg-label {color: #b6c4d6; font-size: .73rem; text-transform: uppercase; letter-spacing: .075em;}
.pg-number {font-size: clamp(1.32rem,1.9vw,1.8rem); font-weight: 650; font-variant-numeric: tabular-nums;}
.pg-ratios {font-size: clamp(1rem,1.4vw,1.38rem);}
.pg-bar {border-radius: 5px; background: #2a3c55; height: 9px; display: flex; overflow: hidden; margin: .35rem 0;}
.pg-table {overflow-x: auto; border: 1px solid #2a3b54; border-radius: 10px;}
.pg-table table {width: 100%; font-size: .85rem; font-variant-numeric: tabular-nums;}
.pg-table th, .pg-table td {text-align: right; white-space: nowrap; padding: .7rem .6rem; border: 0;}
.pg-table th {color: #bdcbe0; background: #182841; font-weight: 500;}
.pg-table td {border-top: 1px solid #2a3b54;}
.pg-table th:first-child, .pg-table td:first-child {text-align: left;}
.pg-empty {border: 1px dashed #354b68; border-radius: 10px; padding: 1.25rem;}
@media (max-width: 1150px) {.pg-kpis {grid-template-columns: repeat(auto-fit,minmax(168px,1fr));}}
@media (max-width: 600px) {.pg-kpis {grid-template-columns: 1fr 1fr;} .pg-card {padding: .7rem;}
                           .pg-card:nth-child(2) {grid-column: 1 / -1; grid-row: 3;}}
</style>
"""


def percent(value: float | None, digits: int = 1) -> str:
    return "—" if value is None else f"{value:.{digits}%}"


def millis(value: float | None) -> str:
    return "—" if value is None else f"{value:,.1f} ms"


def card(label: str, value: str, detail: str, color: str = "inherit", ratios: bool = False) -> str:
    style = "pg-number pg-ratios" if ratios else "pg-number"
    return (f'<div class="pg-card"><div class="pg-label">{label}</div>'
            f'<div class="{style}" style="color:{color}">{value}</div>'
            f'<div class="pg-detail">{detail}</div></div>')


def kpis(data: pd.DataFrame) -> None:
    stats = summary(data)
    days = data.day.nunique()
    p95, rate = stats["p95"], stats["error_rate"]
    latency_color = "inherit" if p95 is None else COLORS[0] if p95 < LATENCY_TARGET else COLORS[2]
    error_color = "inherit" if rate is None else COLORS[0] if rate <= ERROR_REFERENCE else COLORS[2]
    shares = [stats[key] for key in DECISIONS]
    ratios = " / ".join("—" if v is None else f"{v:.0%}" for v in shares)
    bar = "".join(f'<span style="width:{v:.5%};background:{color}"></span>'
                  for v, color in zip(shares, COLORS) if v)
    detail = f'<div class="pg-bar">{bar}</div>' if bar else "No decisions"
    cards = [
        card("Requests", f'{len(data):,}', f'{days} active day{"s" if days != 1 else ""}'),
        card("Allow / Warn / Block", ratios, detail, ratios=True),
        card("p95 latency", millis(p95), f"Target &lt; {LATENCY_TARGET} ms", latency_color),
        card("Error rate", percent(rate), f'{stats["errors"]:,} failed · {ERROR_REFERENCE:.0%} reference', error_color),
        card("Mean confidence", percent(stats["confidence"], 2), "Chosen decision"),
    ]
    st.html('<div class="pg-kpis">' + "".join(cards) + "</div>")


def chart(data: pd.DataFrame, spec: dict, height: int = 205) -> None:
    """Vega-Lite runs in Streamlit. The browser only needs aggregated data."""
    spec["height"] = height
    spec["config"] = {
        "view": {"stroke": None},
        "axis": {"gridColor": "#293b54", "domain": False, "ticks": False,
                 "labelPadding": 9, "titlePadding": 12, "titleFontWeight": "normal"},
        "legend": {"orient": "top", "title": None, "symbolSize": 130, "offset": 14},
    }
    st.vega_lite_chart(data, spec, width="stretch")


def trends(data: pd.DataFrame) -> None:
    traffic, latency = daily_metrics(data)
    days = sorted(data.day.astype(str).unique())
    x = {"field": "day", "type": "ordinal", "title": None, "scale": {"domain": days},
         "axis": {"labelExpr": "utcFormat(toDate(datum.label), '%d %b')", "labelAngle": 0, "labelOverlap": True}}
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Requests per day", anchor=False)
        traffic["day"] = traffic.day.astype(str)
        outcomes = [*DECISIONS, "error"]
        traffic["order"] = traffic.outcome.map(outcomes.index)
        chart(traffic, {
            "mark": {"type": "bar", **({"size": 58} if len(days) <= 3 else {})},
            "encoding": {
                "x": x,
                "y": {"field": "requests", "type": "quantitative", "stack": "zero",
                      "title": "Requests", "axis": {"tickMinStep": 1}},
                "order": {"field": "order", "type": "quantitative"},
                "color": {"field": "outcome", "type": "nominal", "scale": {"domain": outcomes, "range": COLORS}},
                "tooltip": [{"field": "day", "title": "Day (UTC)"}, {"field": "outcome", "title": "Outcome"},
                            {"field": "requests", "type": "quantitative", "title": "Requests"}],
            },
        })
    with right:
        st.subheader("p95 latency per day", anchor=False, help="The dashed line marks the 100 ms target.")
        if latency.empty:
            st.html('<div class="pg-empty">No successful predictions in this selection.</div>')
            return
        versions = sorted(latency.version.unique())
        latency["day"] = latency.day.astype(str)
        chart(latency, {
            "layer": [
                {"mark": {"type": "rule", "color": COLORS[2], "strokeDash": [6, 4], "strokeWidth": 2},
                 "encoding": {"y": {"datum": LATENCY_TARGET, "type": "quantitative"}}},
                {"mark": {"type": "line", "point": {"filled": True, "size": 62}, "strokeWidth": 2.5},
                 "encoding": {
                     "x": x,
                     "y": {"field": "p95", "type": "quantitative", "title": "p95 latency (ms)",
                           "scale": {"zero": True, "domainMin": 0, "domainMax": max(110, latency.p95.max() * 1.1)}},
                     "color": {"field": "version", "type": "nominal",
                               "scale": {"domain": versions, "range": [MODEL_COLORS.get(v, "#75d3d4") for v in versions]}},
                     "tooltip": [{"field": "day", "title": "Day (UTC)"}, {"field": "version", "title": "Model"},
                                 {"field": "p95", "type": "quantitative", "format": ".1f", "title": "p95 (ms)"}],
                 }},
            ],
        })


def breakdown(data: pd.DataFrame) -> None:
    left, right = st.columns([1.5, 1], gap="large")
    with left:
        st.subheader("By model version", anchor=False)
        rows = []
        for version, group in data.groupby("version"):
            stats = summary(group)
            cells = [escape(version), f'{len(group):,}', *(percent(stats[k]) for k in DECISIONS),
                     millis(stats["p95"]), percent(stats["confidence"], 2), percent(stats["error_rate"])]
            rows.append("<tr>" + "".join(f"<td>{value}</td>" for value in cells) + "</tr>")
        labels = ["Model", "Requests", "Allow", "Warn", "Block", "p95", "Confidence", "Error rate"]
        header = "".join(f"<th>{label}</th>" for label in labels)
        st.html(f'<div class="pg-table"><table><thead><tr>{header}</tr></thead>'
                f'<tbody>{"".join(rows)}</tbody></table></div>')
        if not {"v1", "v2"}.issubset(data.version):
            st.caption("A v1 vs. v2 comparison needs requests from both versions in the selected range.")
    with right:
        st.subheader("Errors by type", anchor=False)
        errors = data.error.value_counts().rename_axis("type").reset_index(name="requests")
        if errors.empty:
            st.html('<div class="pg-empty">No errors in this selection.</div>')
            return
        chart(errors, {
            "mark": {"type": "bar", "color": COLORS[3], "size": 22, "cornerRadiusEnd": 3},
            "encoding": {
                "y": {"field": "type", "type": "nominal", "title": None, "sort": "-x"},
                "x": {"field": "requests", "type": "quantitative", "title": "Requests", "axis": {"tickMinStep": 1}},
                "tooltip": [{"field": "type", "title": "Error"}, {"field": "requests", "title": "Requests"}],
            },
        }, height=40 * len(errors))


def validation_reference() -> None:
    """Show the team's existing measurements separately, even before both versions serve traffic."""
    report = PROJECT_DIR / "reports" / "compare_v1_v2.csv"
    if not report.is_file():
        return
    panel = st.expander("Offline validation benchmark · v1 vs. v2", on_change="rerun")
    if not panel.open:
        return
    with panel:
        st.caption("Separate from API traffic. These recorded measurements come from reports/compare_v1_v2.csv. "
                   "Dashboard filters do not apply.")
        try:
            values = pd.read_csv(report, index_col="metric")[["v1", "v2"]].T
            table = pd.DataFrame({
                "Model": values.index,
                "p50 latency": values.latency_p50_ms.map(millis),
                "p95 latency": values.latency_p95_ms.map(millis),
                "Macro F1": values.val_macro_f1.map("{:.4f}".format),
                "Block recall": values.val_recall_block.map("{:.2%}".format),
                "Block recall (DE)": values.val_de_recall_block.map("{:.2%}".format),
            })
        except (OSError, ValueError, AttributeError, KeyError, TypeError):
            st.warning("The validation comparison could not be read.")
            return
        st.dataframe(table, hide_index=True, width="stretch")


def main() -> None:
    st.set_page_config(page_title="PromptGuard Monitoring", layout="wide")
    st.html(CSS)
    path = log_path()
    with st.sidebar:
        st.header("Filter", anchor=False)
        filters = st.container()
        st.button("Reload log", icon=":material/refresh:", width="stretch")
        st.caption(f'Last read at {datetime.now(timezone.utc):%H:%M:%S} UTC')
    try:
        log, skipped = read_log(path)
    except OSError:
        st.error("Cannot read the request log. Check PROMPTGUARD_LOG_PATH and file permissions.")
        return

    st.html(f'<div class="pg-head"><h1>PromptGuard Monitoring</h1>'
            f'<p>Source · {escape(path.name)} &nbsp; / &nbsp; POST /predict &nbsp; / &nbsp; '
            f'{len(log):,} logged request{"s" if len(log) != 1 else ""}</p></div>')
    if skipped:
        st.warning(f"Skipped {skipped:,} incomplete or invalid log entries. Reload the log after a write finishes.")
    with filters:
        versions = sorted(log.version.unique())
        if log.empty:
            st.caption("Date and model filters appear after the first request.")
        else:
            start, end = log.day.min(), log.day.max()
            if start == end:
                st.date_input("Day (UTC)", start, disabled=True, format="YYYY-MM-DD")
            else:
                start, end = st.slider("Days (UTC)", start, end, (start, end), format="YYYY-MM-DD")
            selected = st.multiselect("Model versions", versions, default=versions)
            log = log[log.day.between(start, end) & log.version.isin(selected)]

    kpis(log)
    if not versions:
        st.info("Waiting for the first API request. Send a message through the API-connected chat, then click Reload log.")
    elif log.empty:
        st.info("No requests match these filters. Select a model version or widen the date range.")
    else:
        trends(log)
        breakdown(log)
    validation_reference()
    st.divider()
    st.caption("All requests count toward the error rate. Decision shares, p95 model time and mean confidence "
               "use successful predictions only. Days are grouped in UTC.")
    st.caption("Privacy · The API log contains request metadata only. Prompt text is never stored in the log.")


if __name__ == "__main__":
    main()
