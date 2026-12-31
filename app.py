import html
import json
from datetime import time as dt_time
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from xgboost import XGBClassifier

st.set_page_config(
    page_title="Flight Delay Prediction",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — Obsidian Dark Mode + Aviation Orange Accent
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --bg-main: #080A0F;
    --bg-sidebar: #0C0F16;
    --bg-card: #111620;
    --border-subtle: #1E2635;
    --border-accent: rgba(255, 122, 0, 0.45);
    --orange: #FF7A00;
    --orange-soft: #FF9F43;
    --sky: #38BDF8;
    --green: #22C55E;
    --red: #F87171;
    --text-primary: #F3F6FA;
    --text-secondary: #9BA6B8;
    --text-muted: #6C7789;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 88% -6%, rgba(255, 122, 0, 0.11), transparent 36%),
        radial-gradient(circle at 12% 18%, rgba(56, 189, 248, 0.05), transparent 32%),
        var(--bg-main);
    color: var(--text-primary);
}

.block-container {
    padding-top: 1.8rem !important;
    padding-bottom: 3rem !important;
    max-width: 1260px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1017 0%, #090C12 100%);
    border-right: 1px solid var(--border-subtle);
}

section[data-testid="stSidebar"] > div {
    padding-top: 1.5rem;
}

/* Badges */
.badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 11px;
    border-radius: 999px;
    background: rgba(255, 122, 0, 0.12);
    border: 1px solid var(--border-accent);
    color: var(--orange-soft);
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 10px;
}

.badge-sky {
    background: rgba(56, 189, 248, 0.11);
    border-color: rgba(56, 189, 248, 0.4);
    color: #7DD3FC;
}

.badge-green {
    background: rgba(34, 197, 94, 0.11);
    border-color: rgba(34, 197, 94, 0.4);
    color: #4ADE80;
}

/* Hero Banner */
.hero-box {
    background: linear-gradient(135deg, rgba(20, 26, 38, 0.95) 0%, rgba(14, 18, 27, 0.95) 70%, rgba(255, 122, 0, 0.08) 100%);
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 24px 28px;
    margin-bottom: 22px;
    position: relative;
    overflow: hidden;
}

.hero-box::before {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--orange) 0%, rgba(255, 159, 67, 0.2) 60%, transparent 100%);
}

.hero-title {
    font-size: 1.85rem;
    font-weight: 800;
    color: var(--text-primary);
    margin: 4px 0 6px 0;
    letter-spacing: -0.02em;
    line-height: 1.2;
}

.hero-sub {
    color: var(--text-secondary);
    font-size: 0.95rem;
    margin: 0;
    max-width: 780px;
    line-height: 1.5;
}

/* Section Label */
.section-head {
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--text-primary);
    margin: 18px 0 10px 0;
    display: flex;
    align-items: center;
    gap: 8px;
}

.section-dot {
    width: 8px;
    height: 8px;
    border-radius: 999px;
    background: var(--orange);
    display: inline-block;
    box-shadow: 0 0 10px rgba(255, 122, 0, 0.7);
}

/* Form Card */
div[data-testid="stForm"] {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 24px 24px 18px 24px;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.28);
}

.form-col-header {
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--orange-soft);
    padding-bottom: 8px;
    margin-bottom: 12px;
    border-bottom: 1px solid var(--border-subtle);
}

.info-pill {
    display: inline-block;
    background: #171D2A;
    border: 1px solid #263044;
    border-radius: 8px;
    padding: 4px 10px;
    font-size: 0.78rem;
    color: var(--text-secondary);
    margin-top: -6px;
    margin-bottom: 10px;
}

.info-pill strong {
    color: var(--text-primary);
}

/* Primary Button */
button[kind="primaryFormSubmit"],
button[kind="primary"] {
    background: linear-gradient(90deg, #FF7A00 0%, #FF5500 100%) !important;
    border: none !important;
    border-radius: 10px !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
    letter-spacing: 0.01em !important;
    padding: 0.65rem 1.2rem !important;
    box-shadow: 0 6px 20px rgba(255, 122, 0, 0.28) !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease !important;
}

button[kind="primaryFormSubmit"]:hover,
button[kind="primary"]:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 26px rgba(255, 122, 0, 0.42) !important;
}

/* Sidebar button-style radio */
div[data-testid="stRadio"] div[role="radiogroup"] {
    gap: 8px;
}

div[data-testid="stRadio"] div[role="radiogroup"] label {
    background: #131823;
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 11px 14px;
    width: 100%;
    cursor: pointer;
    transition: all 0.16s ease;
}

div[data-testid="stRadio"] div[role="radiogroup"] label:hover {
    background: #181F2E;
    border-color: #2E3A50;
}

div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(90deg, rgba(255, 122, 0, 0.18) 0%, rgba(255, 122, 0, 0.05) 100%);
    border-color: var(--orange);
    box-shadow: inset 3px 0 0 var(--orange);
}

/* Sidebar Mini Info Box */
.sidebar-stat {
    background: #121722;
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 14px;
    margin-top: 8px;
}

.sidebar-stat-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 5px 0;
    font-size: 0.8rem;
    color: var(--text-secondary);
    border-bottom: 1px dashed rgba(255, 255, 255, 0.06);
}

.sidebar-stat-row:last-child {
    border-bottom: none;
    padding-bottom: 0;
}

.sidebar-stat-val {
    font-family: 'JetBrains Mono', monospace;
    color: var(--text-primary);
    font-weight: 600;
    font-size: 0.78rem;
}

.status-dot-live {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--green);
    display: inline-block;
    margin-right: 6px;
    box-shadow: 0 0 8px rgba(34, 197, 94, 0.8);
}

/* KPI Cards */
.kpi-grid-card {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 18px 20px;
    min-height: 118px;
    height: 100%;
    transition: border-color 0.18s ease, transform 0.18s ease;
}

.kpi-grid-card:hover {
    border-color: #2D3950;
    transform: translateY(-2px);
}

.kpi-accent-orange { border-top: 3px solid var(--orange); }
.kpi-accent-sky    { border-top: 3px solid var(--sky); }
.kpi-accent-green  { border-top: 3px solid var(--green); }
.kpi-accent-slate  { border-top: 3px solid #64748B; }

.kpi-label {
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--text-secondary);
    margin-bottom: 8px;
}

.kpi-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.72rem;
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.15;
    margin-bottom: 6px;
}

.kpi-sub {
    font-size: 0.78rem;
    color: var(--text-muted);
    line-height: 1.3;
}

/* Boarding Pass Flight Route Card */
.route-card {
    background: linear-gradient(135deg, #131926 0%, #0F141F 100%);
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 20px 26px;
    margin: 14px 0 16px 0;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 18px;
}

.route-airport {
    min-width: 110px;
}

.route-code {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2rem;
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1;
}

.route-state {
    font-size: 0.78rem;
    color: var(--text-secondary);
    margin-top: 5px;
}

.route-time {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.85rem;
    color: var(--orange-soft);
    margin-top: 3px;
}

.route-middle {
    flex: 1;
    min-width: 170px;
    text-align: center;
}

.route-line {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 6px 0;
}

.route-dash {
    flex: 1;
    border-top: 2px dashed #324059;
}

.route-plane {
    color: var(--orange);
    font-size: 1.25rem;
    line-height: 1;
}

.route-meta {
    font-size: 0.78rem;
    color: var(--text-secondary);
}

.route-chips {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 6px;
}

.route-chip {
    background: #1A2232;
    border: 1px solid #2A364C;
    border-radius: 8px;
    padding: 4px 10px;
    font-size: 0.78rem;
    color: var(--text-primary);
    font-family: 'JetBrains Mono', monospace;
}

/* Result Model Cards */
.result-card {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 22px 24px;
    margin-bottom: 10px;
}

.result-ontime {
    border-left: 5px solid var(--green);
    background: linear-gradient(135deg, rgba(34, 197, 94, 0.06) 0%, var(--bg-card) 45%);
}

.result-delayed {
    border-left: 5px solid var(--orange);
    background: linear-gradient(135deg, rgba(255, 122, 0, 0.09) 0%, var(--bg-card) 45%);
}

.result-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
    gap: 10px;
}

.result-model-name {
    font-size: 0.92rem;
    font-weight: 700;
    color: var(--text-primary);
}

.result-pill {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 3px 9px;
    border-radius: 999px;
}

.pill-bagging {
    background: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.45);
    color: #7DD3FC;
}

.pill-boosting {
    background: rgba(255, 122, 0, 0.15);
    border: 1px solid rgba(255, 122, 0, 0.45);
    color: #FFB067;
}

.result-status-ok {
    font-size: 1.65rem;
    font-weight: 800;
    color: #4ADE80;
    margin: 0 0 12px 0;
    letter-spacing: -0.01em;
}

.result-status-late {
    font-size: 1.65rem;
    font-weight: 800;
    color: #FF9F43;
    margin: 0 0 12px 0;
    letter-spacing: -0.01em;
}

.result-stats-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-bottom: 14px;
}

.result-stat-box {
    background: rgba(8, 10, 15, 0.55);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 10px 12px;
}

.result-stat-lbl {
    font-size: 0.72rem;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

.result-stat-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.25rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-top: 2px;
}

/* Custom risk bar with 50% threshold marker */
.risk-track {
    width: 100%;
    height: 10px;
    border-radius: 999px;
    background: #1C2332;
    position: relative;
}

.risk-fill-ok {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #16A34A, #4ADE80);
}

.risk-fill-late {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #F97316, #FBBF24);
}

.risk-marker {
    position: absolute;
    left: 50%;
    top: -3px;
    bottom: -3px;
    width: 2px;
    background: #E2E8F0;
    opacity: 0.8;
}

.risk-labels {
    display: flex;
    justify-content: space-between;
    font-size: 0.68rem;
    color: var(--text-muted);
    margin-top: 5px;
    font-family: 'JetBrains Mono', monospace;
}

/* Insight Callout */
.chart-note {
    background: rgba(56, 189, 248, 0.07);
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-left: 4px solid var(--sky);
    border-radius: 12px;
    padding: 14px 18px;
    color: #D7E3F4;
    font-size: 0.88rem;
    line-height: 1.55;
    margin: 12px 0 18px 0;
}

.chart-note strong {
    color: #FFFFFF;
}

/* Pipeline Steps */
.pipeline-grid {
    display: grid;
    grid-template-columns: repeat(6, 1fr);
    gap: 10px;
    margin: 10px 0 22px 0;
}

.pipe-step {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 14px 12px;
    text-align: center;
}

.pipe-num {
    display: inline-block;
    width: 24px;
    height: 24px;
    line-height: 24px;
    border-radius: 50%;
    background: rgba(255, 122, 0, 0.16);
    border: 1px solid var(--border-accent);
    color: var(--orange-soft);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 700;
    margin-bottom: 6px;
}

.pipe-title {
    font-size: 0.8rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 2px;
}

.pipe-desc {
    font-size: 0.71rem;
    color: var(--text-muted);
    line-height: 1.3;
}

/* Feature Chips */
.chip-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 8px;
    margin-bottom: 18px;
}

.chip {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    padding: 5px 11px;
    border-radius: 8px;
    border: 1px solid;
}

.chip-raw {
    background: rgba(56, 189, 248, 0.09);
    border-color: rgba(56, 189, 248, 0.35);
    color: #BAE6FD;
}

.chip-eng {
    background: rgba(255, 122, 0, 0.13);
    border-color: rgba(255, 122, 0, 0.45);
    color: #FFD1A3;
}

.chip-drop {
    background: rgba(248, 113, 113, 0.09);
    border-color: rgba(248, 113, 113, 0.32);
    color: #FECACA;
}

.panel-box {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 16px 20px;
    margin-bottom: 16px;
}

@media (max-width: 900px) {
    .pipeline-grid {
        grid-template-columns: repeat(2, 1fr);
    }
}

footer { visibility: hidden; }
</style>
""",
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"


@st.cache_resource
def load_artifacts():
    with open(MODELS_DIR / "metadata.json", "r") as f:
        meta = json.load(f)
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.pkl")
    rf_model = joblib.load(MODELS_DIR / "model_rf.pkl")
    xgb_model = XGBClassifier()
    xgb_model.load_model(str(MODELS_DIR / "model_xgb.json"))
    return preprocessor, rf_model, xgb_model, meta


preprocessor, rf_model, xgb_model, meta = load_artifacts()

MONTH_NAMES = {
    1: "Januari", 2: "Februari", 3: "Maret", 4: "April",
    5: "Mei", 6: "Juni", 7: "Juli", 8: "Agustus",
    9: "September", 10: "Oktober", 11: "November", 12: "Desember",
}
DAY_NAMES = {
    1: "Senin", 2: "Selasa", 3: "Rabu", 4: "Kamis",
    5: "Jumat", 6: "Sabtu", 7: "Minggu",
}
ENGINEERED_FEATURES = {"dep_hour", "arr_hour", "is_weekend"}


# ---------------------------------------------------------------------------
# UI Helper Functions (HTML ditulis rata kiri agar tidak dianggap code block)
# ---------------------------------------------------------------------------
def render_hero(badge_text: str, title: str, subtitle: str, badge_cls: str = ""):
    cls = f"badge {badge_cls}".strip()
    st.markdown(
        f'<div class="hero-box">'
        f'<span class="{cls}">{html.escape(badge_text)}</span>'
        f'<div class="hero-title">{html.escape(title)}</div>'
        f'<p class="hero-sub">{html.escape(subtitle)}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_section(title: str):
    st.markdown(
        f'<div class="section-head"><span class="section-dot"></span>{html.escape(title)}</div>',
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str, accent: str = "orange"):
    st.markdown(
        f'<div class="kpi-grid-card kpi-accent-{accent}">'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(value)}</div>'
        f'<div class="kpi-sub">{html.escape(sub)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_route_card(
    carrier: str,
    origin: str,
    origin_state: str,
    dest: str,
    dest_state: str,
    dep_str: str,
    arr_str: str,
    date_label: str,
    elapsed_min: float,
    distance_mi: float,
    is_weekend: bool,
):
    hrs, mins = divmod(int(round(elapsed_min)), 60)
    dur_str = f"{hrs}j {mins}m" if hrs > 0 else f"{mins}m"
    wknd_label = "Weekend" if is_weekend else "Weekday"
    st.markdown(
        f'<div class="route-card">'
        f'<div class="route-airport">'
        f'<div class="route-code">{html.escape(origin)}</div>'
        f'<div class="route-state">{html.escape(origin_state)}</div>'
        f'<div class="route-time">{html.escape(dep_str)}</div>'
        f'</div>'
        f'<div class="route-middle">'
        f'<div class="route-meta">{html.escape(date_label)}</div>'
        f'<div class="route-line">'
        f'<span class="route-dash"></span>'
        f'<span class="route-plane">✈</span>'
        f'<span class="route-dash"></span>'
        f'</div>'
        f'<div class="route-meta">{dur_str} &nbsp;•&nbsp; {distance_mi:,.0f} mi</div>'
        f'</div>'
        f'<div class="route-airport" style="text-align:right;">'
        f'<div class="route-code">{html.escape(dest)}</div>'
        f'<div class="route-state">{html.escape(dest_state)}</div>'
        f'<div class="route-time">{html.escape(arr_str)}</div>'
        f'</div>'
        f'<div class="route-chips">'
        f'<span class="route-chip">Carrier: {html.escape(carrier)}</span>'
        f'<span class="route-chip">{wknd_label}</span>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_model_card(title: str, tag: str, pred: int, prob_delay: float):
    is_late = pred == 1
    card_cls = "result-delayed" if is_late else "result-ontime"
    status_cls = "result-status-late" if is_late else "result-status-ok"
    pill_cls = "pill-bagging" if tag.lower() == "bagging" else "pill-boosting"
    status_txt = "DELAYED (≥ 15 menit)" if is_late else "ON-TIME (< 15 menit)"
    fill_cls = "risk-fill-late" if is_late else "risk-fill-ok"
    conf = prob_delay if is_late else (1.0 - prob_delay)
    pct = min(max(prob_delay * 100.0, 0.0), 100.0)

    st.markdown(
        f'<div class="result-card {card_cls}">'
        f'<div class="result-top">'
        f'<span class="result-model-name">{html.escape(title)}</span>'
        f'<span class="result-pill {pill_cls}">{html.escape(tag)}</span>'
        f'</div>'
        f'<div class="{status_cls}">{status_txt}</div>'
        f'<div class="result-stats-grid">'
        f'<div class="result-stat-box">'
        f'<div class="result-stat-lbl">Probabilitas Delay</div>'
        f'<div class="result-stat-num">{pct:.1f}%</div>'
        f'</div>'
        f'<div class="result-stat-box">'
        f'<div class="result-stat-lbl">Keyakinan Prediksi</div>'
        f'<div class="result-stat-num">{conf * 100:.1f}%</div>'
        f'</div>'
        f'</div>'
        f'<div class="risk-track">'
        f'<div class="{fill_cls}" style="width:{pct:.1f}%;"></div>'
        f'<div class="risk-marker" title="Threshold 50%"></div>'
        f'</div>'
        f'<div class="risk-labels"><span>0%</span><span>Threshold 50%</span><span>100%</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def style_dark_fig(fig, height: int = 340, top_margin: int = 56):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111620",
        plot_bgcolor="#111620",
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#E2E8F0", size=12),
        title=dict(font=dict(size=14, color="#F3F6FA"), x=0.02, y=0.95),
        height=height,
        margin=dict(l=20, r=20, t=top_margin, b=24),
        xaxis=dict(gridcolor="#1F2838", zerolinecolor="#1F2838"),
        yaxis=dict(gridcolor="#1F2838", zerolinecolor="#1F2838"),
        hoverlabel=dict(bgcolor="#0B0E14", bordercolor="#FF7A00", font=dict(color="#F3F6FA")),
    )
    return fig


def make_cm_figure(cm_vals, title: str):
    tn, fp = cm_vals[0][0], cm_vals[0][1]
    fn, tp = cm_vals[1][0], cm_vals[1][1]
    total = max(tn + fp + fn + tp, 1)

    text_grid = [
        [f"<b>TN</b><br>{tn:,}<br>({tn / total * 100:.1f}%)", f"<b>FP</b><br>{fp:,}<br>({fp / total * 100:.1f}%)"],
        [f"<b>FN</b><br>{fn:,}<br>({fn / total * 100:.1f}%)", f"<b>TP</b><br>{tp:,}<br>({tp / total * 100:.1f}%)"],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=cm_vals,
            x=["Pred On-Time", "Pred Delayed"],
            y=["Actual On-Time", "Actual Delayed"],
            text=text_grid,
            texttemplate="%{text}",
            textfont=dict(size=13, family="JetBrains Mono, monospace"),
            colorscale=[[0.0, "#151C28"], [0.45, "#7C3508"], [1.0, "#FF7A00"]],
            showscale=False,
            hovertemplate="%{y} → %{x}<br>Jumlah: %{z:,}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title=title)
    return style_dark_fig(fig, height=320, top_margin=52)


def render_chips(items, chip_class_fn):
    chips = "".join(
        f'<span class="chip {chip_class_fn(item)}">{html.escape(str(item))}</span>'
        for item in items
    )
    st.markdown(f'<div class="chip-wrap">{chips}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<span class="badge">✈ TRANSPORTATION • TABULAR ML</span>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div style="font-size:1.35rem;font-weight:800;color:#F3F6FA;line-height:1.2;margin-bottom:6px;">'
        'Flight Delay Prediction'
        '</div>'
        '<div style="font-size:0.83rem;color:#8D99AE;margin-bottom:18px;line-height:1.45;">'
        'Perbandingan <strong style="color:#7DD3FC;">Random Forest</strong> (Bagging) dan '
        '<strong style="color:#FFB067;">XGBoost</strong> (Boosting) pada jadwal BTS 2024.'
        '</div>',
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigasi",
        ["Prediksi Delay", "Evaluasi & Perbandingan", "Dataset & Anti-Leakage"],
        label_visibility="collapsed",
    )

    st.markdown(
        f'<div class="sidebar-stat">'
        f'<div class="sidebar-stat-row">'
        f'<span><span class="status-dot-live"></span>Model Status</span>'
        f'<span class="sidebar-stat-val">Ready</span>'
        f'</div>'
        f'<div class="sidebar-stat-row">'
        f'<span>Clean Rows</span>'
        f'<span class="sidebar-stat-val">{meta["clean_rows"]:,}</span>'
        f'</div>'
        f'<div class="sidebar-stat-row">'
        f'<span>Fitur Input</span>'
        f'<span class="sidebar-stat-val">{meta["feature_count"]} ({meta["encoded_feature_count"]} enc)</span>'
        f'</div>'
        f'<div class="sidebar-stat-row">'
        f'<span>Threshold</span>'
        f'<span class="sidebar-stat-val">50.0%</span>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div style="font-size:0.72rem;color:#5C6678;margin-top:16px;text-align:center;">'
        'Octa Nandika Ardhiansyah • UMM'
        '</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# PAGE 1 — Prediksi Delay
# ---------------------------------------------------------------------------
if page == "Prediksi Delay":
    render_hero(
        "LIVE INFERENCE • PRE-DEPARTURE ONLY",
        "Prediksi Keterlambatan Penerbangan",
        "Masukkan detail jadwal penerbangan sebelum keberangkatan untuk membandingkan estimasi risiko keterlambatan (≥ 15 menit) dari Random Forest dan XGBoost secara berdampingan.",
    )

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3, gap="large")

        with c1:
            st.markdown('<div class="form-col-header">01 • Maskapai &amp; Rute</div>', unsafe_allow_html=True)
            carrier = st.selectbox("Maskapai (Carrier Code)", meta["carriers"])
            origin = st.selectbox("Bandara Asal (Origin)", meta["origins"])
            origin_state = meta["origin_to_state"].get(origin, "Unknown")
            st.markdown(
                f'<div class="info-pill">State Asal: <strong>{html.escape(origin_state)}</strong></div>',
                unsafe_allow_html=True,
            )
            dest = st.selectbox(
                "Bandara Tujuan (Dest)",
                meta["dests"],
                index=min(1, len(meta["dests"]) - 1),
            )
            dest_state = meta["dest_to_state"].get(dest, "Unknown")
            st.markdown(
                f'<div class="info-pill">State Tujuan: <strong>{html.escape(dest_state)}</strong></div>',
                unsafe_allow_html=True,
            )

        with c2:
            st.markdown('<div class="form-col-header">02 • Tanggal Penerbangan</div>', unsafe_allow_html=True)
            month = st.selectbox(
                "Bulan",
                list(MONTH_NAMES.keys()),
                format_func=lambda m: f"{m:02d} — {MONTH_NAMES[m]}",
            )
            day_of_month = st.slider("Tanggal", 1, 31, 15)
            day_of_week = st.selectbox(
                "Hari",
                list(DAY_NAMES.keys()),
                format_func=lambda d: f"{d} — {DAY_NAMES[d]}",
            )
            is_wknd = day_of_week in (6, 7)
            st.markdown(
                f'<div class="info-pill">Kategori Hari: <strong>{"Weekend (Sab–Min)" if is_wknd else "Weekday (Sen–Jum)"}</strong></div>',
                unsafe_allow_html=True,
            )

        with c3:
            st.markdown('<div class="form-col-header">03 • Jadwal &amp; Jarak</div>', unsafe_allow_html=True)
            dep_t = st.time_input("Jam Berangkat Terjadwal", value=dt_time(8, 30))
            arr_t = st.time_input("Jam Tiba Terjadwal", value=dt_time(11, 0))
            crs_elapsed = st.number_input(
                "Estimasi Durasi (menit)",
                min_value=15.0,
                max_value=720.0,
                value=float(meta["num_stats"]["crs_elapsed_time"]["median"]),
                step=5.0,
            )
            distance = st.number_input(
                "Jarak Tempuh (mil)",
                min_value=20.0,
                max_value=5200.0,
                value=float(meta["num_stats"]["distance"]["median"]),
                step=10.0,
            )

        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
        submitted = st.form_submit_button(
            "Prediksi Keterlambatan Sekarang",
            type="primary",
            width="stretch",
        )

    if submitted:
        if origin == dest:
            st.warning("Bandara asal dan tujuan sama — pastikan rute penerbangan yang dimasukkan sudah benar.")

        row = {
            "month": int(month),
            "day_of_month": int(day_of_month),
            "day_of_week": int(day_of_week),
            "crs_dep_time": int(dep_t.hour * 100 + dep_t.minute),
            "crs_arr_time": int(arr_t.hour * 100 + arr_t.minute),
            "crs_elapsed_time": float(crs_elapsed),
            "distance": float(distance),
            "dep_hour": int(dep_t.hour),
            "arr_hour": int(arr_t.hour),
            "is_weekend": int(is_wknd),
            "op_unique_carrier": carrier,
            "origin": origin,
            "origin_state_nm": origin_state,
            "dest": dest,
            "dest_state_nm": dest_state,
        }
        input_df = pd.DataFrame([row])[meta["all_features"]]

        with st.spinner("Menghitung prediksi dengan Random Forest dan XGBoost..."):
            X_in = preprocessor.transform(input_df)
            rf_pred = int(rf_model.predict(X_in)[0])
            rf_prob = float(rf_model.predict_proba(X_in)[0][1])
            xgb_pred = int(xgb_model.predict(X_in)[0])
            xgb_prob = float(xgb_model.predict_proba(X_in)[0][1])

        render_section("Ringkasan Rute Terjadwal")
        render_route_card(
            carrier=carrier,
            origin=origin,
            origin_state=origin_state,
            dest=dest,
            dest_state=dest_state,
            dep_str=dep_t.strftime("%H:%M"),
            arr_str=arr_t.strftime("%H:%M"),
            date_label=f"{DAY_NAMES[day_of_week]}, {day_of_month} {MONTH_NAMES[month]} 2024",
            elapsed_min=crs_elapsed,
            distance_mi=distance,
            is_weekend=is_wknd,
        )

        render_section("Hasil Prediksi Model")
        col_rf, col_xgb = st.columns(2, gap="medium")
        with col_rf:
            render_model_card("Random Forest", "Bagging", rf_pred, rf_prob)
        with col_xgb:
            render_model_card("XGBoost", "Boosting", xgb_pred, xgb_prob)

        if rf_pred != xgb_pred:
            st.markdown(
                '<div class="chart-note">'
                '<strong>Keputusan berbeda pada threshold 50%:</strong> Random Forest (bagging paralel) dan '
                'XGBoost (boosting sekuensial) memiliki tingkat sensitivitas berbeda terhadap kelas '
                '<em>Delayed</em>. Gunakan grafik di bawah untuk melihat selisih probabilitas mentahnya.'
                '</div>',
                unsafe_allow_html=True,
            )

        fig_prob = go.Figure(
            go.Bar(
                x=[rf_prob * 100, xgb_prob * 100],
                y=["Random Forest", "XGBoost"],
                orientation="h",
                marker=dict(color=["#38BDF8", "#FF7A00"], line=dict(width=0)),
                text=[f"<b>{rf_prob * 100:.1f}%</b>", f"<b>{xgb_prob * 100:.1f}%</b>"],
                textposition="outside",
                hovertemplate="%{y}: %{x:.2f}% kemungkinan delayed<extra></extra>",
            )
        )
        fig_prob.add_vline(
            x=50,
            line_dash="dash",
            line_color="#CBD5E1",
            annotation_text="Threshold 50%",
            annotation_position="top",
            annotation_font=dict(color="#CBD5E1", size=11),
        )
        fig_prob.update_layout(
            title="Perbandingan Probabilitas Keterlambatan (%)",
            xaxis=dict(range=[0, 114], title="Probabilitas Delayed (%)"),
            yaxis=dict(title=""),
        )
        st.plotly_chart(style_dark_fig(fig_prob, height=235, top_margin=50), width="stretch")


# ---------------------------------------------------------------------------
# PAGE 2 — Evaluasi & Perbandingan
# ---------------------------------------------------------------------------
elif page == "Evaluasi & Perbandingan":
    rf_m, xgb_m = meta["rf_metrics"], meta["xgb_metrics"]
    test_total = meta["class_counts_test"].get("0", 0) + meta["class_counts_test"].get("1", 0)

    render_hero(
        "MODEL BENCHMARK • HELD-OUT TEST SET",
        "Evaluasi & Perbandingan Model",
        f"Hasil pengujian jujur pada {test_total:,} data uji asli tanpa SMOTE untuk membandingkan trade-off Accuracy, Precision, Recall, F1-Score, dan ROC-AUC.",
        badge_cls="badge-sky",
    )

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card(
            "Data Bersih",
            f"{meta['clean_rows']:,}",
            f"Test set asli: {test_total:,} baris",
            accent="slate",
        )
    with k2:
        render_kpi_card(
            "Fitur Input",
            f"{meta['feature_count']} Fitur",
            f"{meta['raw_feature_count']} raw + 3 eng ({meta['encoded_feature_count']} encoded)",
            accent="green",
        )
    with k3:
        render_kpi_card(
            "F1-Score RF",
            f"{rf_m['f1'] * 100:.2f}%",
            f"Recall {rf_m['recall'] * 100:.2f}% • AUC {rf_m['roc_auc']:.4f}",
            accent="sky",
        )
    with k4:
        render_kpi_card(
            "F1-Score XGBoost",
            f"{xgb_m['f1'] * 100:.2f}%",
            f"Recall {xgb_m['recall'] * 100:.2f}% • AUC {xgb_m['roc_auc']:.4f}",
            accent="orange",
        )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    render_section("Tabel Metrik Perbandingan")
    comp_df = pd.DataFrame([
        {
            "Model": "Random Forest (Bagging)",
            "Accuracy": f"{rf_m['accuracy'] * 100:.2f}%",
            "Precision": f"{rf_m['precision'] * 100:.2f}%",
            "Recall": f"{rf_m['recall'] * 100:.2f}%",
            "F1-Score": f"{rf_m['f1'] * 100:.2f}%",
            "ROC-AUC": f"{rf_m['roc_auc']:.4f}",
        },
        {
            "Model": "XGBoost (Boosting)",
            "Accuracy": f"{xgb_m['accuracy'] * 100:.2f}%",
            "Precision": f"{xgb_m['precision'] * 100:.2f}%",
            "Recall": f"{xgb_m['recall'] * 100:.2f}%",
            "F1-Score": f"{xgb_m['f1'] * 100:.2f}%",
            "ROC-AUC": f"{xgb_m['roc_auc']:.4f}",
        },
    ])
    st.dataframe(comp_df, width="stretch", hide_index=True)

    maj_pct = (meta["class_counts_test"].get("0", 0) / max(test_total, 1)) * 100.0
    st.markdown(
        f'<div class="chart-note">'
        f'<strong>Catatan Analisis:</strong> Mayoritas data uji adalah <em>On-Time</em> (<strong>{maj_pct:.2f}%</strong>). '
        f'Pada threshold default 50%, <strong>XGBoost</strong> lebih unggul di Accuracy &amp; ROC-AUC (urutan probabilitas terbaik), '
        f'sementara <strong>Random Forest</strong> jauh lebih sensitif menangkap risiko keterlambatan (Recall &amp; F1-Score lebih tinggi).'
        f'</div>',
        unsafe_allow_html=True,
    )

    metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    fig_cmp = go.Figure(
        data=[
            go.Bar(
                name="Random Forest",
                x=metric_labels,
                y=[rf_m[k] for k in metric_keys],
                marker_color="#38BDF8",
                text=[f"{rf_m[k]:.3f}" for k in metric_keys],
                textposition="outside",
                hovertemplate="Random Forest — %{x}: %{y:.4f}<extra></extra>",
            ),
            go.Bar(
                name="XGBoost",
                x=metric_labels,
                y=[xgb_m[k] for k in metric_keys],
                marker_color="#FF7A00",
                text=[f"{xgb_m[k]:.3f}" for k in metric_keys],
                textposition="outside",
                hovertemplate="XGBoost — %{x}: %{y:.4f}<extra></extra>",
            ),
        ]
    )
    fig_cmp.update_layout(
        barmode="group",
        bargap=0.25,
        yaxis=dict(range=[0, 1.08], title="Skor"),
        title="Perbandingan Metrik (Test Set Asli)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    st.plotly_chart(style_dark_fig(fig_cmp, height=360, top_margin=64), width="stretch")

    render_section("Confusion Matrix (Test Set Asli)")
    cm_c1, cm_c2 = st.columns(2, gap="medium")
    with cm_c1:
        st.plotly_chart(
            make_cm_figure(rf_m["cm"], "Random Forest — Confusion Matrix"),
            width="stretch",
        )
    with cm_c2:
        st.plotly_chart(
            make_cm_figure(xgb_m["cm"], "XGBoost — Confusion Matrix"),
            width="stretch",
        )

    render_section("Top 12 Feature Importance")
    fi_c1, fi_c2 = st.columns(2, gap="medium")
    for col, title, fi_list, bar_color in [
        (fi_c1, "Random Forest — Top 12 Fitur", meta["top_features_rf"], "#38BDF8"),
        (fi_c2, "XGBoost — Top 12 Fitur", meta["top_features_xgb"], "#FF7A00"),
    ]:
        with col:
            fi_df = pd.DataFrame(fi_list).sort_values("importance", ascending=True)
            max_imp = max((float(x["importance"]) for x in fi_list), default=0.1)
            fig_fi = px.bar(
                fi_df,
                x="importance",
                y="feature",
                orientation="h",
                title=title,
                text=fi_df["importance"].map(lambda v: f"{v:.3f}"),
            )
            fig_fi.update_traces(
                marker_color=bar_color,
                textposition="outside",
                hovertemplate="%{y}: %{x:.5f}<extra></extra>",
            )
            fig_fi.update_layout(
                xaxis=dict(title="Importance", range=[0, max_imp * 1.24]),
                yaxis_title="",
            )
            st.plotly_chart(style_dark_fig(fig_fi, height=390, top_margin=52), width="stretch")


# ---------------------------------------------------------------------------
# PAGE 3 — Dataset & Anti-Leakage
# ---------------------------------------------------------------------------
else:
    render_hero(
        "DATA GOVERNANCE & TRANSPARENCY",
        "Dataset & Pencegahan Data Leakage",
        f"Alur preprocessing ketat pada {meta['dataset_name']} untuk menjamin evaluasi realistis tanpa kebocoran informasi pasca-keberangkatan.",
        badge_cls="badge-green",
    )

    st.markdown(
        f'<div class="panel-box">'
        f'<strong>Sumber Dataset:</strong> '
        f'<a href="{html.escape(meta["dataset_url"])}" target="_blank" style="color:#FF9F43;text-decoration:none;font-weight:600;">'
        f'{html.escape(meta["dataset_name"])} (Kaggle) ↗</a> &nbsp;•&nbsp; '
        f'<span style="color:#9BA6B8;">Target biner: <strong style="color:#4ADE80;">0 = On-Time</strong> (&lt; 15m) vs '
        f'<strong style="color:#FF9F43;">1 = Delayed</strong> (≥ 15m)</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    render_section("Alur Pipeline Anti-Leakage")
    smote_desc = "Aktif di train saja" if meta["smote_applied"] else "Tidak diperlukan"
    n_drop = len(meta["dropped_leakage_cols"])
    st.markdown(
        '<div class="pipeline-grid">'
        f'<div class="pipe-step"><div class="pipe-num">1</div><div class="pipe-title">Sampling</div><div class="pipe-desc">{meta["clean_rows"]:,} baris lintas 12 bulan</div></div>'
        f'<div class="pipe-step"><div class="pipe-num">2</div><div class="pipe-title">Anti-Leakage</div><div class="pipe-desc">Buang {n_drop} kolom pasca-terbang</div></div>'
        '<div class="pipe-step"><div class="pipe-num">3</div><div class="pipe-title">Split 80:20</div><div class="pipe-desc">Stratified sebelum transform</div></div>'
        f'<div class="pipe-step"><div class="pipe-num">4</div><div class="pipe-title">Transform</div><div class="pipe-desc">Fit di train → {meta["encoded_feature_count"]} fitur</div></div>'
        f'<div class="pipe-step"><div class="pipe-num">5</div><div class="pipe-title">SMOTE</div><div class="pipe-desc">{smote_desc}</div></div>'
        '<div class="pipe-step"><div class="pipe-num">6</div><div class="pipe-title">Evaluasi</div><div class="pipe-desc">Test set asli tanpa SMOTE</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([1.25, 1], gap="medium")
    with c1:
        render_section("Distribusi Kelas Sebelum & Sesudah SMOTE")
        splits = [
            ("Total Sampel", meta["class_counts_full"]),
            ("Train (Pre-SMOTE)", meta["class_counts_train_before"]),
            ("Train (Post-SMOTE)", meta["class_counts_train_after"]),
            ("Test (Asli)", meta["class_counts_test"]),
        ]
        fig_dist = go.Figure(
            data=[
                go.Bar(
                    name="On-Time (0)",
                    x=[s[0] for s in splits],
                    y=[s[1].get("0", 0) for s in splits],
                    marker_color="#22C55E",
                    text=[f"{s[1].get('0', 0):,}" for s in splits],
                    textposition="inside",
                ),
                go.Bar(
                    name="Delayed (1)",
                    x=[s[0] for s in splits],
                    y=[s[1].get("1", 0) for s in splits],
                    marker_color="#FF7A00",
                    text=[f"{s[1].get('1', 0):,}" for s in splits],
                    textposition="inside",
                ),
            ]
        )
        fig_dist.update_layout(
            barmode="stack",
            title="Komposisi Kelas per Partition",
            yaxis_title="Jumlah Penerbangan",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        )
        st.plotly_chart(style_dark_fig(fig_dist, height=340, top_margin=64), width="stretch")

    with c2:
        render_section("Versi Library Saat Training")
        ver_df = pd.DataFrame([{"Library": k, "Versi": v} for k, v in meta["versions"].items()])
        st.dataframe(ver_df, width="stretch", hide_index=True)

    dist_df = pd.DataFrame([
        {
            "Split": "Total Sampel",
            "On-Time (0)": meta["class_counts_full"].get("0", 0),
            "Delayed (1)": meta["class_counts_full"].get("1", 0),
        },
        {
            "Split": "Train (Sebelum SMOTE)",
            "On-Time (0)": meta["class_counts_train_before"].get("0", 0),
            "Delayed (1)": meta["class_counts_train_before"].get("1", 0),
        },
        {
            "Split": "Train (Sesudah SMOTE)",
            "On-Time (0)": meta["class_counts_train_after"].get("0", 0),
            "Delayed (1)": meta["class_counts_train_after"].get("1", 0),
        },
        {
            "Split": "Test (Tetap Asli)",
            "On-Time (0)": meta["class_counts_test"].get("0", 0),
            "Delayed (1)": meta["class_counts_test"].get("1", 0),
        },
    ])
    with st.expander("Lihat tabel angka distribusi kelas"):
        st.dataframe(dist_df, width="stretch", hide_index=True)

    render_section(f"{meta['feature_count']} Fitur Pra-Keberangkatan ({meta['encoded_feature_count']} Kolom Setelah Encoding)")
    st.caption("Biru = fitur mentah jadwal • Oranye = fitur hasil feature engineering")
    render_chips(
        meta["all_features"],
        lambda f: "chip-eng" if f in ENGINEERED_FEATURES else "chip-raw",
    )

    render_section(f"{n_drop} Kolom Data Leakage & Filter yang Dibuang")
    st.caption("Kolom berikut hanya diketahui saat/setelah pesawat berangkat atau mendarat sehingga sengaja dikeluarkan agar prediksi tetap realistis.")
    render_chips(meta["dropped_leakage_cols"], lambda _: "chip-drop")