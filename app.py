"""MycoSpace NEXUS 2026 — Phase 4 Functional Streamlit Web Prototype.

Launch with:
    .venv/bin/streamlit run app.py

Thin presentation layer over :mod:`mycospace.ui_adapter` and the tested Phase 1–3
backend engine. All metrics, route conductances, plans, pressure integrals, and
counterfactual updates come from real backend execution stored in ``st.session_state``
so UI rerenders never rerun simulations or apply duplicate learning updates.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from decimal import Decimal, InvalidOperation

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from mycospace.custom_warehouse import (
    VALID_STORAGE_CLASSES,
    CustomWarehouseConfigDraft,
    EventDraft,
    InventoryDraft,
    ProductDraft,
    RouteDraft,
    ShelfDraft,
    WarehouseEnvelopeDraft,
    ZoneDraft,
    build_csv_templates,
    build_sample_custom_draft,
    export_custom_warehouse_csvs,
    export_custom_warehouse_zip,
    parse_and_validate_csv_uploads,
    validate_and_compile_custom_warehouse,
)
from mycospace.errors import MycoSpaceError, ValidationError
from mycospace.network import (
    DEFAULT_DECAY_RATE,
    DEFAULT_INITIAL_CONDUCTANCE,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MAX_CONDUCTANCE,
    DEFAULT_MIN_CONDUCTANCE,
)
from mycospace.operations import check_availability, run_optimization
from mycospace.planning import PlanStatus
from mycospace.scenarios import LEARNING_DEFAULT_SEED
from mycospace.shelf_identification import build_synthetic_shelf_catalog
from mycospace.synthetic import build_synthetic_inventory
from mycospace.ui_adapter import (
    ARM_KEYS,
    ARM_LABELS,
    DashboardRunBundle,
    ExperimentRequest,
    ShelfIdentificationView,
    ZoneOverviewRow,
    available_route_choices,
    build_zone_overview,
    execute_custom_dashboard_experiment,
    execute_dashboard_experiment,
    extract_comparison_rows,
    extract_conductance_history,
    extract_decision_details,
    extract_episode_routes,
    extract_shelf_identification,
    get_arm_episode,
)

st.set_page_config(
    page_title="MycoSpace — Adaptive Warehouse Intelligence",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# MycoSpace Botanical Minimal styling (Stitch design system: warm cream + deep forest green)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Archivo:wght@500;600;700&family=Commissioner:wght@400;500;600&family=Spline+Sans+Mono:wght@400;500;600&display=swap');

    :root {
        --myco-primary: #003629;
        --myco-primary-container: #1B4D3E;
        --myco-on-primary-container: #8ABDA9;
        --myco-secondary: #50625B;
        --myco-secondary-container: #D0E4DA;
        --myco-on-secondary-container: #22342D;
        --myco-surface: #FCF9F1;
        --myco-surface-lowest: #FFFFFF;
        --myco-surface-low: #F6F3EB;
        --myco-surface-mid: #F1EEE6;
        --myco-surface-high: #EBE8E0;
        --myco-on-surface: #1C1C17;
        --myco-on-surface-variant: #404945;
        --myco-outline: #707974;
        --myco-outline-variant: #C0C9C3;
        --myco-warning: #8C5A00;
        --myco-warning-container: #FEF3C7;
        --myco-error: #BA1A1A;
        --myco-error-container: #FFDAD6;
        --myco-on-error-container: #93000A;
    }

    html, body, [class*="css"] {
        font-family: 'Commissioner', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--myco-on-surface);
        background-color: var(--myco-surface);
    }

    h1, h2, h3, h4, .myco-headline {
        font-family: 'Archivo', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--myco-on-surface);
        letter-spacing: -0.02em;
    }

    code, pre, [data-testid="stMetricValue"], .myco-mono {
        font-family: 'Spline Sans Mono', monospace !important;
        font-variant-numeric: tabular-nums;
    }

    /* Main workspace canvas */
    [data-testid="stAppViewContainer"] {
        background-color: var(--myco-surface);
    }
    [data-testid="stHeader"] {
        background: transparent !important;
        border-bottom: none !important;
        pointer-events: none;
    }
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    [data-testid="stSidebarHeader"],
    [data-testid="stSidebarCollapseButton"],
    [data-testid="stExpandSidebarButton"],
    [data-testid="collapsedControl"] {
        display: none !important;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    /* Permanent Sidebar on surface-container-low (Stitch 300px Botanical Minimal) */
    [data-testid="stSidebar"] {
        background-color: var(--myco-surface-low);
        border-right: 1px solid var(--myco-outline-variant);
        min-width: 300px !important;
        max-width: 300px !important;
        width: 300px !important;
        transform: none !important;
        visibility: visible !important;
    }
    [data-testid="stSidebarUserContent"] {
        padding: 1.25rem 1.25rem 1.35rem 1.25rem;
        display: flex;
        flex-direction: column;
        min-height: 100vh;
    }
    [data-testid="stSidebarUserContent"] > div:first-child,
    [data-testid="stSidebarUserContent"] > div:first-child > [data-testid="stVerticalBlock"] {
        flex: 1;
        display: flex;
        flex-direction: column;
        gap: 0.65rem !important;
    }
    [data-testid="stSidebarUserContent"] > div:first-child > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"]:last-child,
    [data-testid="stSidebarUserContent"] > div:first-child > [data-testid="stVerticalBlock"] > div:last-child {
        margin-top: auto !important;
        padding-top: 1.25rem;
    }
    [data-testid="stSidebar"] h3 {
        font-family: 'Archivo', sans-serif;
        font-size: 1rem;
        font-weight: 600;
        color: var(--myco-on-surface);
        letter-spacing: -0.01em;
        margin-top: 0;
        margin-bottom: 0.45rem;
    }
    [data-testid="stSidebar"] label p {
        font-family: 'Commissioner', sans-serif !important;
        font-size: 0.76rem !important;
        font-weight: 500 !important;
        color: var(--myco-on-surface) !important;
    }

    /* Inputs, Steppers & Selectboxes */
    [data-testid="stSidebar"] input,
    [data-testid="stSidebar"] [data-baseweb="select"] > div,
    [data-testid="stSidebar"] [data-baseweb="input"] > div,
    .stSelectbox [data-baseweb="select"] > div {
        background-color: var(--myco-surface-lowest) !important;
        border-color: var(--myco-outline-variant) !important;
        border-radius: 8px !important;
        color: var(--myco-on-surface) !important;
        font-size: 0.84rem !important;
        transition: border-color 120ms ease-out, box-shadow 120ms ease-out;
    }
    [data-testid="stSidebar"] [data-testid="stNumberInput"] input,
    [data-testid="stSidebar"] [data-testid="stTextInput"] input {
        font-family: 'Spline Sans Mono', monospace !important;
        font-size: 0.82rem !important;
        font-variant-numeric: tabular-nums;
    }
    [data-testid="stSidebar"] [data-testid="stNumberInput"] button {
        background-color: transparent !important;
        color: var(--myco-on-surface-variant) !important;
        border-left: 1px solid var(--myco-outline-variant) !important;
    }
    [data-testid="stSidebar"] [data-testid="stNumberInput"] button:hover {
        background-color: var(--myco-surface-mid) !important;
        color: var(--myco-on-surface) !important;
    }
    [data-testid="stSidebar"] input:disabled,
    [data-testid="stSidebar"] [data-baseweb="input"]:has(input:disabled) > div {
        background-color: var(--myco-surface-mid) !important;
        color: var(--myco-on-surface-variant) !important;
        -webkit-text-fill-color: var(--myco-on-surface-variant) !important;
        opacity: 1 !important;
    }
    [data-testid="stSidebar"] input:focus,
    [data-testid="stSidebar"] [data-baseweb="select"] > div:focus-within,
    [data-testid="stSidebar"] [data-baseweb="input"] > div:focus-within {
        border-color: var(--myco-primary) !important;
    }

    /* Sidebar Accordion (hairline divider style matching Stitch) */
    [data-testid="stSidebar"] [data-testid="stExpander"] {
        background-color: transparent !important;
        border: none !important;
        border-top: 1px solid var(--myco-outline-variant) !important;
        border-radius: 0 !important;
        padding-top: 0.25rem;
    }
    [data-testid="stSidebar"] [data-testid="stExpander"] summary {
        padding-left: 0 !important;
        padding-right: 0 !important;
        font-family: 'Commissioner', sans-serif !important;
        font-size: 0.78rem !important;
        font-weight: 500 !important;
        color: var(--myco-on-surface) !important;
    }
    .myco-sidebar-divider {
        border-top: 1px solid var(--myco-outline-variant);
        margin: 0.35rem 0 0.35rem 0;
    }

    /* Primary & Secondary Buttons */
    button[kind="primary"] {
        background-color: var(--myco-primary) !important;
        color: #FFFFFF !important;
        border: 1px solid var(--myco-primary) !important;
        border-radius: 8px !important;
        font-family: 'Commissioner', sans-serif !important;
        font-weight: 500 !important;
        transition: background-color 120ms ease-out !important;
    }
    button[kind="primary"]:hover {
        background-color: var(--myco-primary-container) !important;
        border-color: var(--myco-primary-container) !important;
    }
    button[kind="secondary"] {
        background-color: var(--myco-surface-lowest) !important;
        color: var(--myco-on-surface) !important;
        border: 1px solid var(--myco-outline-variant) !important;
        border-radius: 8px !important;
        font-family: 'Commissioner', sans-serif !important;
        font-weight: 500 !important;
        transition: background-color 120ms ease-out !important;
    }
    button[kind="secondary"]:hover {
        background-color: var(--myco-surface-mid) !important;
        border-color: var(--myco-outline) !important;
    }

    /* Equal-height columns & Metric KPI Cards */
    [data-testid="stHorizontalBlock"] {
        align-items: stretch !important;
    }
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] > div,
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] > div > [data-testid="stVerticalBlock"],
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] > div > [data-testid="stVerticalBlock"] > [data-testid="element-container"] {
        height: 100%;
    }
    [data-testid="stMetric"] {
        background-color: var(--myco-surface-lowest);
        border: 1px solid var(--myco-outline-variant);
        border-radius: 8px;
        padding: 1rem 1.15rem;
        height: 100%;
        min-height: 124px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    [data-testid="stMetricLabel"] {
        font-family: 'Commissioner', sans-serif;
        font-size: 0.78rem;
        font-weight: 500;
        color: var(--myco-on-surface-variant);
    }
    [data-testid="stMetricValue"] {
        font-size: 1.55rem;
        font-weight: 500;
        color: var(--myco-on-surface);
        letter-spacing: -0.02em;
    }
    [data-testid="stMetricDelta"] {
        font-family: 'Commissioner', sans-serif;
        font-size: 0.78rem;
    }

    /* Tabs */
    [data-baseweb="tab-list"] {
        gap: 0.5rem;
        border-bottom: 1px solid var(--myco-outline-variant);
        padding-bottom: 0;
    }
    [data-baseweb="tab"] {
        font-family: 'Commissioner', sans-serif;
        font-weight: 500;
        font-size: 0.9rem;
        color: var(--myco-on-surface-variant);
        padding: 0.55rem 0.9rem;
        border-radius: 6px 6px 0 0;
        transition: color 120ms ease-out, background-color 120ms ease-out;
    }
    [data-baseweb="tab"]:hover {
        color: var(--myco-on-surface);
        background-color: var(--myco-surface-mid);
    }
    [aria-selected="true"][data-baseweb="tab"] {
        color: var(--myco-primary) !important;
        font-weight: 600 !important;
    }
    [data-baseweb="tab-highlight"] {
        background-color: var(--myco-primary) !important;
        height: 2px !important;
    }

    /* Expanders & Bordered Chart Cards */
    [data-testid="stExpander"] {
        background-color: var(--myco-surface-low);
        border: 1px solid var(--myco-outline-variant) !important;
        border-radius: 8px !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: var(--myco-surface-lowest);
        border: 1px solid var(--myco-outline-variant) !important;
        border-radius: 8px !important;
        padding: 1rem 1.15rem !important;
    }
    .myco-chart-title {
        font-family: 'Archivo', sans-serif;
        font-size: 0.96rem;
        font-weight: 600;
        color: var(--myco-on-surface);
        letter-spacing: -0.01em;
        margin: 0 0 0.5rem 0;
    }

    /* Quiet Top Utility Bar */
    .myco-topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.75rem;
        padding: 0.55rem 0.9rem;
        margin-bottom: 1rem;
        background-color: var(--myco-surface-low);
        border: 1px solid var(--myco-outline-variant);
        border-radius: 8px;
    }
    .myco-topbar-left {
        display: flex;
        align-items: center;
        gap: 0.55rem;
    }
    .myco-dot {
        width: 8px;
        height: 8px;
        border-radius: 9999px;
        background-color: var(--myco-primary-container);
        display: inline-block;
    }
    .myco-topbar-brand {
        font-family: 'Archivo', sans-serif;
        font-weight: 600;
        font-size: 0.98rem;
        color: var(--myco-on-surface);
    }
    .myco-topbar-seed {
        font-family: 'Spline Sans Mono', monospace;
        font-size: 0.78rem;
        color: var(--myco-on-surface-variant);
        background-color: var(--myco-surface-mid);
        border: 1px solid var(--myco-outline-variant);
        border-radius: 6px;
        padding: 0.1rem 0.45rem;
    }
    .myco-status-pill {
        display: inline-flex;
        align-items: center;
        padding: 0.18rem 0.65rem;
        border-radius: 9999px;
        background-color: var(--myco-secondary-container);
        color: var(--myco-on-secondary-container);
        font-family: 'Commissioner', sans-serif;
        font-size: 0.75rem;
        font-weight: 600;
    }

    /* Botanical Frosted Hero Header */
    .myco-banner {
        position: relative;
        overflow: hidden;
        background:
            radial-gradient(circle at 12% 15%, rgba(208, 228, 218, 0.75) 0%, rgba(208, 228, 218, 0) 48%),
            radial-gradient(circle at 88% 85%, rgba(138, 189, 169, 0.35) 0%, rgba(138, 189, 169, 0) 52%),
            var(--myco-surface-low);
        border: 1px solid var(--myco-outline-variant);
        border-radius: 12px;
        padding: 1.5rem 1.75rem;
        margin-bottom: 1.35rem;
    }
    .myco-hero-grid {
        display: flex;
        flex-wrap: wrap;
        align-items: flex-end;
        justify-content: space-between;
        gap: 1.25rem;
    }
    .myco-eyebrow {
        font-family: 'Spline Sans Mono', monospace;
        font-size: 0.74rem;
        font-weight: 500;
        letter-spacing: 0.04em;
        color: var(--myco-primary-container);
        margin-bottom: 0.4rem;
    }
    .myco-hero-title {
        font-family: 'Archivo', sans-serif;
        font-size: 2.1rem;
        font-weight: 600;
        line-height: 1.15;
        letter-spacing: -0.03em;
        color: var(--myco-primary);
        margin: 0 0 0.25rem 0;
    }
    .myco-hero-subtitle {
        font-family: 'Commissioner', sans-serif;
        font-size: 0.95rem;
        color: var(--myco-on-surface-variant);
        margin: 0 0 0.65rem 0;
    }
    .myco-hero-desc {
        font-family: 'Commissioner', sans-serif;
        font-size: 0.85rem;
        line-height: 1.5;
        color: var(--myco-on-surface-variant);
        max-width: 740px;
        margin: 0;
    }
    .myco-hero-meta {
        display: flex;
        gap: 1.5rem;
        flex-shrink: 0;
    }
    .myco-meta-item {
        display: flex;
        flex-direction: column;
        gap: 0.15rem;
    }
    .myco-meta-label {
        font-family: 'Spline Sans Mono', monospace;
        font-size: 0.68rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--myco-on-surface-variant);
    }
    .myco-meta-val {
        font-family: 'Spline Sans Mono', monospace;
        font-size: 0.84rem;
        font-weight: 500;
        color: var(--myco-on-surface);
    }

    /* Section Header Bar */
    .myco-section-header {
        display: flex;
        flex-wrap: wrap;
        align-items: baseline;
        justify-content: space-between;
        gap: 0.5rem;
        margin: 0.35rem 0 0.85rem 0;
    }
    .myco-section-title {
        font-family: 'Archivo', sans-serif;
        font-size: 1.3rem;
        font-weight: 600;
        color: var(--myco-on-surface);
        letter-spacing: -0.015em;
        margin: 0;
    }
    .myco-section-cap {
        font-family: 'Spline Sans Mono', monospace;
        font-size: 0.78rem;
        color: var(--myco-on-surface-variant);
    }
    .myco-synth-tag {
        display: inline-flex;
        align-items: center;
        padding: 0.16rem 0.55rem;
        border-radius: 6px;
        background-color: var(--myco-surface-mid);
        color: var(--myco-on-surface-variant);
        border: 1px solid var(--myco-outline-variant);
        font-family: 'Spline Sans Mono', monospace;
        font-size: 0.72rem;
        font-weight: 500;
        letter-spacing: 0.03em;
    }

    /* Six-Zone Botanical Minimal Grid & Cards */
    .zones-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        grid-auto-rows: 1fr;
        gap: 1rem;
        margin-top: 0.75rem;
        margin-bottom: 1rem;
    }
    @media (max-width: 1024px) {
        .zones-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
    }
    @media (max-width: 640px) {
        .zones-grid {
            grid-template-columns: 1fr;
        }
    }
    .zone-card {
        background-color: var(--myco-surface-lowest);
        border: 1px solid var(--myco-outline-variant);
        border-radius: 8px;
        padding: 1.05rem 1.15rem;
        height: 100%;
        box-sizing: border-box;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        transition: border-color 120ms ease-out;
    }
    .zone-card:hover {
        border-color: var(--myco-primary);
    }
    .zone-card-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 0.5rem;
    }
    .zone-title {
        font-family: 'Archivo', sans-serif;
        font-weight: 600;
        font-size: 0.98rem;
        color: var(--myco-on-surface);
        line-height: 1.3;
    }
    .zone-classes {
        font-family: 'Commissioner', sans-serif;
        font-size: 0.78rem;
        color: var(--myco-on-surface-variant);
        margin-top: 0.18rem;
    }
    .zone-classes code {
        background-color: var(--myco-surface-mid);
        color: var(--myco-on-surface);
        padding: 0.08rem 0.35rem;
        border-radius: 4px;
        font-size: 0.74rem;
    }
    .zone-badge {
        display: inline-flex;
        align-items: center;
        padding: 0.15rem 0.55rem;
        border-radius: 9999px;
        font-family: 'Commissioner', sans-serif;
        font-size: 0.69rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        white-space: nowrap;
    }
    .zone-status-normal {
        background-color: var(--myco-secondary-container);
        color: var(--myco-on-secondary-container);
    }
    .zone-status-warning {
        background-color: var(--myco-warning-container);
        color: var(--myco-warning);
    }
    .zone-status-overflow {
        background-color: var(--myco-error-container);
        color: var(--myco-on-error-container);
    }
    .bar-track {
        width: 100%;
        height: 6px;
        background-color: var(--myco-surface-high);
        border-radius: 9999px;
        overflow: hidden;
        margin: 0.75rem 0;
    }
    .zone-footer {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        gap: 0.35rem;
        font-family: 'Spline Sans Mono', monospace;
        font-size: 0.75rem;
        font-variant-numeric: tabular-nums;
    }
    .zone-footer-used {
        color: var(--myco-on-surface);
        font-weight: 500;
    }
    .zone-footer-ceil {
        color: var(--myco-on-surface-variant);
    }

    @media (max-width: 768px) {
        .block-container {
            padding-top: 1rem;
            padding-left: 1rem;
            padding-right: 1rem;
        }
        .myco-hero-title {
            font-size: 1.65rem;
        }
        .myco-hero-meta {
            gap: 1rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session-state defaults & Reset management
# ---------------------------------------------------------------------------
_DEFAULTS: dict[str, object] = {
    "ctrl_app_mode": "demo",
    "ctrl_mode": "changing",
    "ctrl_seed": LEARNING_DEFAULT_SEED,
    "ctrl_episodes": 5,
    "ctrl_custom_episodes": 3,
    "ctrl_threshold_pct": "95",
    "ctrl_c0": str(DEFAULT_INITIAL_CONDUCTANCE),
    "ctrl_cmin": str(DEFAULT_MIN_CONDUCTANCE),
    "ctrl_cmax": str(DEFAULT_MAX_CONDUCTANCE),
    "ctrl_lr": str(DEFAULT_LEARNING_RATE),
    "ctrl_decay": str(DEFAULT_DECAY_RATE),
    "ctrl_vd_ref": "25000",
    "ctrl_dist_weight": "0.02",
    "ctrl_blocked_routes": [],
    "ctrl_custom_blocked_routes": [],
}


def _init_session_state() -> None:
    for key, val in _DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = list(val) if isinstance(val, list) else val
    if "run_bundle" not in st.session_state:
        st.session_state["run_bundle"] = None
    if "custom_run_bundle" not in st.session_state:
        st.session_state["custom_run_bundle"] = None
    if "custom_draft" not in st.session_state:
        st.session_state["custom_draft"] = CustomWarehouseConfigDraft()
    if "run_counter" not in st.session_state:
        st.session_state["run_counter"] = 0
    if "last_error" not in st.session_state:
        st.session_state["last_error"] = None
    if "shelf_view_cache" not in st.session_state:
        st.session_state["shelf_view_cache"] = {}
    if "custom_setup_expanded" not in st.session_state:
        st.session_state["custom_setup_expanded"] = True
    if "availability_result" not in st.session_state:
        st.session_state["availability_result"] = None
    if "optimization_result" not in st.session_state:
        st.session_state["optimization_result"] = None
    if "availability_counter" not in st.session_state:
        st.session_state["availability_counter"] = 0
    if "optimization_counter" not in st.session_state:
        st.session_state["optimization_counter"] = 0


def _invalidate_custom_runs() -> None:
    st.session_state["custom_run_bundle"] = None
    st.session_state["shelf_view_cache"] = {}
    st.session_state["availability_result"] = None
    st.session_state["optimization_result"] = None


def _sync_envelope_inputs(env: WarehouseEnvelopeDraft) -> None:
    st.session_state["cw_wh_name"] = env.warehouse_name
    st.session_state["cw_wh_len"] = env.length_m
    st.session_state["cw_wh_wid"] = env.width_m
    st.session_state["cw_wh_hei"] = env.height_m


def _reset_all() -> None:
    for key, val in _DEFAULTS.items():
        st.session_state[key] = list(val) if isinstance(val, list) else val
    st.session_state["run_bundle"] = None
    st.session_state["custom_run_bundle"] = None
    empty_draft = CustomWarehouseConfigDraft()
    st.session_state["custom_draft"] = empty_draft
    _sync_envelope_inputs(empty_draft.envelope)
    st.session_state["last_error"] = None
    st.session_state["shelf_view_cache"] = {}
    st.session_state["custom_setup_expanded"] = True
    st.session_state["availability_result"] = None
    st.session_state["optimization_result"] = None
    st.session_state["availability_counter"] = 0
    st.session_state["optimization_counter"] = 0
    st.session_state.pop("_just_ran", None)
    st.session_state.pop("custom_notice", None)


def _load_sample_custom() -> None:
    sample = build_sample_custom_draft()
    st.session_state["custom_draft"] = sample
    _sync_envelope_inputs(sample.envelope)
    _invalidate_custom_runs()
    st.session_state["custom_setup_expanded"] = False
    st.session_state["custom_notice"] = (
        "Loaded sample 4-zone custom warehouse ('North Regional Hub')."
    )


def _clear_custom_config() -> None:
    empty_draft = CustomWarehouseConfigDraft()
    st.session_state["custom_draft"] = empty_draft
    _sync_envelope_inputs(empty_draft.envelope)
    _invalidate_custom_runs()
    st.session_state["custom_setup_expanded"] = True
    st.session_state["custom_notice"] = "Cleared custom warehouse configuration."


def _save_envelope() -> None:
    cur: CustomWarehouseConfigDraft = st.session_state["custom_draft"]
    new_env = WarehouseEnvelopeDraft(
        warehouse_name=str(st.session_state.get("cw_wh_name", cur.envelope.warehouse_name)).strip(),
        length_m=str(st.session_state.get("cw_wh_len", cur.envelope.length_m)).strip(),
        width_m=str(st.session_state.get("cw_wh_wid", cur.envelope.width_m)).strip(),
        height_m=str(st.session_state.get("cw_wh_hei", cur.envelope.height_m)).strip(),
    )
    st.session_state["custom_draft"] = replace(cur, envelope=new_env)
    _invalidate_custom_runs()


def _save_zone() -> None:
    cur: CustomWarehouseConfigDraft = st.session_state["custom_draft"]
    zid = str(st.session_state.get("cw_zone_id", "")).strip()
    classes_sel = st.session_state.get("cw_zone_classes", ["ambient"])
    classes_str = "|".join(classes_sel) if isinstance(classes_sel, list) else str(classes_sel)
    new_row = ZoneDraft(
        zone_id=zid,
        name=str(st.session_state.get("cw_zone_name", "")).strip(),
        capacity_m3=str(st.session_state.get("cw_zone_cap", "")).strip(),
        storage_classes=classes_str,
        warning_threshold_pct=str(st.session_state.get("cw_zone_thresh", "95")).strip() or "95",
    )
    existing = [z for z in cur.zones if z.zone_id != zid] if zid else list(cur.zones)
    existing.append(new_row)
    st.session_state["custom_draft"] = replace(cur, zones=tuple(existing))
    _invalidate_custom_runs()


def _delete_zone() -> None:
    cur: CustomWarehouseConfigDraft = st.session_state["custom_draft"]
    target = str(st.session_state.get("cw_del_zone_id", "")).strip()
    if target:
        st.session_state["custom_draft"] = replace(
            cur, zones=tuple(z for z in cur.zones if z.zone_id != target)
        )
        _invalidate_custom_runs()


def _save_shelf() -> None:
    cur: CustomWarehouseConfigDraft = st.session_state["custom_draft"]
    sh_id = str(st.session_state.get("cw_sh_id", "")).strip()
    classes_sel = st.session_state.get("cw_sh_classes", ["ambient"])
    classes_str = "|".join(classes_sel) if isinstance(classes_sel, list) else str(classes_sel)
    mixed_bool = bool(st.session_state.get("cw_sh_mixed", True))
    new_row = ShelfDraft(
        shelf_id=sh_id,
        rack_id=str(st.session_state.get("cw_sh_rack", "")).strip(),
        zone_id=str(st.session_state.get("cw_sh_zone", "")).strip(),
        level=str(st.session_state.get("cw_sh_level", "1")).strip(),
        length_m=str(st.session_state.get("cw_sh_len", "")).strip(),
        width_m=str(st.session_state.get("cw_sh_wid", "")).strip(),
        height_m=str(st.session_state.get("cw_sh_hei", "")).strip(),
        capacity_m3=str(st.session_state.get("cw_sh_cap", "")).strip(),
        max_weight_kg=str(st.session_state.get("cw_sh_wt", "")).strip(),
        allowed_storage_classes=classes_str,
        allow_mixed_skus="true" if mixed_bool else "false",
        allowed_sku_ids=str(st.session_state.get("cw_sh_allowed_skus", "")).strip(),
    )
    existing = [s for s in cur.shelves if s.shelf_id != sh_id] if sh_id else list(cur.shelves)
    existing.append(new_row)
    st.session_state["custom_draft"] = replace(cur, shelves=tuple(existing))
    _invalidate_custom_runs()


def _delete_shelf() -> None:
    cur: CustomWarehouseConfigDraft = st.session_state["custom_draft"]
    target = str(st.session_state.get("cw_del_sh_id", "")).strip()
    if target:
        st.session_state["custom_draft"] = replace(
            cur, shelves=tuple(s for s in cur.shelves if s.shelf_id != target)
        )
        _invalidate_custom_runs()


def _save_route() -> None:
    cur: CustomWarehouseConfigDraft = st.session_state["custom_draft"]
    rid = str(st.session_state.get("cw_rt_id", "")).strip()
    new_row = RouteDraft(
        route_id=rid,
        origin_zone_id=str(st.session_state.get("cw_rt_orig", "")).strip(),
        destination_zone_id=str(st.session_state.get("cw_rt_dest", "")).strip(),
        distance_m=str(st.session_state.get("cw_rt_dist", "")).strip(),
    )
    existing = [r for r in cur.routes if r.route_id != rid] if rid else list(cur.routes)
    existing.append(new_row)
    st.session_state["custom_draft"] = replace(cur, routes=tuple(existing))
    _invalidate_custom_runs()


def _delete_route() -> None:
    cur: CustomWarehouseConfigDraft = st.session_state["custom_draft"]
    target = str(st.session_state.get("cw_del_rt_id", "")).strip()
    if target:
        st.session_state["custom_draft"] = replace(
            cur, routes=tuple(r for r in cur.routes if r.route_id != target)
        )
        _invalidate_custom_runs()


def _save_product() -> None:
    cur: CustomWarehouseConfigDraft = st.session_state["custom_draft"]
    sid = str(st.session_state.get("cw_sku_id", "")).strip()
    new_prod = ProductDraft(
        sku_id=sid,
        name=str(st.session_state.get("cw_sku_name", "")).strip(),
        storage_class=str(st.session_state.get("cw_sku_class", "ambient")).strip(),
        unit_volume_m3=str(st.session_state.get("cw_sku_vol", "")).strip(),
        length_m=str(st.session_state.get("cw_sku_len", "")).strip(),
        width_m=str(st.session_state.get("cw_sku_wid", "")).strip(),
        height_m=str(st.session_state.get("cw_sku_hei", "")).strip(),
        unit_weight_kg=str(st.session_state.get("cw_sku_wt", "")).strip(),
        incompatible_sku_ids=str(st.session_state.get("cw_sku_incomp", "")).strip(),
    )
    prods = [p for p in cur.products if p.sku_id != sid] if sid else list(cur.products)
    prods.append(new_prod)
    inv_list = list(cur.inventory)
    init_qty = str(st.session_state.get("cw_sku_init_qty", "")).strip()
    init_zone = str(st.session_state.get("cw_sku_init_zone", "")).strip()
    init_shelf = str(st.session_state.get("cw_sku_init_shelf", "")).strip()
    if init_qty and init_zone:
        inv_list = [
            i
            for i in inv_list
            if not (i.sku_id == sid and i.zone_id == init_zone and i.shelf_id == init_shelf)
        ]
        inv_list.append(InventoryDraft(sid, init_zone, init_qty, init_shelf))
    st.session_state["custom_draft"] = replace(
        cur, products=tuple(prods), inventory=tuple(inv_list)
    )
    _invalidate_custom_runs()


def _delete_product() -> None:
    cur: CustomWarehouseConfigDraft = st.session_state["custom_draft"]
    target = str(st.session_state.get("cw_del_sku_id", "")).strip()
    if target:
        st.session_state["custom_draft"] = replace(
            cur, products=tuple(p for p in cur.products if p.sku_id != target)
        )
        _invalidate_custom_runs()


def _save_inventory() -> None:
    cur: CustomWarehouseConfigDraft = st.session_state["custom_draft"]
    sid = str(st.session_state.get("cw_inv_sku", "")).strip()
    zid = str(st.session_state.get("cw_inv_zone", "")).strip()
    sh_id = str(st.session_state.get("cw_inv_shelf", "")).strip()
    qty = str(st.session_state.get("cw_inv_qty", "")).strip()
    existing = [
        i
        for i in cur.inventory
        if not (i.sku_id == sid and i.zone_id == zid and i.shelf_id == sh_id)
    ]
    existing.append(InventoryDraft(sid, zid, qty, sh_id))
    st.session_state["custom_draft"] = replace(cur, inventory=tuple(existing))
    _invalidate_custom_runs()


def _delete_inventory() -> None:
    cur: CustomWarehouseConfigDraft = st.session_state["custom_draft"]
    idx = st.session_state.get("cw_del_inv_idx", None)
    if isinstance(idx, int) and 0 <= idx < len(cur.inventory):
        inv_list = list(cur.inventory)
        inv_list.pop(idx)
        st.session_state["custom_draft"] = replace(cur, inventory=tuple(inv_list))
        _invalidate_custom_runs()


def _save_event() -> None:
    cur: CustomWarehouseConfigDraft = st.session_state["custom_draft"]
    ev_id = str(st.session_state.get("cw_ev_id", "")).strip()
    new_ev = EventDraft(
        event_id=ev_id,
        timestamp=str(st.session_state.get("cw_ev_ts", "")).strip(),
        event_type=str(st.session_state.get("cw_ev_type", "inbound")).strip(),
        sku_id=str(st.session_state.get("cw_ev_sku", "")).strip(),
        zone_id=str(st.session_state.get("cw_ev_zone", "")).strip(),
        quantity=str(st.session_state.get("cw_ev_qty", "")).strip(),
        shelf_id=str(st.session_state.get("cw_ev_shelf", "")).strip(),
        episode=str(st.session_state.get("cw_ev_ep", "1")).strip() or "1",
        note=str(st.session_state.get("cw_ev_note", "")).strip(),
    )
    existing = [e for e in cur.events if e.event_id != ev_id] if ev_id else list(cur.events)
    existing.append(new_ev)
    st.session_state["custom_draft"] = replace(cur, events=tuple(existing))
    _invalidate_custom_runs()


def _delete_event() -> None:
    cur: CustomWarehouseConfigDraft = st.session_state["custom_draft"]
    target = str(st.session_state.get("cw_del_ev_id", "")).strip()
    if target:
        st.session_state["custom_draft"] = replace(
            cur, events=tuple(e for e in cur.events if e.event_id != target)
        )
        _invalidate_custom_runs()


def _apply_pending_csv_upload() -> None:
    accepted = st.session_state.get("_pending_valid_upload")
    if isinstance(accepted, CustomWarehouseConfigDraft):
        st.session_state["custom_draft"] = accepted
        _sync_envelope_inputs(accepted.envelope)
        _invalidate_custom_runs()
        st.session_state["custom_setup_expanded"] = False
        st.session_state["custom_notice"] = (
            "Applied validated CSV configuration to current browser session."
        )


def _parse_decimal(raw: str, label: str) -> Decimal:
    cleaned = str(raw).strip()
    if not cleaned:
        raise ValueError(f"{label} cannot be empty.")
    try:
        val = Decimal(cleaned)
    except InvalidOperation as exc:
        raise ValueError(f"{label} must be a valid decimal number (got {raw!r}).") from exc
    if not val.is_finite():
        raise ValueError(f"{label} must be finite (got {raw!r}).")
    return val


def _parse_arrival_time(raw: str) -> datetime:
    text = raw.strip().replace("Z", "+00:00")
    try:
        value = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValidationError(
            "Arrival time must be ISO-8601, for example 2027-03-01T08:00:00+00:00."
        ) from exc
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValidationError("Arrival time must include a timezone offset.")
    return value


def _build_request_from_state(*, custom_mode: bool = False) -> ExperimentRequest:
    if custom_mode:
        return ExperimentRequest(
            mode="stationary",
            seed=0,
            num_episodes=int(st.session_state["ctrl_custom_episodes"]),
            threshold_pct=_parse_decimal(
                str(st.session_state["ctrl_threshold_pct"]), "Planning threshold (%)"
            ),
            initial_conductance=_parse_decimal(
                str(st.session_state["ctrl_c0"]), "Initial conductance C0"
            ),
            min_conductance=_parse_decimal(
                str(st.session_state["ctrl_cmin"]), "Minimum conductance C_min"
            ),
            max_conductance=_parse_decimal(
                str(st.session_state["ctrl_cmax"]), "Maximum conductance C_max"
            ),
            learning_rate=_parse_decimal(str(st.session_state["ctrl_lr"]), "Learning rate"),
            decay_rate=_parse_decimal(str(st.session_state["ctrl_decay"]), "Decay rate"),
            vd_reference_m4=_parse_decimal(
                str(st.session_state["ctrl_vd_ref"]), "VD_reference (m³·m)"
            ),
            distance_weight=_parse_decimal(
                str(st.session_state["ctrl_dist_weight"]), "Distance weight"
            ),
            extra_blocked_route_ids=frozenset(st.session_state["ctrl_custom_blocked_routes"]),
        )
    return ExperimentRequest(
        mode=str(st.session_state["ctrl_mode"]),
        seed=int(st.session_state["ctrl_seed"]),
        num_episodes=int(st.session_state["ctrl_episodes"]),
        threshold_pct=_parse_decimal(str(st.session_state["ctrl_threshold_pct"]), "Planning threshold (%)"),
        initial_conductance=_parse_decimal(str(st.session_state["ctrl_c0"]), "Initial conductance C0"),
        min_conductance=_parse_decimal(str(st.session_state["ctrl_cmin"]), "Minimum conductance C_min"),
        max_conductance=_parse_decimal(str(st.session_state["ctrl_cmax"]), "Maximum conductance C_max"),
        learning_rate=_parse_decimal(str(st.session_state["ctrl_lr"]), "Learning rate"),
        decay_rate=_parse_decimal(str(st.session_state["ctrl_decay"]), "Decay rate"),
        vd_reference_m4=_parse_decimal(str(st.session_state["ctrl_vd_ref"]), "VD_reference (m³·m)"),
        distance_weight=_parse_decimal(str(st.session_state["ctrl_dist_weight"]), "Distance weight"),
        extra_blocked_route_ids=frozenset(st.session_state["ctrl_blocked_routes"]),
    )


_init_session_state()

custom_draft: CustomWarehouseConfigDraft = st.session_state["custom_draft"]
custom_report = validate_and_compile_custom_warehouse(custom_draft)

# ---------------------------------------------------------------------------
# Sidebar: Simulation Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Simulation Controls")

    app_mode_labels = {
        "demo": "Demo Mode (Synthetic)",
        "custom": "Custom Warehouse Mode",
    }
    st.selectbox(
        "Workspace Mode",
        options=list(app_mode_labels.keys()),
        format_func=lambda k: app_mode_labels[k],
        key="ctrl_app_mode",
    )
    is_custom_mode = st.session_state["ctrl_app_mode"] == "custom"

    if not is_custom_mode:
        mode_labels = {
            "changing": "5-Episode Changing Conditions",
            "stationary": "Stationary 48h Multi-Episode Surge",
        }
        st.selectbox(
            "Experiment Regime",
            options=list(mode_labels.keys()),
            format_func=lambda k: mode_labels[k],
            key="ctrl_mode",
        )

        st.number_input(
            "Synthetic Warehouse Seed",
            min_value=0,
            max_value=999999,
            step=1,
            key="ctrl_seed",
            help="Deterministic RNG seed for the six-zone synthetic warehouse layout, opening stock, and demand.",
        )

        is_changing = st.session_state["ctrl_mode"] == "changing"
        st.number_input(
            "Episodes (48h each)",
            min_value=1,
            max_value=25,
            step=1,
            key="ctrl_episodes",
            disabled=is_changing,
            help="Fixed to 5 episodes in Changing Conditions mode; configurable (1–25) in Stationary mode.",
        )

        st.text_input(
            "Operational Planning Threshold (%)",
            key="ctrl_threshold_pct",
            help="Zone target ceiling percentage (50–100%). Default is 95%. Physical capacity remains strictly 100%.",
        )

        current_seed = int(st.session_state["ctrl_seed"])
        route_options = available_route_choices(current_seed)
        route_label_map = dict(route_options)
        valid_route_ids = [rid for rid, _ in route_options]
        # Keep selected blocked route IDs valid if seed changed
        st.session_state["ctrl_blocked_routes"] = [
            r for r in st.session_state["ctrl_blocked_routes"] if r in route_label_map
        ]
        st.multiselect(
            "Additional Blocked Routes",
            options=valid_route_ids,
            format_func=lambda r: route_label_map.get(r, r),
            key="ctrl_blocked_routes",
            help="Block specific directed routes across all episodes (in Changing mode, Episode 4 also blocks R-AB).",
        )
        run_disabled = False
    else:
        custom_multi_ep = (
            len(custom_report.compiled.episode_scenarios)
            if custom_report.compiled is not None
            else 0
        )
        st.number_input(
            "Episodes (48h each)",
            min_value=1,
            max_value=25,
            step=1,
            key="ctrl_custom_episodes",
            disabled=custom_multi_ep > 1,
            help=(
                f"Fixed to {custom_multi_ep} distinct episodes defined in custom events."
                if custom_multi_ep > 1
                else "Number of learning episodes to repeat on your custom warehouse scenario."
            ),
        )
        st.text_input(
            "Operational Planning Threshold (%)",
            key="ctrl_threshold_pct",
            help="Zone target ceiling percentage (50–100%). Physical capacity remains strictly 100%.",
        )
        custom_route_map = {
            r.route_id.strip(): (
                f"{r.route_id.strip()} ({r.origin_zone_id.strip()} -> "
                f"{r.destination_zone_id.strip()}, {r.distance_m.strip()} m)"
            )
            for r in custom_draft.routes
            if r.route_id.strip()
        }
        st.session_state["ctrl_custom_blocked_routes"] = [
            rid
            for rid in st.session_state["ctrl_custom_blocked_routes"]
            if rid in custom_route_map
        ]
        st.multiselect(
            "Additional Blocked Routes",
            options=sorted(custom_route_map.keys()),
            format_func=lambda rid: custom_route_map.get(rid, rid),
            key="ctrl_custom_blocked_routes",
            help="Block specific configured custom routes across episodes.",
        )
        run_disabled = not custom_report.is_simulation_ready
        if run_disabled and custom_report.readiness_blockers:
            st.caption(f"Run disabled: {custom_report.readiness_blockers[0]}")

    with st.expander("Adaptive Network & Reward Parameters", expanded=False):
        st.text_input("Initial Conductance (C0)", key="ctrl_c0")
        c_col1, c_col2 = st.columns(2)
        with c_col1:
            st.text_input("Min (C_min)", key="ctrl_cmin")
        with c_col2:
            st.text_input("Max (C_max)", key="ctrl_cmax")
        r_col1, r_col2 = st.columns(2)
        with r_col1:
            st.text_input("Learning Rate", key="ctrl_lr")
        with r_col2:
            st.text_input("Decay Rate", key="ctrl_decay")
        st.text_input(
            "VD_reference (m³·m)",
            key="ctrl_vd_ref",
            help="Positive physical volume-distance scale used to normalize transport cost K_a.",
        )
        st.text_input(
            "Distance Weight",
            key="ctrl_dist_weight",
            help="Marginal distance weight in handling_weight + distance_weight * effective_distance.",
        )

    btn_col1, btn_col2 = st.columns([1.65, 1])
    with btn_col1:
        run_clicked = st.button(
            "Run Simulation",
            type="primary",
            width="stretch",
            disabled=run_disabled,
        )
    with btn_col2:
        st.button("Reset", on_click=_reset_all, width="stretch")

if run_clicked:
    try:
        if is_custom_mode:
            if not custom_report.is_simulation_ready or custom_report.compiled is None:
                raise ValidationError(
                    "Custom warehouse is not ready for simulation: "
                    + "; ".join(custom_report.readiness_blockers)
                )
            req = _build_request_from_state(custom_mode=True)
            with st.spinner("Running 3-arm simulation on custom warehouse..."):
                bundle = execute_custom_dashboard_experiment(custom_report.compiled, req)
            st.session_state["custom_run_bundle"] = bundle
        else:
            req = _build_request_from_state(custom_mode=False)
            with st.spinner("Running 3-arm simulation..."):
                bundle = execute_dashboard_experiment(req)
            st.session_state["run_bundle"] = bundle
        st.session_state["run_counter"] = int(st.session_state["run_counter"]) + 1
        st.session_state["shelf_view_cache"] = {}
        st.session_state["last_error"] = None
        st.session_state["_just_ran"] = True
    except (MycoSpaceError, ValueError, TypeError) as exc:
        st.session_state["last_error"] = str(exc)
        st.session_state["_just_ran"] = False

just_ran = bool(st.session_state.pop("_just_ran", False))

# ---------------------------------------------------------------------------
# Header & Mode-Isolated Workspace Setup
# ---------------------------------------------------------------------------
active_bundle: DashboardRunBundle | None = (
    st.session_state["custom_run_bundle"]
    if is_custom_mode
    else st.session_state["run_bundle"]
)

preview_warning_msg: str | None = None
if not is_custom_mode:
    try:
        if active_bundle is not None:
            zone_rows = active_bundle.initial_zone_rows
            overview_seed = active_bundle.request.seed
            overview_thresh = active_bundle.request.threshold_pct
        else:
            preview_thresh = _parse_decimal(
                str(st.session_state["ctrl_threshold_pct"]), "Planning threshold (%)"
            )
            zone_rows = build_zone_overview(int(st.session_state["ctrl_seed"]), preview_thresh)
            overview_seed = int(st.session_state["ctrl_seed"])
            overview_thresh = preview_thresh
    except (MycoSpaceError, ValueError, TypeError) as exc:
        preview_warning_msg = f"Preview using default 95% threshold for Zone Overview ({exc})"
        zone_rows = build_zone_overview(LEARNING_DEFAULT_SEED, Decimal("95"))
        overview_seed = LEARNING_DEFAULT_SEED
        overview_thresh = Decimal("95")

    total_cap = sum((z.capacity_m3 for z in zone_rows), Decimal(0))
    total_occ = sum((z.occupied_m3 for z in zone_rows), Decimal(0))
    total_ceil = sum((z.planning_ceiling_m3 for z in zone_rows), Decimal(0))
    warn_zones = [z.zone_id for z in zone_rows if z.status in ("WARNING", "OVERFLOW")]
    eyebrow_text = f"SYNTHETIC DATA · DETERMINISTIC SIMULATION · SEED {overview_seed}"
    regime_label = (
        "5-Episode Adaptive"
        if st.session_state["ctrl_mode"] == "changing"
        else f"Stationary ({st.session_state['ctrl_episodes']} Ep)"
    )
    baseline_label = f"{len(zone_rows)} Zones · {total_cap:.0f} m³"
    status_pill_text = (
        f"Simulated {active_bundle.experiment.num_episodes} episodes"
        if active_bundle is not None
        else "Baseline ready"
    )
else:
    # Custom Mode: NEVER fall back to synthetic inventory
    try:
        overview_thresh = _parse_decimal(
            str(st.session_state["ctrl_threshold_pct"]), "Planning threshold (%)"
        )
        if not (Decimal("50") <= overview_thresh <= Decimal("100")):
            overview_thresh = Decimal("95")
    except (ValueError, TypeError):
        overview_thresh = Decimal("95")

    if active_bundle is not None:
        zone_rows = active_bundle.initial_zone_rows
    elif custom_report.compiled is not None:
        zone_rows = build_zone_overview(
            seed=0,
            threshold_pct=overview_thresh,
            snapshot=custom_report.compiled.inventory.snapshot(),
        )
    else:
        zone_rows = ()

    overview_seed = 0
    total_cap = sum((z.capacity_m3 for z in zone_rows), Decimal(0))
    total_occ = sum((z.occupied_m3 for z in zone_rows), Decimal(0))
    total_ceil = sum((z.planning_ceiling_m3 for z in zone_rows), Decimal(0))
    warn_zones = [z.zone_id for z in zone_rows if z.status in ("WARNING", "OVERFLOW")]
    wh_title = custom_draft.envelope.warehouse_name.strip() or "Custom Facility"
    eyebrow_text = f"CUSTOM WAREHOUSE · DETERMINISTIC SIMULATION · {wh_title.upper()}"
    regime_label = f"Custom ({st.session_state['ctrl_custom_episodes']} Ep)"
    baseline_label = (
        f"{len(zone_rows)} Zones · {total_cap:.0f} m³ usable"
        if zone_rows
        else f"{len(custom_draft.zones)} Zones configured"
    )
    if active_bundle is not None:
        status_pill_text = f"Simulated {active_bundle.experiment.num_episodes} episodes"
    elif custom_report.is_simulation_ready:
        status_pill_text = "Custom warehouse ready"
    else:
        status_pill_text = "Setup incomplete"

st.markdown(
    f"""
    <div class="myco-banner">
        <div class="myco-hero-grid">
            <div>
                <div class="myco-eyebrow">{eyebrow_text}</div>
                <h1 class="myco-hero-title">MycoSpace</h1>
                <p class="myco-hero-subtitle">Bio-Inspired Adaptive Warehouse Optimization</p>
            </div>
            <div class="myco-hero-meta">
                <div class="myco-meta-item">
                    <span class="myco-meta-label">Regime</span>
                    <span class="myco-meta-val">{regime_label}</span>
                </div>
                <div class="myco-meta-item">
                    <span class="myco-meta-label">Baseline</span>
                    <span class="myco-meta-val">{baseline_label}</span>
                </div>
                <div class="myco-meta-item">
                    <span class="myco-meta-label">Status</span>
                    <span class="myco-status-pill">{status_pill_text}</span>
                </div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if st.session_state["last_error"]:
    st.error(f"**Invalid Simulation Input:** {st.session_state['last_error']}")

if preview_warning_msg:
    st.warning(preview_warning_msg)

custom_notice = st.session_state.pop("custom_notice", None)
if is_custom_mode and custom_notice:
    st.success(str(custom_notice))

# ---------------------------------------------------------------------------
# Phase 5: Custom Warehouse Setup Workspace (Custom Mode Only)
# ---------------------------------------------------------------------------
if is_custom_mode:
    st.markdown(
        """
        <div class="myco-section-header">
            <h2 class="myco-section-title">Custom Warehouse Setup</h2>
            <span class="myco-synth-tag">SESSION-ISOLATED · NO SERVER STORAGE</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    qa_col1, qa_col2, qa_col3 = st.columns([1.4, 1.2, 2.4])
    with qa_col1:
        st.button(
            "Load Sample Custom Warehouse",
            key="btn_load_sample_custom",
            on_click=_load_sample_custom,
            width="stretch",
        )
    with qa_col2:
        st.button(
            "Clear Custom Data",
            key="btn_clear_custom",
            on_click=_clear_custom_config,
            width="stretch",
        )
    with qa_col3:
        if custom_report.is_simulation_ready:
            st.success("Configuration validated — click **Run Simulation** in the sidebar.")
        elif custom_report.issues:
            st.error(f"{len(custom_report.issues)} validation error(s) — Run Simulation disabled.")
        else:
            st.info(custom_report.readiness_blockers[0])

    setup_expanded = bool(st.session_state.get("custom_setup_expanded", True)) or bool(custom_report.issues)
    setup_expander_label = (
        f"Custom Warehouse Setup — {custom_draft.envelope.warehouse_name.strip() or 'Custom Facility'} "
        f"({len(custom_draft.zones)} Zones · {len(custom_draft.shelves)} Shelves · "
        f"{len(custom_draft.products)} SKUs · {len(custom_draft.events)} Events)"
    )
    with st.expander(setup_expander_label, expanded=setup_expanded):
        gross_vol = custom_report.gross_volume_m3
        usable_z_vol = custom_report.usable_zone_capacity_m3
        non_store_vol = custom_report.non_storage_volume_m3
        usable_sh_vol = custom_report.usable_shelf_capacity_m3
        eff_pct = (
            (usable_z_vol / gross_vol * Decimal("100"))
            if (gross_vol is not None and gross_vol > Decimal("0"))
            else Decimal("0")
        )

        ev1, ev2, ev3, ev4 = st.columns(4)
        ev1.metric(
            "Total Gross Building Volume",
            f"{gross_vol:.2f} m³" if gross_vol is not None else "Invalid",
            "Enclosed L × W × H envelope",
            delta_color="off",
        )
        ev2.metric(
            "Usable Zone Storage Capacity",
            f"{usable_z_vol:.2f} m³",
            f"{eff_pct:.1f}% of gross building volume" if gross_vol else "Sum of configured zones",
            delta_color="inverse" if (non_store_vol is not None and non_store_vol < 0) else "off",
        )
        ev3.metric(
            "Aisles & Non-Storage Volume",
            f"{non_store_vol:.2f} m³" if non_store_vol is not None else "—",
            "Gross minus usable zone capacity",
            delta_color="off",
        )
        ev4.metric(
            "Configured Shelf Bay Capacity",
            f"{usable_sh_vol:.2f} m³",
            f"{len(custom_draft.shelves)} shelf bay(s)",
            delta_color="off",
        )

        if custom_report.issues:
            with st.expander(
                f"Validation Errors ({len(custom_report.issues)}) — Must resolve before simulation",
                expanded=True,
            ):
                err_df = pd.DataFrame(
                    [
                        {
                            "Table": iss.table,
                            "Row": "—" if iss.row_number is None else str(iss.row_number),
                            "Field": iss.field,
                            "Error": iss.message,
                        }
                        for iss in custom_report.issues
                    ]
                )
                st.dataframe(err_df, width="stretch", hide_index=True)

        cfg_tab1, cfg_tab2, cfg_tab3 = st.tabs(
            [
                "1. Warehouse Configuration",
                "2. Product Catalog & Inventory",
                "3. CSV Import / Export",
            ]
        )

        sorted_classes = sorted(VALID_STORAGE_CLASSES)
        known_zone_ids = [z.zone_id for z in custom_draft.zones if z.zone_id.strip()]
        known_shelf_ids = [s.shelf_id for s in custom_draft.shelves if s.shelf_id.strip()]
        known_route_ids = [r.route_id for r in custom_draft.routes if r.route_id.strip()]
        known_sku_ids = [p.sku_id for p in custom_draft.products if p.sku_id.strip()]
        known_event_ids = [e.event_id for e in custom_draft.events if e.event_id.strip()]

        with cfg_tab1:
            if "cw_wh_name" not in st.session_state:
                _sync_envelope_inputs(custom_draft.envelope)

            with st.container(border=True):
                st.markdown(
                    '<div class="myco-chart-title">Warehouse Building Dimensions (Gross Envelope)</div>',
                    unsafe_allow_html=True,
                )
                b1, b2, b3, b4, b5 = st.columns([2.0, 1.0, 1.0, 1.0, 1.2])
                b1.text_input("Warehouse Name", key="cw_wh_name")
                b2.text_input("Length (m)", key="cw_wh_len")
                b3.text_input("Width (m)", key="cw_wh_wid")
                b4.text_input("Height (m)", key="cw_wh_hei")
                with b5:
                    st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
                    st.button(
                        "Save Envelope",
                        key="btn_save_envelope",
                        on_click=_save_envelope,
                        width="stretch",
                    )

            with st.container(border=True):
                st.markdown(
                    '<div class="myco-chart-title">Zones (Usable Storage Capacity & Compatible Classes)</div>',
                    unsafe_allow_html=True,
                )
                zc1, zc2, zc3, zc4, zc5, zc6 = st.columns([1.0, 1.6, 1.1, 1.8, 0.9, 1.0])
                zc1.text_input("Zone ID", key="cw_zone_id", placeholder="Z-AMB")
                zc2.text_input("Zone Name", key="cw_zone_name", placeholder="Ambient Racking")
                zc3.text_input("Usable Capacity (m³)", key="cw_zone_cap", placeholder="400")
                zc4.multiselect(
                    "Storage Classes",
                    options=sorted_classes,
                    default=["ambient"],
                    key="cw_zone_classes",
                )
                zc5.text_input("Threshold (%)", value="95", key="cw_zone_thresh")
                with zc6:
                    st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
                    st.button("Save Zone", key="btn_save_zone", on_click=_save_zone, width="stretch")

                if custom_draft.zones:
                    z_df = pd.DataFrame(
                        [
                            {
                                "Zone ID": z.zone_id,
                                "Name": z.name,
                                "Usable Capacity (m³)": z.capacity_m3,
                                "Storage Classes": z.storage_classes,
                                "Threshold (%)": z.warning_threshold_pct,
                            }
                            for z in custom_draft.zones
                        ]
                    )
                    st.dataframe(z_df, width="stretch", hide_index=True)
                    dz1, dz2 = st.columns([3, 1])
                    dz1.selectbox("Select Zone to Delete", options=known_zone_ids, key="cw_del_zone_id")
                    with dz2:
                        st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
                        st.button(
                            "Delete Zone", key="btn_del_zone", on_click=_delete_zone, width="stretch"
                        )

            with st.container(border=True):
                st.markdown(
                    '<div class="myco-chart-title">Racks & Shelves (Zone → Rack → Shelf Hierarchy)</div>',
                    unsafe_allow_html=True,
                )
                sc1, sc2, sc3, sc4, sc5 = st.columns(5)
                sc1.text_input("Shelf ID", key="cw_sh_id", placeholder="ZAMB-R1-S1")
                sc2.text_input("Rack ID", key="cw_sh_rack", placeholder="ZAMB-R1")
                sc3.text_input("Parent Zone ID", key="cw_sh_zone", placeholder="Z-AMB")
                sc4.text_input("Level", value="1", key="cw_sh_level")
                sc5.text_input("Shelf Capacity (m³)", key="cw_sh_cap", placeholder="120")

                sc6, sc7, sc8, sc9, sc10, sc11 = st.columns([1.0, 1.0, 1.0, 1.2, 1.8, 1.0])
                sc6.text_input("Shelf Length (m)", key="cw_sh_len", placeholder="8.0")
                sc7.text_input("Shelf Width (m)", key="cw_sh_wid", placeholder="2.4")
                sc8.text_input("Shelf Height (m)", key="cw_sh_hei", placeholder="2.2")
                sc9.text_input("Max Weight (kg)", key="cw_sh_wt", placeholder="24000")
                sc10.multiselect(
                    "Allowed Classes",
                    options=sorted_classes,
                    default=["ambient"],
                    key="cw_sh_classes",
                )
                with sc11:
                    st.checkbox("Mixed SKUs", value=True, key="cw_sh_mixed")
                    st.button("Save Shelf", key="btn_save_shelf", on_click=_save_shelf, width="stretch")

                if custom_draft.shelves:
                    sh_df = pd.DataFrame(
                        [
                            {
                                "Shelf ID": s.shelf_id,
                                "Rack ID": s.rack_id,
                                "Zone ID": s.zone_id,
                                "Level": s.level,
                                "L×W×H (m)": f"{s.length_m}×{s.width_m}×{s.height_m}",
                                "Capacity (m³)": s.capacity_m3,
                                "Max Weight (kg)": s.max_weight_kg,
                                "Classes": s.allowed_storage_classes,
                                "Mixed SKUs": s.allow_mixed_skus,
                            }
                            for s in custom_draft.shelves
                        ]
                    )
                    st.dataframe(sh_df, width="stretch", hide_index=True)
                    ds1, ds2 = st.columns([3, 1])
                    ds1.selectbox(
                        "Select Shelf to Delete", options=known_shelf_ids, key="cw_del_sh_id"
                    )
                    with ds2:
                        st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
                        st.button(
                            "Delete Shelf", key="btn_del_shelf", on_click=_delete_shelf, width="stretch"
                        )

            with st.container(border=True):
                st.markdown(
                    '<div class="myco-chart-title">Directed Routes Between Zones</div>',
                    unsafe_allow_html=True,
                )
                rc1, rc2, rc3, rc4, rc5 = st.columns([1.2, 1.2, 1.2, 1.2, 1.0])
                rc1.text_input("Route ID", key="cw_rt_id", placeholder="RT-AMB-BLK")
                rc2.text_input("Origin Zone ID", key="cw_rt_orig", placeholder="Z-AMB")
                rc3.text_input("Destination Zone ID", key="cw_rt_dest", placeholder="Z-BLK")
                rc4.text_input("Physical Distance (m)", key="cw_rt_dist", placeholder="28")
                with rc5:
                    st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
                    st.button("Save Route", key="btn_save_route", on_click=_save_route, width="stretch")

                if custom_draft.routes:
                    rt_df = pd.DataFrame(
                        [
                            {
                                "Route ID": r.route_id,
                                "Origin Zone": r.origin_zone_id,
                                "Destination Zone": r.destination_zone_id,
                                "Physical Distance (m)": r.distance_m,
                            }
                            for r in custom_draft.routes
                        ]
                    )
                    st.dataframe(rt_df, width="stretch", hide_index=True)
                    dr1, dr2 = st.columns([3, 1])
                    dr1.selectbox(
                        "Select Route to Delete", options=known_route_ids, key="cw_del_rt_id"
                    )
                    with dr2:
                        st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
                        st.button(
                            "Delete Route", key="btn_del_route", on_click=_delete_route, width="stretch"
                        )

        with cfg_tab2:
            with st.container(border=True):
                st.markdown(
                    '<div class="myco-chart-title">Product Catalog (SKUs & Phase 4.5 Physical Shelf Fit)</div>',
                    unsafe_allow_html=True,
                )
                pc1, pc2, pc3, pc4, pc5 = st.columns([1.1, 1.6, 1.1, 1.0, 1.0])
                pc1.text_input("SKU ID", key="cw_sku_id", placeholder="SKU-AMB-01")
                pc2.text_input("Product Name", key="cw_sku_name", placeholder="Dry Goods Pallet")
                pc3.selectbox("Storage Class", options=sorted_classes, key="cw_sku_class")
                pc4.text_input("Unit Volume (m³)", key="cw_sku_vol", placeholder="1.20")
                pc5.text_input("Unit Weight (kg)", key="cw_sku_wt", placeholder="220")

                pc6, pc7, pc8, pc9, pc10, pc11, pc12 = st.columns(
                    [0.9, 0.9, 0.9, 1.2, 0.9, 1.0, 1.1]
                )
                pc6.text_input("Length (m)", key="cw_sku_len", placeholder="1.20")
                pc7.text_input("Width (m)", key="cw_sku_wid", placeholder="0.80")
                pc8.text_input("Height (m)", key="cw_sku_hei", placeholder="1.25")
                pc9.text_input("Incompatible SKUs", key="cw_sku_incomp", placeholder="Optional")
                pc10.text_input("Init Qty", key="cw_sku_init_qty", placeholder="Optional")
                pc11.text_input("Init Zone", key="cw_sku_init_zone", placeholder="Optional")
                with pc12:
                    st.text_input("Init Shelf", key="cw_sku_init_shelf", placeholder="Optional")
                st.button(
                    "Add / Update Product",
                    key="btn_save_product",
                    on_click=_save_product,
                )

                if custom_draft.products:
                    prod_rows_ui = []
                    for p in custom_draft.products:
                        fit = custom_report.sku_shelf_fit.get(p.sku_id.strip())
                        dims_txt = (
                            f"{p.length_m}×{p.width_m}×{p.height_m}"
                            if (p.length_m and p.width_m and p.height_m)
                            else "—"
                        )
                        prod_rows_ui.append(
                            {
                                "SKU ID": p.sku_id,
                                "Name": p.name,
                                "Class": p.storage_class,
                                "Unit Vol (m³)": p.unit_volume_m3,
                                "L×W×H (m)": dims_txt,
                                "Unit Weight (kg)": p.unit_weight_kg or "—",
                                "Compatible Zones": (
                                    ", ".join(fit.compatible_zone_ids)
                                    if (fit and fit.compatible_zone_ids)
                                    else "—"
                                ),
                                "Phase 4.5 Shelf Fit": fit.status_label if fit else "INVALID",
                                "Fitting Shelves": (
                                    f"{len(fit.fitting_shelf_ids)} ({', '.join(fit.fitting_shelf_ids[:3])})"
                                    if (fit and fit.fitting_shelf_ids)
                                    else "0"
                                ),
                            }
                        )
                    st.dataframe(pd.DataFrame(prod_rows_ui), width="stretch", hide_index=True)
                    dp1, dp2 = st.columns([3, 1])
                    dp1.selectbox(
                        "Select Product to Delete", options=known_sku_ids, key="cw_del_sku_id"
                    )
                    with dp2:
                        st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
                        st.button(
                            "Delete Product",
                            key="btn_del_product",
                            on_click=_delete_product,
                            width="stretch",
                        )

            with st.container(border=True):
                st.markdown(
                    '<div class="myco-chart-title">Initial Inventory & Shelf Assignments</div>',
                    unsafe_allow_html=True,
                )
                ic1, ic2, ic3, ic4, ic5 = st.columns([1.2, 1.2, 1.0, 1.4, 1.1])
                ic1.text_input("Inventory SKU ID", key="cw_inv_sku", placeholder="SKU-AMB-01")
                ic2.text_input("Zone ID", key="cw_inv_zone", placeholder="Z-AMB")
                ic3.text_input("Quantity (units)", key="cw_inv_qty", placeholder="80")
                ic4.text_input("Shelf ID (optional)", key="cw_inv_shelf", placeholder="ZAMB-R1-S1")
                with ic5:
                    st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
                    st.button(
                        "Save Stock", key="btn_save_inv", on_click=_save_inventory, width="stretch"
                    )

                if custom_draft.inventory:
                    inv_ui_df = pd.DataFrame(
                        [
                            {
                                "Row #": idx,
                                "SKU ID": i.sku_id,
                                "Zone ID": i.zone_id,
                                "Quantity": i.quantity,
                                "Assigned Shelf": i.shelf_id or "unshelved",
                            }
                            for idx, i in enumerate(custom_draft.inventory)
                        ]
                    )
                    st.dataframe(inv_ui_df, width="stretch", hide_index=True)
                    di1, di2 = st.columns([3, 1])
                    di1.selectbox(
                        "Select Inventory Row to Delete",
                        options=list(range(len(custom_draft.inventory))),
                        format_func=lambda idx: (
                            f"Row {idx}: {custom_draft.inventory[idx].sku_id} @ "
                            f"{custom_draft.inventory[idx].zone_id} "
                            f"({custom_draft.inventory[idx].shelf_id or 'unshelved'})"
                        ),
                        key="cw_del_inv_idx",
                    )
                    with di2:
                        st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
                        st.button(
                            "Delete Stock",
                            key="btn_del_inv",
                            on_click=_delete_inventory,
                            width="stretch",
                        )

            with st.container(border=True):
                st.markdown(
                    '<div class="myco-chart-title">Scenario Inventory Events (Inbound / Outbound)</div>',
                    unsafe_allow_html=True,
                )
                ec1, ec2, ec3, ec4 = st.columns([1.1, 1.6, 1.0, 1.1])
                ec1.text_input("Event ID", key="cw_ev_id", placeholder="CEV-001")
                ec2.text_input(
                    "ISO-8601 Timestamp", key="cw_ev_ts", value="2027-03-01T09:00:00Z"
                )
                ec3.selectbox("Event Type", options=["inbound", "outbound"], key="cw_ev_type")
                ec4.text_input("Event SKU ID", key="cw_ev_sku", placeholder="SKU-AMB-01")

                ec5, ec6, ec7, ec8, ec9 = st.columns([1.0, 1.0, 1.2, 0.8, 1.2])
                ec5.text_input("Event Zone ID", key="cw_ev_zone", placeholder="Z-AMB")
                ec6.text_input("Event Quantity", key="cw_ev_qty", placeholder="115")
                ec7.text_input("Event Shelf (opt)", key="cw_ev_shelf", placeholder="")
                ec8.text_input("Episode", key="cw_ev_ep", value="1")
                with ec9:
                    st.text_input("Note", key="cw_ev_note", placeholder="Optional")
                st.button("Save Event", key="btn_save_event", on_click=_save_event)

                if custom_draft.events:
                    ev_ui_df = pd.DataFrame(
                        [
                            {
                                "Event ID": e.event_id,
                                "Timestamp": e.timestamp,
                                "Type": e.event_type,
                                "SKU ID": e.sku_id,
                                "Zone ID": e.zone_id,
                                "Quantity": e.quantity,
                                "Shelf": e.shelf_id or "—",
                                "Episode": e.episode,
                                "Note": e.note,
                            }
                            for e in custom_draft.events
                        ]
                    )
                    st.dataframe(ev_ui_df, width="stretch", hide_index=True)
                    de1, de2 = st.columns([3, 1])
                    de1.selectbox(
                        "Select Event to Delete", options=known_event_ids, key="cw_del_ev_id"
                    )
                    with de2:
                        st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
                        st.button(
                            "Delete Event",
                            key="btn_del_event",
                            on_click=_delete_event,
                            width="stretch",
                        )

        with cfg_tab3:
            with st.container(border=True):
                st.markdown(
                    '<div class="myco-chart-title">Download CSV Templates</div>',
                    unsafe_allow_html=True,
                )
                st.caption(
                    "Download self-consistent CSV templates for all six tables, edit in your spreadsheet tool, and upload below."
                )
                templates_map = build_csv_templates()
                t_cols = st.columns(3)
                for t_idx, (t_fname, t_csv) in enumerate(templates_map.items()):
                    with t_cols[t_idx % 3]:
                        st.download_button(
                            f"Template: {t_fname}",
                            data=t_csv.encode("utf-8"),
                            file_name=t_fname,
                            mime="text/csv",
                            key=f"dl_tpl_{t_fname}",
                            width="stretch",
                        )

            with st.container(border=True):
                st.markdown(
                    '<div class="myco-chart-title">Multi-CSV Upload & Atomic Row-Level Validation</div>',
                    unsafe_allow_html=True,
                )
                replace_unspec = st.checkbox(
                    "Replace unspecified tables with empty tables on import",
                    value=False,
                    key="custom_csv_replace_all",
                )
                uploaded_csvs = st.file_uploader(
                    "Upload one or more CSV files (zones, routes, shelves, products, inventory, events)",
                    type=["csv"],
                    accept_multiple_files=True,
                    key="custom_csv_uploader",
                )
                if uploaded_csvs:
                    upload_payload = {f.name: f.getvalue() for f in uploaded_csvs}
                    upload_result = parse_and_validate_csv_uploads(
                        upload_payload,
                        custom_draft,
                        replace_unspecified_tables=replace_unspec,
                    )
                    st.session_state["_pending_valid_upload"] = upload_result.accepted_draft

                    for prev in upload_result.previews:
                        t_badge = prev.table_name or "unrecognized schema"
                        with st.expander(
                            f"Preview: {prev.filename} → {t_badge} ({len(prev.rows)} row(s))",
                            expanded=False,
                        ):
                            if prev.rows:
                                st.dataframe(pd.DataFrame(list(prev.rows)), width="stretch", hide_index=True)
                            else:
                                st.caption("File contains 0 data rows.")

                    if not upload_result.is_valid:
                        st.error(
                            f"**Upload Rejected ({len(upload_result.issues)} error(s))** — "
                            "Atomic validation failed; zero changes were applied to your session."
                        )
                        up_err_df = pd.DataFrame(
                            [
                                {
                                    "Table / File": iss.table,
                                    "Row": "—" if iss.row_number is None else str(iss.row_number),
                                    "Field": iss.field,
                                    "Validation Error": iss.message,
                                }
                                for iss in upload_result.issues
                            ]
                        )
                        st.dataframe(up_err_df, width="stretch", hide_index=True)
                    else:
                        st.success(
                            f"**Validation Passed** — Tables ready to import: "
                            f"`{', '.join(upload_result.updated_tables)}`."
                        )

                    st.button(
                        "Apply Validated CSV Upload",
                        type="primary",
                        key="btn_apply_csv_upload",
                        on_click=_apply_pending_csv_upload,
                        disabled=not upload_result.is_valid,
                    )
                else:
                    st.session_state["_pending_valid_upload"] = None

            with st.container(border=True):
                st.markdown(
                    '<div class="myco-chart-title">Export Validated Configuration</div>',
                    unsafe_allow_html=True,
                )
                can_export = custom_report.is_valid and bool(custom_draft.zones)
                if can_export:
                    st.download_button(
                        "Download Validated Configuration Bundle (.zip)",
                        data=export_custom_warehouse_zip(custom_draft),
                        file_name="mycospace_custom_warehouse.zip",
                        mime="application/zip",
                        key="btn_download_custom_zip",
                    )
                    exp_csvs = export_custom_warehouse_csvs(custom_draft)
                    ex_cols = st.columns(3)
                    for ex_idx, (ex_fname, ex_text) in enumerate(exp_csvs.items()):
                        with ex_cols[ex_idx % 3]:
                            st.download_button(
                                f"Export {ex_fname}",
                                data=ex_text.encode("utf-8"),
                                file_name=ex_fname,
                                mime="text/csv",
                                key=f"dl_exp_{ex_fname}",
                                width="stretch",
                            )
                else:
                    st.caption(
                        "Configure at least one valid zone with zero validation errors to download the validated configuration archive."
                    )

    st.divider()


# ---------------------------------------------------------------------------
# Section 1: Warehouse Overview (Six Zones)
# ---------------------------------------------------------------------------
def _render_zone_card(z: ZoneOverviewRow) -> str:
    pct_float = min(100.0, max(0.0, float(z.utilization_pct)))
    if z.status == "OVERFLOW":
        bar_color = "#BA1A1A"
        badge_cls = "zone-status-overflow"
    elif z.status == "WARNING":
        bar_color = "#8C5A00"
        badge_cls = "zone-status-warning"
    else:
        bar_color = "#1B4D3E"
        badge_cls = "zone-status-normal"

    return (
        f'<div class="zone-card">'
        f'  <div class="zone-card-header">'
        f'    <div>'
        f'      <div class="zone-title">Zone {z.zone_id} · {z.name}</div>'
        f'      <div class="zone-classes">Classes: <code>{z.storage_classes}</code></div>'
        f'    </div>'
        f'    <span class="zone-badge {badge_cls}">{z.status}</span>'
        f'  </div>'
        f'  <div class="bar-track">'
        f'    <div style="width:{pct_float:.1f}%; height:100%; background:{bar_color}; border-radius:9999px;"></div>'
        f'  </div>'
        f'  <div class="zone-footer">'
        f'    <span class="zone-footer-used">{z.occupied_m3:.2f} / {z.capacity_m3:.0f} m³ ({z.utilization_pct:.2f}%)</span>'
        f'    <span class="zone-footer-ceil">Ceiling ({z.planning_threshold_pct:.0f}%): {z.planning_ceiling_m3:.1f} m³</span>'
        f'  </div>'
        f'</div>'
    )


if is_custom_mode:
    wh_display = custom_draft.envelope.warehouse_name.strip() or "Custom Facility"
    overview_heading = (
        f"1. Custom Warehouse Overview — {wh_display} ({len(zone_rows)} Zones)"
    )
else:
    overview_heading = (
        f"1. Synthetic Warehouse Overview — Six Zones (Seed {overview_seed})"
    )

st.markdown(
    f"""
    <div class="myco-section-header">
        <h2 class="myco-section-title">{overview_heading}</h2>
        <span class="myco-section-cap">Usable Capacity: {total_cap:.2f} m³</span>
    </div>
    """,
    unsafe_allow_html=True,
)

if not zone_rows:
    st.info(
        "No valid custom zones compiled yet. Add or upload your warehouse configuration above "
        "(Custom Mode never falls back to synthetic inventory)."
    )
else:
    util_str = (
        f"{(total_occ / total_cap * Decimal('100')):.2f}%"
        if total_cap > Decimal("0")
        else "0.00%"
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Opening Occupied Volume",
        f"{total_occ:.2f} m³",
        f"of {total_cap:.0f} m³ usable capacity",
    )
    m2.metric(
        "Fleet Utilization",
        util_str,
        f"Threshold: {overview_thresh:.1f}% ({total_ceil:.1f} m³)",
    )
    m3.metric(
        "Physical Free Capacity",
        f"{(total_cap - total_occ):.2f} m³",
        f"Available across {len(zone_rows)} zones",
        delta_color="off",
    )
    m4.metric(
        "Opening Threshold Warnings",
        str(len(warn_zones)),
        (
            f"Zones: {', '.join(warn_zones)}"
            if warn_zones
            else f"All {len(zone_rows)} zones within ceiling"
        ),
    )

    zone_cards_html = "".join(_render_zone_card(z_row) for z_row in zone_rows)
    st.markdown(f'<div class="zones-grid">{zone_cards_html}</div>', unsafe_allow_html=True)

    with st.expander("View Tabular Zone Capacity & Threshold Schedule", expanded=False):
        zone_df = pd.DataFrame(
            [
                {
                    "Zone": z.zone_id,
                    "Name": z.name,
                    "Compatible Classes": z.storage_classes,
                    "Occupied (m³)": float(z.occupied_m3),
                    "Physical Capacity (m³)": float(z.capacity_m3),
                    "Free Physical (m³)": float(z.free_m3),
                    "Utilization (%)": float(z.utilization_pct),
                    "Planning Threshold (%)": float(z.planning_threshold_pct),
                    "Planning Ceiling (m³)": float(z.planning_ceiling_m3),
                    "Headroom to Ceiling (m³)": float(z.headroom_to_ceiling_m3),
                    "Status": z.status,
                }
                for z in zone_rows
            ]
        )
        st.dataframe(zone_df, width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# Section 2: Read-only Warehouse Operations
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="myco-section-header">
        <h2 class="myco-section-title">2. Warehouse Operations</h2>
        <span class="myco-section-cap">Read-only planning workspace</span>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption(
    "Check current capacity, request a movement recommendation, or run the separate "
    "time-ordered simulation. Availability and optimization never alter inventory or reserve space."
)

ops_inventory = None
ops_shelf_catalog = None
ops_scheduled_events = ()
ops_scope = ""
if is_custom_mode:
    if custom_report.compiled is not None:
        ops_inventory = custom_report.compiled.inventory
        ops_shelf_catalog = custom_report.compiled.shelf_catalog
        ops_scheduled_events = custom_report.compiled.episode_scenarios[0].planning_input.events
        ops_scope = f"Custom · {custom_report.compiled.warehouse_name}"
else:
    ops_inventory = build_synthetic_inventory(int(st.session_state["ctrl_seed"]))
    ops_shelf_catalog = build_synthetic_shelf_catalog(
        ops_inventory.snapshot(), seed=int(st.session_state["ctrl_seed"])
    )
    ops_scope = f"Demo · Seed {int(st.session_state['ctrl_seed'])}"

if ops_inventory is None or ops_shelf_catalog is None:
    st.warning(
        "Warehouse operations are unavailable until the custom configuration validates. "
        "No synthetic data has been substituted."
    )
else:
    ops_layout = ops_inventory.layout
    op_col1, op_col2, op_col3, op_col4 = st.columns([1.35, 0.9, 1.2, 1.65])
    with op_col1:
        op_sku = st.selectbox(
            "SKU",
            options=sorted(ops_layout.skus),
            key="ops_sku",
            format_func=lambda sid: f"{sid} · {ops_layout.sku(sid).name}",
        )
    with op_col2:
        op_quantity = st.number_input(
            "Incoming Quantity", min_value=1, step=1, value=1, key="ops_quantity"
        )
    with op_col3:
        op_zone = st.selectbox(
            "Target Zone (optional)",
            options=[""] + sorted(ops_layout.zones),
            key="ops_target_zone",
            format_func=lambda zid: "Any compatible zone" if not zid else f"{zid} · {ops_layout.zone(zid).name}",
            help="Optional for availability; required for optimization because it is the scheduled receiving zone.",
        )
    with op_col4:
        op_arrival_raw = st.text_input(
            "Arrival Time (ISO-8601)",
            value="2027-03-01T08:00:00+00:00",
            key="ops_arrival_time",
        )

    action_col1, action_col2, action_col3 = st.columns(3)
    with action_col1:
        availability_clicked = st.button(
            "Check Availability", key="btn_check_availability", width="stretch"
        )
    with action_col2:
        optimization_clicked = st.button(
            "Run Optimization",
            key="btn_run_optimization",
            width="stretch",
            disabled=not bool(op_zone),
            help="Select a receiving zone to evaluate alternate routes and relocations.",
        )
    with action_col3:
        st.caption("Run Simulation remains a distinct action in the sidebar and preserves all experiment charts/history.")

    if availability_clicked:
        try:
            arrival = _parse_arrival_time(op_arrival_raw) if op_arrival_raw.strip() else None
            with st.spinner("Checking configured zone and shelf capacity..."):
                st.session_state["availability_result"] = check_availability(
                    ops_inventory,
                    ops_shelf_catalog,
                    sku_id=op_sku,
                    quantity=int(op_quantity),
                    target_zone_id=op_zone or None,
                    arrival_time=arrival,
                    scheduled_events=ops_scheduled_events,
                )
            st.session_state["availability_counter"] += 1
            st.session_state["last_error"] = None
        except (MycoSpaceError, ValueError, TypeError) as exc:
            st.session_state["last_error"] = str(exc)

    if optimization_clicked:
        try:
            arrival = _parse_arrival_time(op_arrival_raw)
            blocked = (
                st.session_state["ctrl_custom_blocked_routes"]
                if is_custom_mode
                else st.session_state["ctrl_blocked_routes"]
            )
            threshold_fraction = _parse_decimal(
                str(st.session_state["ctrl_threshold_pct"]), "Planning threshold (%)"
            ) / Decimal("100")
            with st.spinner("Evaluating existing planning strategies and shelf suitability..."):
                st.session_state["optimization_result"] = run_optimization(
                    ops_inventory,
                    ops_shelf_catalog,
                    sku_id=op_sku,
                    quantity=int(op_quantity),
                    target_zone_id=op_zone,
                    arrival_time=arrival,
                    threshold_fraction=threshold_fraction,
                    blocked_route_ids=blocked,
                    distance_weight=_parse_decimal(
                        str(st.session_state["ctrl_dist_weight"]), "Distance weight"
                    ),
                )
            st.session_state["optimization_counter"] += 1
            st.session_state["last_error"] = None
        except (MycoSpaceError, ValueError, TypeError) as exc:
            st.session_state["last_error"] = str(exc)

    availability_result = st.session_state["availability_result"]
    if availability_result is not None:
        status_render = {
            "AVAILABLE": st.success,
            "INSUFFICIENT_CAPACITY": st.error,
            "UNVERIFIED": st.warning,
        }[availability_result.status.value]
        status_render(
            f"**{availability_result.status.value}** · {availability_result.explanation} "
            f"Inventory unchanged: **{'yes' if availability_result.inventory_unchanged else 'no'}**."
        )
        st.caption(
            f"Availability check #{st.session_state['availability_counter']} · {ops_scope} · "
            f"Required volume {availability_result.required_volume_m3:.3f} m³ · "
            + ("Synthetic demo shelf assumptions" if availability_result.is_synthetic_shelf_data else "Configured shelf data")
        )
        availability_df = pd.DataFrame(
            [
                {
                    "Zone": row.zone_id,
                    "Compatible": "Yes" if row.compatible else "No",
                    "Occupied (m³)": float(row.occupied_volume_m3),
                    "Available (m³)": float(row.available_volume_m3),
                    "Required (m³)": float(row.required_volume_m3),
                    "Remaining (m³)": float(row.remaining_capacity_m3),
                    "Zone Capacity": "SUFFICIENT" if row.zone_capacity_sufficient else "INSUFFICIENT",
                    "Shelf Verification": row.shelf_status,
                    "Eligible Locations": ", ".join(row.eligible_locations) or "—",
                    "Explanation": row.explanation,
                }
                for row in availability_result.zone_results
            ]
        )
        st.dataframe(availability_df, width="stretch", hide_index=True)

    optimization_result = st.session_state["optimization_result"]
    if optimization_result is not None:
        if optimization_result.recommended_strategy is None:
            st.error(f"**No feasible recommendation.** {optimization_result.explanation}")
        else:
            st.success(
                f"**Recommendation: {optimization_result.recommended_strategy}** · "
                f"{optimization_result.explanation} Inventory unchanged: "
                f"**{'yes' if optimization_result.inventory_unchanged else 'no'}**."
            )
        st.caption(
            f"Optimization #{st.session_state['optimization_counter']} · {ops_scope} · "
            "recommendation only; movements were not executed"
        )
        strategy_df = pd.DataFrame(
            [
                {
                    "Strategy": row.strategy_name,
                    "Status": row.evaluation.plan.status.value.upper(),
                    "Actions": row.evaluation.kpis.action_count,
                    "Handling (m³)": float(row.evaluation.kpis.handling_effort_m3),
                    "Physical Volume-Distance (m³·m)": float(row.evaluation.kpis.volume_distance_m4),
                    "Unresolved Overflow (m³)": float(row.evaluation.kpis.unresolved_overflow_m3),
                    "Safety Violations": row.evaluation.kpis.constraint_violation_count,
                    "Shelf Assigned": row.shelf_identification.assigned_count,
                    "Shelf Unverified": row.shelf_identification.unverified_count,
                    "Explanation / Rejection": row.explanation,
                }
                for row in optimization_result.strategies
            ]
        )
        st.dataframe(strategy_df, width="stretch", hide_index=True)

        recommended_row = next(
            (
                row
                for row in optimization_result.strategies
                if row.strategy_name == optimization_result.recommended_strategy
            ),
            None,
        )
        if recommended_row is not None and recommended_row.evaluation.kpis.action_count:
            shelf_by_action = recommended_row.shelf_identification.by_action_id
            action_rows = []
            for action in (
                *recommended_row.evaluation.plan.relocations,
                *recommended_row.evaluation.plan.direct_putaways,
            ):
                shelf = shelf_by_action.get(action.action_id)
                action_rows.append(
                    {
                        "Action": action.action_id,
                        "Type": "Direct Putaway" if hasattr(action, "event_id") else "Relocation",
                        "SKU": action.sku_id,
                        "From": getattr(action, "original_zone_id", getattr(action, "source_zone_id", "—")),
                        "To": action.target_zone_id,
                        "Route": action.route_id,
                        "Quantity": action.quantity,
                        "Shelf": shelf.shelf_id if shelf and shelf.shelf_id else "—",
                        "Shelf Status": shelf.status.value if shelf else "NOT_EVALUATED",
                        "Shelf Explanation": shelf.reason if shelf else "No shelf result.",
                    }
                )
            st.dataframe(pd.DataFrame(action_rows), width="stretch", hide_index=True)

with st.expander("Simulation Assumptions & Physical vs. Effective Distance Rules", expanded=False):
    st.markdown(
        """
        - **Synthetic Benchmark Isolation:** Opening stock is reset to the scenario's immutable `InventorySnapshot` before every 48-hour episode across all three comparison arms. Actual `Inventory` is never mutated.
        - **Physical vs. Effective Distance Separation:**
          - **Effective Route Distance** ($d_{\\text{eff}} = d_{\\text{phys}} / C$) is used *only* inside `MycoSpaceAdaptiveStrategy` to rank active directed routes during candidate selection.
          - **Physical Route Distance** ($d_{\\text{phys}}$) is immutable on each `Route` and is *always* used for KPI reporting (`Physical Distance`, `Physical Volume-Distance`) and counterfactual transport cost normalization ($K_a = \\operatorname{clip}(VD_a / VD_{\\text{reference}}, 0, 1)$).
        - **Conductance Dynamics:** Frozen during each episode; updated once post-episode via $C_{\\text{next}} = \\operatorname{clamp}(C_0 + (1 - \\text{decay})(C - C_0) + \\text{lr} \\cdot \\bar{R},\\; C_{\\min},\\; C_{\\max})$ in the Learning arm only. Blocked routes remain strictly excluded regardless of conductance.
        """
    )

st.divider()

if active_bundle is None:
    if is_custom_mode and not custom_report.is_simulation_ready:
        st.warning(
            "**Run Simulation Disabled:** " + " · ".join(custom_report.readiness_blockers)
        )
    else:
        st.info("Click **Run Simulation** in the sidebar to run the benchmark.")
    st.stop()

# ---------------------------------------------------------------------------
# Active Run Summary Header & Tabs (Sections 3–6)
# ---------------------------------------------------------------------------
exp = active_bundle.experiment
req = active_bundle.request
comp_rows = extract_comparison_rows(active_bundle)

final_learn = exp.learning_episodes[-1]
final_ctrl = exp.no_learning_episodes[-1]
final_cost = exp.cost_aware_episodes[-1]
final_learn_p = final_learn.pressure.total_pressure_m3_hours if final_learn.pressure else Decimal(0)
final_cost_p = final_cost.pressure.total_pressure_m3_hours if final_cost.pressure else Decimal(0)
pressure_delta = final_learn_p - final_cost_p
total_violations = sum(r.safety_violations for r in comp_rows)

st.markdown('<div id="simulation-results"></div>', unsafe_allow_html=True)
run_scope_label = (
    f"Custom ({active_bundle.custom_warehouse_name})"
    if active_bundle.is_custom_mode
    else f"{req.mode} · Seed {req.seed}"
)
st.caption(
    f"Run #{st.session_state['run_counter']} · {run_scope_label} · {exp.num_episodes} × 48h"
)

if just_ran:
    st.toast(
        f"Simulation complete · Run #{st.session_state['run_counter']} "
        f"({exp.num_episodes} episodes, {run_scope_label})",
        icon="✅",
    )
    st.success(
        f"**Simulation complete** — Run #{st.session_state['run_counter']} · "
        f"{exp.num_episodes} × 48h episodes ({run_scope_label}) · "
        f"Learning Ep {exp.num_episodes}: **{final_learn_p:.2f} m³·h** · "
        f"{total_violations} safety violations"
    )
    components.html(
        """
        <script>
        setTimeout(function () {
            const el = window.parent.document.getElementById("simulation-results");
            if (el) {
                el.scrollIntoView({ behavior: "smooth", block: "start" });
            }
        }, 120);
        </script>
        """,
        height=0,
    )

s1, s2, s3, s4 = st.columns(4)
s1.metric(
    f"Final Episode Pressure (Learning, Ep {exp.num_episodes})",
    f"{final_learn_p:.2f} m³·h",
    f"{pressure_delta:+.2f} m³·h vs Cost-Aware",
    delta_color="inverse",
)
s2.metric(
    f"Final Episode Pressure (Cost-Aware, Ep {exp.num_episodes})",
    f"{final_cost_p:.2f} m³·h",
    f"No-Learning Control: {(final_ctrl.pressure.total_pressure_m3_hours if final_ctrl.pressure else Decimal(0)):.2f} m³·h",
    delta_color="off",
)
s3.metric(
    "Final Episode Unresolved Overflow (Learning)",
    f"{final_learn.evaluation.kpis.unresolved_overflow_m3:.2f} m³",
    "Target: 0.00 m³",
    delta_color="off",
)
s4.metric(
    "Safety & Constraint Violations (All Arms)",
    str(total_violations),
    "All hard constraints satisfied" if total_violations == 0 else "Violations detected",
    delta_color="normal" if total_violations == 0 else "inverse",
)

def _style_chart(chart: alt.Chart | alt.LayerChart) -> alt.Chart | alt.LayerChart:
    """Apply MycoSpace Botanical Minimal light styling to an Altair chart."""
    return (
        chart.configure(background="transparent", padding={"left": 4, "right": 8, "top": 4, "bottom": 4})
        .configure_view(stroke=None)
        .configure_axis(
            labelFont="Spline Sans Mono",
            labelFontSize=11,
            labelColor="#404945",
            titleFont="Commissioner",
            titleFontSize=12,
            titleFontWeight=500,
            titleColor="#404945",
            gridColor="#EBE8E0",
            domainColor="#C0C9C3",
            tickColor="#C0C9C3",
        )
        .configure_legend(
            labelFont="Commissioner",
            labelFontSize=12,
            labelColor="#1C1C17",
            labelLimit=260,
            columns=2,
            titleFont="Commissioner",
            titleFontSize=12,
            titleColor="#404945",
        )
    )


tab_compare, tab_network, tab_decisions, tab_shelves, tab_history = st.tabs(
    [
        "Strategy Comparison",
        "Adaptive Network",
        "Decision Details",
        "Shelf Identification",
        "Learning History",
    ]
)

# ---------------------------------------------------------------------------
# Tab 1: Comparison (Cost-Aware vs MycoSpace No-Learning vs MycoSpace Learning)
# ---------------------------------------------------------------------------
with tab_compare:
    st.subheader("Strategy Comparison")

    comp_df = pd.DataFrame(
        [
            {
                "Episode": r.episode_number,
                "Episode Label": f"Ep {r.episode_number}: {r.scenario_name}",
                "Scenario": r.scenario_name,
                "Strategy Arm": r.arm_label,
                "Status": r.plan_status,
                "Pressure (m³·h)": float(r.pressure_m3_hours),
                "Unresolved Overflow (m³)": float(r.unresolved_overflow_m3),
                "Physical Distance (m)": float(r.physical_distance_m),
                "Volume Moved (m³)": float(r.volume_moved_m3),
                "Physical Volume-Distance (m³·m)": float(r.physical_volume_distance_m4),
                "Handling Effort (m³)": float(r.handling_effort_m3),
                "Actions": r.action_count,
                "Direct Putaways": r.direct_putaway_count,
                "Relocations": r.relocation_count,
                "Safety Violations": r.safety_violations,
                "Runtime (ms)": float(r.runtime_ms),
            }
            for r in comp_rows
        ]
    )

    chart_c1, chart_c2 = st.columns(2)
    arm_color_scale = alt.Scale(
        domain=[
            ARM_LABELS["mycospace_learn"],
            ARM_LABELS["mycospace_ctrl"],
            ARM_LABELS["cost_aware"],
        ],
        range=["#003629", "#50625B", "#8C5A00"],
    )

    with chart_c1:
        with st.container(border=True):
            st.markdown(
                '<div class="myco-chart-title">48-Hour Warehouse Pressure by Episode & Arm (Lower is Better)</div>',
                unsafe_allow_html=True,
            )
            pressure_chart = (
                alt.Chart(comp_df)
                .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(
                    x=alt.X("Episode:O", title="Episode"),
                    xOffset=alt.XOffset("Strategy Arm:N"),
                    y=alt.Y("Pressure (m³·h):Q", title="Time-Weighted Pressure (m³·h)"),
                    color=alt.Color("Strategy Arm:N", scale=arm_color_scale, legend=alt.Legend(orient="top")),
                    tooltip=[
                        "Episode Label",
                        "Strategy Arm",
                        "Status",
                        alt.Tooltip("Pressure (m³·h):Q", format=",.2f"),
                        alt.Tooltip("Unresolved Overflow (m³):Q", format=",.2f"),
                        "Actions",
                    ],
                )
                .properties(height=300)
            )
            st.altair_chart(_style_chart(pressure_chart), width="stretch")

    with chart_c2:
        with st.container(border=True):
            st.markdown(
                '<div class="myco-chart-title">Physical Volume-Distance Moved (Unscaled Physical Meters)</div>',
                unsafe_allow_html=True,
            )
            vd_chart = (
                alt.Chart(comp_df)
                .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(
                    x=alt.X("Episode:O", title="Episode"),
                    xOffset=alt.XOffset("Strategy Arm:N"),
                    y=alt.Y(
                        "Physical Volume-Distance (m³·m):Q",
                        title="Physical Volume-Distance (m³·m)",
                    ),
                    color=alt.Color("Strategy Arm:N", scale=arm_color_scale, legend=alt.Legend(orient="top")),
                    tooltip=[
                        "Episode Label",
                        "Strategy Arm",
                        alt.Tooltip("Volume Moved (m³):Q", format=",.2f"),
                        alt.Tooltip("Physical Distance (m):Q", format=",.1f"),
                        alt.Tooltip("Physical Volume-Distance (m³·m):Q", format=",.1f"),
                    ],
                )
                .properties(height=300)
            )
            st.altair_chart(_style_chart(vd_chart), width="stretch")

    st.markdown("#### Cumulative Totals")
    agg_df = (
        comp_df.groupby("Strategy Arm", as_index=False)[
            [
                "Pressure (m³·h)",
                "Unresolved Overflow (m³)",
                "Volume Moved (m³)",
                "Physical Distance (m)",
                "Physical Volume-Distance (m³·m)",
                "Actions",
                "Safety Violations",
            ]
        ]
        .sum()
    )
    st.dataframe(agg_df, width="stretch", hide_index=True)

    st.markdown("#### Per-Episode Breakdown")
    st.dataframe(
        comp_df.drop(columns=["Episode Label"]),
        width="stretch",
        hide_index=True,
    )

# ---------------------------------------------------------------------------
# Tab 2: Adaptive Network (Directed Routes, Physical vs Effective, Blocked, Before/After)
# ---------------------------------------------------------------------------
with tab_network:
    st.subheader("Route Conductance (Learning Arm)")
    if (
        "view_network_ep" in st.session_state
        and st.session_state["view_network_ep"] not in range(exp.num_episodes)
    ):
        st.session_state["view_network_ep"] = exp.num_episodes - 1
    ep_options = list(range(exp.num_episodes))
    selected_net_ep = st.selectbox(
        "Inspect Episode",
        options=ep_options,
        index=exp.num_episodes - 1,
        format_func=lambda idx: f"Episode {idx + 1} — {active_bundle.scenarios[idx].name}",
        key="view_network_ep",
    )

    route_rows = extract_episode_routes(active_bundle, selected_net_ep)
    blocked_in_ep = [r.route_id for r in route_rows if r.is_blocked]
    reinforced_in_ep = [r.route_id for r in route_rows if r.conductance_delta > Decimal(0)]
    attenuated_in_ep = [r.route_id for r in route_rows if r.conductance_delta < Decimal(0)]

    n1, n2, n3 = st.columns(3)
    n1.metric("Represented Directed Routes", str(len(route_rows)))
    n2.metric(
        "Blocked Routes in Episode",
        str(len(blocked_in_ep)),
        ", ".join(blocked_in_ep) if blocked_in_ep else "None blocked",
    )
    n3.metric(
        "Post-Episode Conductance Updates",
        f"+{len(reinforced_in_ep)} / -{len(attenuated_in_ep)}",
        "Reinforced / Decayed or Attenuated",
    )

    if blocked_in_ep:
        st.warning(f"Blocked in Episode {selected_net_ep + 1}: `{', '.join(blocked_in_ep)}`")

    net_df = pd.DataFrame(
        [
            {
                "Route ID": r.route_id,
                "Origin -> Destination": f"{r.origin_zone_id} -> {r.destination_zone_id}",
                "Availability": "BLOCKED" if r.is_blocked else "ACTIVE",
                "Physical Distance (m) [Fixed]": float(r.physical_distance_m),
                "Conductance Before": float(r.conductance_before),
                "Conductance After": float(r.conductance_after),
                "Delta C": float(r.conductance_delta),
                "Effective Dist Before (m) [Routing Only]": (
                    "BLOCKED"
                    if r.effective_distance_before_m is None
                    else f"{r.effective_distance_before_m:.2f}"
                ),
                "Effective Dist After (m) [Routing Only]": (
                    "BLOCKED"
                    if r.effective_distance_after_m is None
                    else f"{r.effective_distance_after_m:.2f}"
                ),
                "Actions Routed": r.episode_usage_count,
                "Volume Routed (m³)": float(r.episode_volume_m3),
                "Weighted Reward": (
                    "—"
                    if r.episode_weighted_reward is None
                    else f"{r.episode_weighted_reward:+.4f}"
                ),
            }
            for r in route_rows
        ]
    )
    st.dataframe(net_df, width="stretch", hide_index=True)

    # Side-by-side Before vs After conductance bar chart for this episode
    ba_records = []
    for r in route_rows:
        label = f"{r.route_id} ({'BLOCKED' if r.is_blocked else f'{r.origin_zone_id}->{r.destination_zone_id}'})"
        ba_records.append({"Route": label, "Stage": "1. Before Episode (Frozen)", "Conductance": float(r.conductance_before)})
        ba_records.append({"Route": label, "Stage": "2. After Post-Episode Update", "Conductance": float(r.conductance_after)})
    ba_df = pd.DataFrame(ba_records)
    with st.container(border=True):
        st.markdown(
            f'<div class="myco-chart-title">Episode {selected_net_ep + 1} Conductance: Frozen Snapshot Before vs. Post-Episode Update</div>',
            unsafe_allow_html=True,
        )
        ba_chart = (
            alt.Chart(ba_df)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("Route:N", title="Directed Route", sort=None),
                xOffset=alt.XOffset("Stage:N"),
                y=alt.Y("Conductance:Q", title="Conductance C"),
                color=alt.Color(
                    "Stage:N",
                    scale=alt.Scale(
                        domain=["1. Before Episode (Frozen)", "2. After Post-Episode Update"],
                        range=["#C0C9C3", "#1B4D3E"],
                    ),
                    legend=alt.Legend(orient="top"),
                ),
                tooltip=["Route", "Stage", alt.Tooltip("Conductance:Q", format=".4f")],
            )
            .properties(height=280)
        )
        st.altair_chart(_style_chart(ba_chart), width="stretch")

# ---------------------------------------------------------------------------
# Tab 3: Decision Details (Real Plan Actions, No-Move & Infeasible Outcomes)
# ---------------------------------------------------------------------------
with tab_decisions:
    st.subheader("Decision Details")
    if (
        "view_decision_ep" in st.session_state
        and st.session_state["view_decision_ep"] not in range(exp.num_episodes)
    ):
        st.session_state["view_decision_ep"] = exp.num_episodes - 1
    d_col1, d_col2 = st.columns(2)
    with d_col1:
        selected_dec_ep = st.selectbox(
            "Select Episode",
            options=list(range(exp.num_episodes)),
            index=exp.num_episodes - 1,
            format_func=lambda idx: f"Episode {idx + 1} — {active_bundle.scenarios[idx].name}",
            key="view_decision_ep",
        )
    with d_col2:
        selected_arm = st.selectbox(
            "Select Strategy Arm",
            options=list(ARM_KEYS),
            format_func=lambda k: ARM_LABELS[k],
            key="view_decision_arm",
        )

    status, notes, violations, action_rows = extract_decision_details(
        active_bundle, selected_arm, selected_dec_ep
    )
    arm_ep = get_arm_episode(active_bundle, selected_arm, selected_dec_ep)
    kpis = arm_ep.evaluation.kpis

    if status is PlanStatus.NO_MOVE:
        st.success("**Outcome: NO_MOVE** — All zones within threshold; no moves needed.")
    elif status is PlanStatus.FEASIBLE:
        st.info(
            f"**Outcome: FEASIBLE** — {kpis.action_count} action(s) · "
            f"{arm_ep.total_moved_volume_m3:.2f} m³ · {kpis.total_travel_distance_m:.1f} m · "
            f"{kpis.constraint_violation_count} violations"
        )
    else:
        st.error(
            f"**Outcome: INFEASIBLE** — Unresolved overflow: {kpis.unresolved_overflow_m3:.2f} m³ · "
            f"{kpis.constraint_violation_count} violations"
        )

    for note in notes:
        st.warning(f"Planner Note: {note}")
    for viol in violations:
        st.error(f"Constraint Violation: {viol}")

    if not action_rows:
        st.caption("No direct-putaway or relocation actions were executed in this plan.")
    else:
        act_df = pd.DataFrame(
            [
                {
                    "Action ID": a.action_id,
                    "Type": a.action_type,
                    "Timestamp": a.timestamp_iso,
                    "Trigger Event": a.event_id,
                    "SKU": a.sku_id,
                    "Class": a.storage_class,
                    "Source Zone": a.source_zone_id,
                    "Source Shelf": a.source_shelf_id,
                    "Destination Zone": a.destination_zone_id,
                    "Directed Route": a.route_id,
                    "Quantity (units)": a.quantity,
                    "Volume (m³)": float(a.volume_m3),
                    "Physical Route Dist (m)": float(a.physical_route_distance_m),
                    "Physical Vol-Dist (m³·m)": float(a.physical_volume_distance_m4),
                    "Counterfactual Reward R_a": (
                        "n/a" if a.reward_r is None else f"{a.reward_r:+.4f}"
                    ),
                }
                for a in action_rows
            ]
        )
        st.dataframe(act_df, width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# Tab 4: Shelf Identification (Phase 4.5 Post-Planning Rack/Shelf Placement)
# ---------------------------------------------------------------------------
with tab_shelves:
    shelf_tag_label = (
        "CONFIGURED CUSTOM SHELVES"
        if active_bundle.is_custom_mode
        else "SYNTHETIC SHELF DATA"
    )
    shelf_caption_text = (
        "Optional post-planning rack/shelf placement using your configured custom racks, shelves, and SKU physical specs. "
        "Zone-level feasibility never guarantees shelf fit."
        if active_bundle.is_custom_mode
        else "Optional post-planning rack/shelf placement on synthetic demonstration bays. "
        "Zone-level feasibility never guarantees shelf fit."
    )
    st.markdown(
        f"""
        <div class="myco-section-header">
            <h3 class="myco-section-title">Shelf Identification</h3>
            <span class="myco-synth-tag">{shelf_tag_label}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(shelf_caption_text)

    if (
        "view_shelf_ep" in st.session_state
        and st.session_state["view_shelf_ep"] not in range(exp.num_episodes)
    ):
        st.session_state["view_shelf_ep"] = exp.num_episodes - 1

    sh_col1, sh_col2 = st.columns(2)
    with sh_col1:
        selected_shelf_ep = st.selectbox(
            "Select Episode",
            options=list(range(exp.num_episodes)),
            index=exp.num_episodes - 1,
            format_func=lambda idx: f"Episode {idx + 1} — {active_bundle.scenarios[idx].name}",
            key="view_shelf_ep",
        )
    with sh_col2:
        selected_shelf_arm = st.selectbox(
            "Select Strategy Arm",
            options=list(ARM_KEYS),
            format_func=lambda k: ARM_LABELS[k],
            key="view_shelf_arm",
        )

    shelf_cache: dict[tuple[int, str, int], ShelfIdentificationView] = st.session_state[
        "shelf_view_cache"
    ]
    shelf_cache_key = (
        int(st.session_state["run_counter"]),
        str(selected_shelf_arm),
        int(selected_shelf_ep),
    )
    if shelf_cache_key not in shelf_cache:
        shelf_cache[shelf_cache_key] = extract_shelf_identification(
            active_bundle,
            str(selected_shelf_arm),
            int(selected_shelf_ep),
        )
    shelf_view = shelf_cache[shelf_cache_key]

    sk1, sk2, sk3, sk4 = st.columns(4)
    sk1.metric(
        "Zone Plan Status",
        shelf_view.plan_status.value.upper(),
        "Zone fit ≠ shelf fit",
        delta_color="off",
    )
    sk2.metric(
        "Assigned Shelves",
        str(shelf_view.assigned_count),
        (
            f"of {len(shelf_view.rows)} action(s)"
            if shelf_view.identification_executed
            else "Identification skipped"
        ),
        delta_color="normal" if shelf_view.assigned_count > 0 else "off",
    )
    sk3.metric(
        "No Suitable Shelf",
        str(shelf_view.no_suitable_shelf_count),
        "Capacity / dims / weight / class",
        delta_color="inverse" if shelf_view.no_suitable_shelf_count > 0 else "off",
    )
    sk4.metric(
        "Unverified / Skipped",
        f"{shelf_view.unverified_count} / {shelf_view.skipped_count}",
        "Missing specs / non-feasible",
        delta_color="off",
    )

    if not shelf_view.identification_executed:
        msg = (
            f"**Shelf Outcome: SKIPPED_NON_FEASIBLE** — "
            f"{shelf_view.skipped_reason or 'Parent plan is not feasible.'}"
        )
        if shelf_view.plan_status is PlanStatus.NO_MOVE:
            st.info(msg)
        else:
            st.warning(msg)
    elif shelf_view.unverified_count > 0:
        st.warning(
            f"**Shelf Outcome: UNVERIFIED** — {shelf_view.unverified_count} of "
            f"{len(shelf_view.rows)} action(s) lack required physical item or shelf weight data; "
            f"no placement was invented."
        )
    elif shelf_view.no_suitable_shelf_count > 0:
        st.warning(
            f"**Shelf Outcome: NO_SUITABLE_SHELF** — {shelf_view.no_suitable_shelf_count} of "
            f"{len(shelf_view.rows)} zone-feasible action(s) could not fit any single shelf bay "
            f"(assigned: {shelf_view.assigned_count})."
        )
    else:
        st.success(
            f"**Shelf Outcome: ASSIGNED** — All {shelf_view.assigned_count} action(s) matched "
            f"verified synthetic Zone → Rack → Shelf locations without double-booking."
        )

    if not shelf_view.rows:
        st.caption("No candidate move actions to assign to shelves in this plan.")
    else:
        shelf_df = pd.DataFrame(
            [
                {
                    "Action ID": r.action_id,
                    "Type": r.action_type,
                    "SKU": f"{r.sku_id} ({r.storage_class})",
                    "Zone → Rack → Shelf": r.location_path,
                    "Quantity (units)": r.quantity,
                    "Volume (m³)": (
                        "—" if r.required_volume_m3 is None else f"{r.required_volume_m3:.2f}"
                    ),
                    "Weight (kg)": (
                        "—" if r.required_weight_kg is None else f"{r.required_weight_kg:.2f}"
                    ),
                    "Fit Status": r.status,
                    "Remaining Shelf Free": (
                        "—"
                        if r.remaining_shelf_volume_m3 is None
                        or r.remaining_shelf_weight_kg is None
                        else f"{r.remaining_shelf_volume_m3:.2f} m³ / {r.remaining_shelf_weight_kg:.2f} kg"
                    ),
                    "Data Source": "SYNTHETIC" if r.is_synthetic_shelf_data else "CONFIGURED",
                    "Explanation": r.explanation,
                }
                for r in shelf_view.rows
            ]
        )
        st.dataframe(shelf_df, width="stretch", hide_index=True)

    with st.expander(
        f"Inspect Synthetic Zone → Rack → Shelf Catalog ({shelf_view.catalog_label})",
        expanded=False,
    ):
        st.caption(
            f"Verified checks: `{', '.join(shelf_view.verified_checks)}`. "
            "Does not claim 3D multi-item bin packing, center-of-gravity, or live WMS sensor verification."
        )
        dir_df = pd.DataFrame(
            [
                {
                    "Zone": d.zone_id,
                    "Rack ID": d.rack_id,
                    "Shelf ID": d.shelf_id,
                    "Level": d.level,
                    "Clear Opening L×W×H (m)": d.dimensions_label,
                    "Capacity (m³)": float(d.capacity_m3),
                    "Opening Occupied (m³)": float(d.opening_occupied_m3),
                    "Opening Free (m³)": float(d.opening_free_m3),
                    "Max Weight (kg)": float(d.max_weight_kg),
                    "Opening Weight (kg)": float(d.opening_weight_kg),
                    "Classes": d.storage_classes,
                    "Source": d.data_source,
                }
                for d in shelf_view.directory_rows
            ]
        )
        st.dataframe(dir_df, width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# Tab 5: Learning History (Conductance Across Episodes)
# ---------------------------------------------------------------------------
with tab_history:
    st.subheader("Conductance Trajectory")
    only_active = st.checkbox(
        "Show only routes whose conductance changed from initial C0",
        value=True,
        key="view_history_only_changed",
    )
    hist_points = extract_conductance_history(
        active_bundle, only_changed_routes=only_active
    )
    hist_df = pd.DataFrame(
        [
            {
                "Episode Step": p.episode_step,
                "Step": p.step_label,
                "Route": f"{p.route_id} ({p.direction})",
                "Route ID": p.route_id,
                "Direction": p.direction,
                "Conductance": float(p.conductance),
                "Physical Distance (m)": float(p.physical_distance_m),
                "Unblocked Effective Distance (m)": float(p.effective_distance_m),
            }
            for p in hist_points
        ]
    )

    with st.container(border=True):
        st.markdown(
            '<div class="myco-chart-title">Directed Route Conductance Evolution Across Episodes</div>',
            unsafe_allow_html=True,
        )
        line_chart = (
            alt.Chart(hist_df)
            .mark_line(point=alt.OverlayMarkDef(size=65, filled=True), strokeWidth=2.5)
            .encode(
                x=alt.X(
                    "Episode Step:O",
                    title="Episode Step (0 = Initial C0, 1..N = Post-Episode Conductance)",
                ),
                y=alt.Y(
                    "Conductance:Q",
                    title="Conductance C",
                    scale=alt.Scale(zero=False),
                ),
                color=alt.Color(
                    "Route:N",
                    scale=alt.Scale(
                        range=["#003629", "#1B4D3E", "#50625B", "#8C5A00", "#4C221C", "#2F6F5E", "#707974", "#8ABDA9"]
                    ),
                    legend=alt.Legend(orient="top"),
                ),
                tooltip=[
                    "Step",
                    "Route",
                    alt.Tooltip("Conductance:Q", format=".4f"),
                    alt.Tooltip("Physical Distance (m):Q", format=".1f"),
                    alt.Tooltip("Unblocked Effective Distance (m):Q", format=".2f"),
                ],
            )
            .properties(height=340)
        )
        c0_rule = (
            alt.Chart(pd.DataFrame({"C0": [float(req.initial_conductance)]}))
            .mark_rule(strokeDash=[5, 5], color="#707974")
            .encode(y="C0:Q")
        )
        st.altair_chart(_style_chart(line_chart + c0_rule), width="stretch")

    with st.expander("View Conductance History Data Table", expanded=False):
        st.dataframe(
            hist_df.drop(columns=["Route"]),
            width="stretch",
            hide_index=True,
        )
