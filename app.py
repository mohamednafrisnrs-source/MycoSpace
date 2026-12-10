"""MycoSpace NEXUS 2026 — Phase 4 Functional Streamlit Web Prototype.

Launch with:
    .venv/bin/streamlit run app.py

Thin presentation layer over :mod:`mycospace.ui_adapter` and the tested Phase 1–3
backend engine. All metrics, route conductances, plans, pressure integrals, and
counterfactual updates come from real backend execution stored in ``st.session_state``
so UI rerenders never rerun simulations or apply duplicate learning updates.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation

import altair as alt
import pandas as pd
import streamlit as st

from mycospace.errors import MycoSpaceError
from mycospace.network import (
    DEFAULT_DECAY_RATE,
    DEFAULT_INITIAL_CONDUCTANCE,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MAX_CONDUCTANCE,
    DEFAULT_MIN_CONDUCTANCE,
)
from mycospace.planning import PlanStatus
from mycospace.scenarios import LEARNING_DEFAULT_SEED
from mycospace.ui_adapter import (
    ARM_KEYS,
    ARM_LABELS,
    DashboardRunBundle,
    ExperimentRequest,
    ZoneOverviewRow,
    available_route_choices,
    build_zone_overview,
    execute_dashboard_experiment,
    extract_comparison_rows,
    extract_conductance_history,
    extract_decision_details,
    extract_episode_routes,
    get_arm_episode,
)

st.set_page_config(
    page_title="MycoSpace — Adaptive Warehouse Intelligence",
    page_icon="🍄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark-mode Zinc + Emerald professional styling
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    code, pre, [data-testid="stMetricValue"] {
        font-family: 'JetBrains Mono', monospace;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1440px;
    }
    .myco-banner {
        background: linear-gradient(135deg, #111827 0%, #18181B 60%, #064E3B 100%);
        border: 1px solid #27272A;
        border-radius: 12px;
        padding: 1.15rem 1.4rem;
        margin-bottom: 1.1rem;
    }
    .myco-badge {
        display: inline-block;
        background: rgba(16, 185, 129, 0.14);
        color: #34D399;
        border: 1px solid rgba(52, 211, 153, 0.35);
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 0.15rem 0.65rem;
        letter-spacing: 0.03em;
        margin-right: 0.45rem;
    }
    .myco-badge-warn {
        display: inline-block;
        background: rgba(245, 158, 11, 0.14);
        color: #FBBF24;
        border: 1px solid rgba(251, 191, 36, 0.35);
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 0.15rem 0.65rem;
    }
    .zone-card {
        background-color: #18181B;
        border: 1px solid #27272A;
        border-radius: 10px;
        padding: 0.9rem 1.0rem;
        margin-bottom: 0.75rem;
        transition: border-color 0.15s ease;
    }
    .zone-card:hover {
        border-color: #3F3F46;
    }
    .zone-status-normal { color: #34D399; font-weight: 600; font-size: 0.78rem; }
    .zone-status-warning { color: #FBBF24; font-weight: 600; font-size: 0.78rem; }
    .zone-status-overflow { color: #F87171; font-weight: 700; font-size: 0.78rem; }
    .bar-track {
        width: 100%;
        height: 8px;
        background-color: #27272A;
        border-radius: 4px;
        overflow: hidden;
        margin: 0.45rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session-state defaults & Reset management
# ---------------------------------------------------------------------------
_DEFAULTS: dict[str, object] = {
    "ctrl_mode": "changing",
    "ctrl_seed": LEARNING_DEFAULT_SEED,
    "ctrl_episodes": 5,
    "ctrl_threshold_pct": "95",
    "ctrl_c0": str(DEFAULT_INITIAL_CONDUCTANCE),
    "ctrl_cmin": str(DEFAULT_MIN_CONDUCTANCE),
    "ctrl_cmax": str(DEFAULT_MAX_CONDUCTANCE),
    "ctrl_lr": str(DEFAULT_LEARNING_RATE),
    "ctrl_decay": str(DEFAULT_DECAY_RATE),
    "ctrl_vd_ref": "25000",
    "ctrl_dist_weight": "0.02",
    "ctrl_blocked_routes": [],
}


def _init_session_state() -> None:
    for key, val in _DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = list(val) if isinstance(val, list) else val
    if "run_bundle" not in st.session_state:
        st.session_state["run_bundle"] = None
    if "run_counter" not in st.session_state:
        st.session_state["run_counter"] = 0
    if "last_error" not in st.session_state:
        st.session_state["last_error"] = None


def _reset_all() -> None:
    for key, val in _DEFAULTS.items():
        st.session_state[key] = list(val) if isinstance(val, list) else val
    st.session_state["run_bundle"] = None
    st.session_state["last_error"] = None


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


def _build_request_from_state() -> ExperimentRequest:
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

# ---------------------------------------------------------------------------
# Sidebar: Simulation Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Simulation Controls")
    st.caption(
        "Configure deterministic parameters and click **Run Simulation**. "
        "UI interactions never re-run episodes or double-update conductance."
    )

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

    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        run_clicked = st.button("Run Simulation", type="primary", width="stretch")
    with btn_col2:
        st.button("Reset", on_click=_reset_all, width="stretch")

if run_clicked:
    try:
        req = _build_request_from_state()
        bundle = execute_dashboard_experiment(req)
        st.session_state["run_bundle"] = bundle
        st.session_state["run_counter"] = int(st.session_state["run_counter"]) + 1
        st.session_state["last_error"] = None
    except (MycoSpaceError, ValueError, TypeError) as exc:
        st.session_state["last_error"] = str(exc)

# ---------------------------------------------------------------------------
# Header & Synthetic Data / Simulation Assumptions Banner
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="myco-banner">
        <div style="margin-bottom: 0.4rem;">
            <span class="myco-badge">NEXUS 2026 PROTOTYPE</span>
            <span class="myco-badge">SYNTHETIC DATA</span>
            <span class="myco-badge-warn">DETERMINISTIC SIMULATION</span>
        </div>
        <h2 style="margin: 0 0 0.25rem 0; color: #FAFAFA; font-weight: 700;">
            MycoSpace — Bio-Inspired Adaptive Warehouse Optimization
        </h2>
        <p style="margin: 0; color: #A1A1AA; font-size: 0.92rem;">
            All warehouse layouts, six-zone inventories, and 48-hour inbound/outbound event streams are
            <strong>reproducible synthetic datasets</strong>. Each episode resets opening inventory to the
            scenario's baseline snapshot, freezes route conductances during planning, evaluates physical travel
            metrics on unscaled physical distances, and applies at most one post-episode counterfactual update.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if st.session_state["last_error"]:
    st.error(f"**Invalid Simulation Input:** {st.session_state['last_error']}")

active_bundle: DashboardRunBundle | None = st.session_state["run_bundle"]

# Compute live preview zone overview from current seed/threshold if no run bundle yet, or from active bundle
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
    st.warning(f"Preview using default 95% threshold for Zone Overview ({exc})")
    zone_rows = build_zone_overview(LEARNING_DEFAULT_SEED, Decimal("95"))
    overview_seed = LEARNING_DEFAULT_SEED
    overview_thresh = Decimal("95")


# ---------------------------------------------------------------------------
# Section 1: Warehouse Overview (Six Zones)
# ---------------------------------------------------------------------------
def _render_zone_card(z: ZoneOverviewRow) -> str:
    pct_float = min(100.0, max(0.0, float(z.utilization_pct)))
    if z.status == "OVERFLOW":
        bar_color = "#F87171"
        badge_cls = "zone-status-overflow"
    elif z.status == "WARNING":
        bar_color = "#FBBF24"
        badge_cls = "zone-status-warning"
    else:
        bar_color = "#10B981"
        badge_cls = "zone-status-normal"

    return (
        f'<div class="zone-card">'
        f'  <div style="display:flex; justify-content:space-between; align-items:center;">'
        f'    <span style="font-weight:700; color:#FAFAFA; font-size:0.98rem;">Zone {z.zone_id} · {z.name}</span>'
        f'    <span class="{badge_cls}">{z.status}</span>'
        f'  </div>'
        f'  <div style="color:#A1A1AA; font-size:0.78rem; margin-top:0.15rem;">'
        f'    Classes: <code>{z.storage_classes}</code>'
        f'  </div>'
        f'  <div class="bar-track">'
        f'    <div style="width:{pct_float:.1f}%; height:100%; background:{bar_color};"></div>'
        f'  </div>'
        f'  <div style="display:flex; justify-content:space-between; font-size:0.82rem; color:#E4E4E7;">'
        f'    <span><strong>{z.occupied_m3:.2f}</strong> / {z.capacity_m3:.0f} m³ ({z.utilization_pct:.2f}%)</span>'
        f'    <span style="color:#A1A1AA;">Ceiling ({z.planning_threshold_pct:.0f}%): {z.planning_ceiling_m3:.1f} m³</span>'
        f'  </div>'
        f'</div>'
    )


st.subheader(f"1. Synthetic Warehouse Overview — Six Zones (Seed {overview_seed})")
total_cap = sum((z.capacity_m3 for z in zone_rows), Decimal(0))
total_occ = sum((z.occupied_m3 for z in zone_rows), Decimal(0))
total_ceil = sum((z.planning_ceiling_m3 for z in zone_rows), Decimal(0))
warn_zones = [z.zone_id for z in zone_rows if z.status in ("WARNING", "OVERFLOW")]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Opening Occupied Volume", f"{total_occ:.2f} m³", f"of {total_cap:.0f} m³ physical capacity")
m2.metric(
    "Fleet Utilization",
    f"{(total_occ / total_cap * Decimal('100')):.2f}%",
    f"Threshold: {overview_thresh:.1f}% ({total_ceil:.1f} m³)",
)
m3.metric("Physical Free Capacity", f"{(total_cap - total_occ):.2f} m³")
m4.metric(
    "Opening Threshold Warnings",
    str(len(warn_zones)),
    f"Zones: {', '.join(warn_zones)}" if warn_zones else "All 6 zones within ceiling",
)

grid_cols = st.columns(3)
for idx, z_row in enumerate(zone_rows):
    with grid_cols[idx % 3]:
        st.markdown(_render_zone_card(z_row), unsafe_allow_html=True)

with st.expander("View Tabular Six-Zone Capacity & Threshold Schedule", expanded=False):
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
    st.info(
        "Configure experiment parameters in the left sidebar and click **Run Simulation** "
        "to execute the three-arm backend benchmark and inspect the Adaptive Network, Decision Details, "
        "Strategy Comparison, and Learning History."
    )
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

st.caption(
    f"Active Run #{st.session_state['run_counter']} · Mode: **{req.mode}** · Seed: **{req.seed}** · "
    f"Episodes: **{exp.num_episodes} × 48.0h** · C0={req.initial_conductance}, "
    f"Bounds=[{req.min_conductance}, {req.max_conductance}], lr={req.learning_rate}, "
    f"decay={req.decay_rate}, VD_ref={req.vd_reference_m4} m³·m"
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
)
s4.metric(
    "Safety & Constraint Violations (All Arms)",
    str(total_violations),
    "All hard constraints satisfied" if total_violations == 0 else "Violations detected",
    delta_color="normal" if total_violations == 0 else "inverse",
)

tab_compare, tab_network, tab_decisions, tab_history = st.tabs(
    [
        "📊 Strategy Comparison",
        "🕸️ Adaptive Network",
        "📦 Decision Details",
        "📈 Learning History",
    ]
)

# ---------------------------------------------------------------------------
# Tab 1: Comparison (Cost-Aware vs MycoSpace No-Learning vs MycoSpace Learning)
# ---------------------------------------------------------------------------
with tab_compare:
    st.subheader("Three-Arm Controlled Comparison (Simulated Results)")
    st.caption(
        "All three strategies receive identical starting inventory snapshots, external 48-hour events, "
        "and route/capacity constraints on every episode. Travel metrics strictly report unscaled **physical** distances."
    )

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
        range=["#10B981", "#60A5FA", "#F59E0B"],
    )

    with chart_c1:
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
            .properties(height=300, title="48-Hour Warehouse Pressure by Episode & Arm (Lower is Better)")
        )
        st.altair_chart(pressure_chart, width="stretch")

    with chart_c2:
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
            .properties(height=300, title="Physical Volume-Distance Moved (Unscaled Physical Meters)")
        )
        st.altair_chart(vd_chart, width="stretch")

    st.markdown("#### Cumulative Totals Across All Episodes")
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

    st.markdown("#### Per-Episode Detailed Comparison Table")
    st.dataframe(
        comp_df.drop(columns=["Episode Label"]),
        width="stretch",
        hide_index=True,
    )

# ---------------------------------------------------------------------------
# Tab 2: Adaptive Network (Directed Routes, Physical vs Effective, Blocked, Before/After)
# ---------------------------------------------------------------------------
with tab_network:
    st.subheader("Directed Route Conductance & Blocked-Route State (Learning Arm)")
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
        st.warning(
            f"**Blocked Routes Excluded in Episode {selected_net_ep + 1}:** "
            f"`{', '.join(blocked_in_ep)}` — strictly unusable for routing regardless of conductance; "
            f"effective distance is reported as `BLOCKED (Unusable)` while physical distance is preserved."
        )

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
                    range=["#52525B", "#10B981"],
                ),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=["Route", "Stage", alt.Tooltip("Conductance:Q", format=".4f")],
        )
        .properties(height=280, title=f"Episode {selected_net_ep + 1} Conductance: Frozen Snapshot Before vs. Post-Episode Update")
    )
    st.altair_chart(ba_chart, width="stretch")

# ---------------------------------------------------------------------------
# Tab 3: Decision Details (Real Plan Actions, No-Move & Infeasible Outcomes)
# ---------------------------------------------------------------------------
with tab_decisions:
    st.subheader("Plan Decision Details & Outcome Inspection")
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
        st.success(
            "**Outcome: NO_MOVE** — All zones remained at or below their operational planning "
            "threshold across the 48-hour horizon. The no-move decision gate prevented unnecessary handling."
        )
    elif status is PlanStatus.FEASIBLE:
        st.info(
            f"**Outcome: FEASIBLE** — Planned **{kpis.action_count}** action(s) "
            f"({kpis.direct_putaway_count} direct putaway, {kpis.relocation_count} relocation) moving "
            f"**{arm_ep.total_moved_volume_m3:.2f} m³** across **{kpis.total_travel_distance_m:.1f} m** physical route "
            f"distance with **0.00 m³** unresolved physical overflow and **{kpis.constraint_violation_count}** safety violations."
        )
    else:
        st.error(
            f"**Outcome: INFEASIBLE** — Available compatible destination capacity or unblocked routes could not "
            f"fully absorb peak physical volume (unresolved overflow: **{kpis.unresolved_overflow_m3:.2f} m³**, "
            f"safety violations: **{kpis.constraint_violation_count}**)."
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
# Tab 4: Learning History (Conductance Across Episodes)
# ---------------------------------------------------------------------------
with tab_history:
    st.subheader("Conductance Trajectory Across Episodes (Learning Arm)")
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
            color=alt.Color("Route:N", legend=alt.Legend(orient="top")),
            tooltip=[
                "Step",
                "Route",
                alt.Tooltip("Conductance:Q", format=".4f"),
                alt.Tooltip("Physical Distance (m):Q", format=".1f"),
                alt.Tooltip("Unblocked Effective Distance (m):Q", format=".2f"),
            ],
        )
        .properties(height=340, title="Directed Route Conductance Evolution Across Episodes")
    )
    c0_rule = (
        alt.Chart(pd.DataFrame({"C0": [float(req.initial_conductance)]}))
        .mark_rule(strokeDash=[5, 5], color="#71717A")
        .encode(y="C0:Q")
    )
    st.altair_chart(line_chart + c0_rule, width="stretch")

    with st.expander("View Conductance History Data Table", expanded=False):
        st.dataframe(
            hist_df.drop(columns=["Route"]),
            width="stretch",
            hide_index=True,
        )
