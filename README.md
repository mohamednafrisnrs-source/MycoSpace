# MycoSpace — Adaptive Warehouse Simulation & Optimization Prototype (NEXUS 2026)

A deterministic Python 3.11+ warehouse simulation engine, conventional optimization
baseline suite, bio-inspired adaptive route-conductance network, multi-episode
counterfactual learning engine, and dark-themed Streamlit web prototype.

> **Synthetic Data Notice:** All six-zone warehouse layouts, opening inventories, and
> 48-hour inbound/outbound event streams are reproducible synthetic benchmarks. Core
> domain/simulation modules require zero runtime dependencies; the Streamlit UI uses
> `streamlit`, `pandas`, and `altair`.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pip install -e .
```

## Launch Web Prototype (Phase 4)

```bash
.venv/bin/streamlit run app.py
```

The dark-themed Streamlit dashboard (`.streamlit/config.toml`) connects directly to
the tested backend via `mycospace.ui_adapter` and `st.session_state` isolation:

1. **Warehouse Overview:** All six synthetic zones (`A–F`), compatible storage classes,
   current occupied volume, physical capacity, free space, utilization, configurable
   operational planning threshold (default 95%), and opening warnings.
2. **Simulation Controls:** Switch between the **5-Episode Changing Conditions** sequence
   and **Stationary 48h Multi-Episode Surge**, configure deterministic seed, planning
   threshold, additional blocked routes, conductance bounds/rates (`C0`, `C_min`, `C_max`,
   `learning_rate`, `decay_rate`), `VD_reference`, and `distance_weight`, with explicit
   **Run Simulation** and **Reset** controls.
3. **Strategy Comparison:** Controlled three-arm comparison (`MycoSpace Learning`,
   `MycoSpace No-Learning Control`, `Cost-Aware Baseline`) reporting 48-hour time-weighted
   pressure (`m³·h`), unresolved physical overflow, unscaled physical travel distance,
   volume moved, physical volume-distance (`m³·m`), action counts, and safety violations.
4. **Adaptive Network:** Directed routes (`origin -> destination`), fixed physical
   distances vs. routing-only effective distances (`physical_distance / conductance`),
   blocked-route exclusion badges, and before/after episode conductance deltas.
5. **Decision Details:** Real plan actions (`Direct Putaway` and `Relocation`) with
   source zone/shelf, destination zone, SKU, quantity, volume, directed route, physical
   distance, counterfactual reward `R_a`, plus `NO_MOVE` and `INFEASIBLE` status banners.
6. **Learning History:** Multi-episode conductance trajectory plot from `Episode 0 (Init)`
   through post-episode updates.

## CLI & Test Commands

```bash
.venv/bin/python -m pytest                                              # run all 156 tests
.venv/bin/python -m mycospace                                           # Phase 1 acceptance scenario
.venv/bin/python -m mycospace synthetic --seed 42 --events 30           # synthetic warehouse projection
.venv/bin/python -m mycospace baselines --scenario both --seed 42       # Phase 2 baseline comparison
.venv/bin/python -m mycospace experiment --mode stationary --episodes 5 # Phase 3 stationary learning
.venv/bin/python -m mycospace experiment --mode changing --seed 11      # Phase 3 5-episode changing conditions
```

## Architecture

| Module / File | Responsibility |
| --- | --- |
| `src/mycospace/models.py` | Immutable `Zone` (default 95% threshold), `SKU`, `InventoryRecord` (optional `shelf_id`), `Route`, `InventoryEvent` |
| `src/mycospace/layout.py` | `WarehouseLayout` catalog, reference + storage-compatibility checks |
| `src/mycospace/occupancy.py` | Exact `Decimal` occupancy summing shelved and unshelved stock without double counting |
| `src/mycospace/ledger.py` | Shared transition rules: dedupe, chronological order, compatibility, non-negative stock |
| `src/mycospace/inventory.py` | `Inventory` — **single source of truth** for actual stock; atomic commits |
| `src/mycospace/simulation.py` | `project()` — chronological forecasting on a snapshot copy; peak, warnings, overflow |
| `src/mycospace/planning.py` | `PlanningInput`, action/plan models, `PlanningStrategy` protocol, isolated `evaluate_plan()` KPI engine |
| `src/mycospace/strategies.py` | Phase 2 baselines: `StaticBaselineStrategy`, `GreedyStrategy`, `CostAwareStrategy` |
| `src/mycospace/network.py` | Phase 3 Task 1: `AdaptiveNetwork`, `ConductanceConfig`, immutable `ConductanceSnapshot`, relaxation+reinforcement update |
| `src/mycospace/mycelium.py` | Phase 3 Task 2: `MycoSpaceAdaptiveStrategy` routing via effective distance (`physical_distance / conductance`) |
| `src/mycospace/learning.py` | Phase 3 Task 3: 48-hour episode runner, piecewise-constant pressure integral (`m³·h`), counterfactual rewards, multi-episode & changing-scenario experiments |
| `src/mycospace/scenarios.py` | Reference scenarios: Phase 1 acceptance, Phase 2 normal/surge, Phase 3 stationary & 5-episode changing conditions |
| `src/mycospace/ui_adapter.py` | Phase 4 thin typed adapter mapping backend results into UI view rows with zero duplicated logic |
| `app.py` | Phase 4 dark-themed Streamlit web application (`st.session_state`-isolated) |
