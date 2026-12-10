# MycoSpace — Warehouse Simulation Engine & Conventional Optimization Baselines

A deterministic, dependency-free (runtime) Python 3.11+ simulation engine and
conventional optimization baseline suite for warehouse inventory, zone occupancy,
capacity forecasting, and overflow mitigation.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pip install -e .
```

## Run

```bash
.venv/bin/python -m pytest                                        # run all tests
.venv/bin/python -m mycospace                                     # Phase 1 acceptance scenario
.venv/bin/python -m mycospace synthetic --seed 42 --events 30     # synthetic warehouse projection
.venv/bin/python -m mycospace baselines --scenario both --seed 42 # Phase 2 baseline comparison
.venv/bin/python -m mycospace experiment --episodes 5             # Phase 3 48h adaptive learning experiment
```

## Architecture

| Module | Responsibility |
| --- | --- |
| `models.py` | Immutable, self-validating `Zone` (default 95% warning/planning threshold), `SKU`, `InventoryRecord` (optional `shelf_id`), `Route`, `InventoryEvent` |
| `layout.py` | `WarehouseLayout` catalog (zones/SKUs/routes), reference + storage-compatibility checks |
| `occupancy.py` | Exact `Decimal` occupancy summing shelved and unshelved stock without double counting |
| `ledger.py` | Shared transition rules: dedupe, chronological order, compatibility, non-negative stock |
| `inventory.py` | `Inventory` — **single source of truth** for actual stock; atomic commits |
| `simulation.py` | `project()` — chronological forecasting on a snapshot copy; peak, warnings, overflow |
| `planning.py` | `PlanningInput`, `DirectPutawayAction`, `RelocationAction`, `CandidatePlan`, `PlanningStrategy` protocol, and isolated `evaluate_plan()` KPI engine |
| `strategies.py` | Phase 2 baselines: `StaticBaselineStrategy`, `GreedyStrategy`, `CostAwareStrategy`, `compare_strategies()` |
| `network.py` | Phase 3 Task 1: `AdaptiveNetwork`, `ConductanceConfig`, immutable `ConductanceSnapshot`, volume-weighted aggregation, relaxation+reinforcement update |
| `mycelium.py` | Phase 3 Task 2: `MycoSpaceAdaptiveStrategy` routing via effective distance (`physical_distance / conductance`) |
| `learning.py` | Phase 3 Task 3: 48-hour episode runner, piecewise-constant pressure integral (`m³-hours`), counterfactual action rewards, controlled multi-episode learning experiment |
| `synthetic.py` | Seeded six-zone warehouse (A–F) and valid event streams |
| `scenarios.py` | Phase 1 acceptance + Phase 2 `normal`/`inbound_surge` + Phase 3 `adaptive_learning_48h_scenario` |
| `cli.py` | Demo CLI (`acceptance`, `synthetic`, `baselines`, `experiment`) |

## Baseline Strategies (Phase 2)

1. **`static` (`StaticBaselineStrategy`)**: Preserves all original stock and scheduled inbound zone assignments (`NO_MOVE` when feasible, `INFEASIBLE` when physical overflow occurs).
2. **`greedy` (`GreedyStrategy`)**: Chronological Best-Fit / Largest-Free-Headroom rule. Prefers direct putaway first, then existing-stock relocation (largest unit volume first), selecting active compatible destinations ordered by `(-available_headroom_m3, route.distance_m, destination_zone_id, route.route_id)`.
3. **`cost_aware` (`CostAwareStrategy`)**: Jointly compares direct putaway against relocating existing inventory on marginal cost per m³ relieved (`handling_weight + distance_weight * route.distance_m`), accounting for discrete unit-volume overshoot and outbound stock reservations, with deterministic lexical tie-breaking.

All strategies implement the `PlanningStrategy` protocol, keeping the interface open for the Phase 3 fungal-inspired strategy.
