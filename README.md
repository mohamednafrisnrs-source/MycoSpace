# MycoSpace — Phase 1: Warehouse Simulation Engine

A small, deterministic, dependency-free (runtime) Python 3.11+ engine for
warehouse inventory, zone occupancy and capacity forecasting.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pip install -e .
```

## Run

```bash
.venv/bin/python -m pytest                                  # tests
.venv/bin/python -m mycospace                               # acceptance scenario
.venv/bin/python -m mycospace synthetic --seed 42 --events 30
```

## Design

| Module | Responsibility |
| --- | --- |
| `models.py` | Immutable, self-validating `Zone`, `SKU`, `InventoryRecord` (optional `shelf_id`), `Route`, `InventoryEvent` |
| `layout.py` | `WarehouseLayout` catalog (zones/SKUs/routes), reference + storage-compatibility checks |
| `occupancy.py` | Exact `Decimal` occupancy, utilization, free space |
| `ledger.py` | Shared transition rules: dedupe, chronological order, compatibility, non-negative stock |
| `inventory.py` | `Inventory` — **the single source of truth** for actual stock; atomic commits |
| `simulation.py` | `project()` — forecasting on a snapshot copy; peak, warnings, overflow |
| `synthetic.py` | Seeded six-zone warehouse (A–F) and valid event streams |
| `scenarios.py` | Acceptance scenario |
| `cli.py` | Demo CLI |

Key rules:

- **One source of truth.** Actual stock lives only in `Inventory` and changes only via `apply_event(s)`.
- **Forecast ≠ actual.** `project()` replays events on a copy of an `InventorySnapshot`; it never writes to the ledger.
- **Same rules everywhere.** Both paths use `ledger.py`, so duplicate/negative-stock/compatibility logic can't drift.
- **Deterministic.** Events are ordered by `(timestamp, event_id)`; synthetic data uses a private seeded RNG and no wall clock.
- **Peaks, not just finals.** Occupancy is tracked after every event; alerts fire whenever a zone escalates to WARNING (≥ threshold, default 85%) or OVERFLOW (> capacity).
- **Exact arithmetic.** Volumes are `Decimal`; floats are rejected.
- Actual commits reject over-capacity states (configurable via `enforce_capacity`); projections allow them so they can be reported.
- `shelf_id` is part of the stock key but never assigned automatically (reserved for later phases).

Out of scope for Phase 1: AI, optimization, shelf placement, UI.
