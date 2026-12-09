"""Command-line demonstration: ``python -m mycospace [acceptance|synthetic]``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from .inventory import Inventory
from .models import InventoryEvent
from .scenarios import acceptance_scenario
from .simulation import ProjectionResult, project
from .synthetic import DEFAULT_SEED, build_synthetic_inventory, generate_synthetic_events


def _print_current(inventory: Inventory, title: str) -> None:
    print(f"== {title} ==")
    for occ in inventory.occupancy_report():
        print(
            f"  Zone {occ.zone_id}: {occ.occupied_m3} / {occ.capacity_m3} m³ "
            f"({occ.utilization:.2%}), free {occ.free_m3} m³"
        )


def _print_projection(result: ProjectionResult, show_events: bool) -> None:
    if show_events:
        print(f"== Proposed events (chronological, {len(result.events)}) ==")
        for e in result.events:
            print(
                f"  {e.timestamp.isoformat()}  {e.event_id:<9} {e.event_type.value:<8} "
                f"{e.quantity:>5} x {e.sku_id:<8} zone {e.zone_id}"
            )
    print("== Projection by zone ==")
    for p in result.zones.values():
        peak = p.peak
        peak_at = f"after {peak.event_id}" if peak.event_id else "at start"
        flags = []
        if p.overflow_detected:
            flags.append(f"OVERFLOW (peak over by {p.peak_overflow_m3} m³)")
        if p.peak_exceeds_final:
            flags.append("peak above final")
        print(
            f"  Zone {p.zone_id}: start {p.initial_m3} -> final {p.final_m3} m³ "
            f"| peak {p.peak_m3} m³ {peak_at} | capacity {p.capacity_m3} m³"
            + (f"  [{'; '.join(flags)}]" if flags else "")
        )
    print("== Capacity alerts ==")
    if not result.alerts:
        print("  none")
    for alert in result.alerts:
        print(f"  {alert.describe()}")


def _run(inventory: Inventory, events: list[InventoryEvent], show_events: bool) -> int:
    _print_current(inventory, "Actual inventory (source of truth)")
    before = inventory.records()
    result = project(inventory, events)
    _print_projection(result, show_events)
    unchanged = inventory.records() == before and not inventory.applied_event_ids
    print(f"== Actual inventory unchanged by forecast: {unchanged} ==")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mycospace", description=__doc__)
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("acceptance", help="Run the Phase 1 acceptance scenario (default)")
    syn = sub.add_parser("synthetic", help="Project events on the six-zone synthetic warehouse")
    syn.add_argument("--seed", type=int, default=DEFAULT_SEED)
    syn.add_argument("--events", type=int, default=30)
    syn.add_argument("--quiet", action="store_true", help="Do not list individual events")
    args = parser.parse_args(argv)

    if args.command == "synthetic":
        inventory = build_synthetic_inventory(args.seed)
        events = generate_synthetic_events(inventory, args.events, args.seed)
        print(f"Synthetic warehouse, seed={args.seed}, events={args.events}")
        return _run(inventory, events, show_events=not args.quiet)

    inventory, events = acceptance_scenario()
    print("Phase 1 acceptance scenario")
    return _run(inventory, events, show_events=True)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
