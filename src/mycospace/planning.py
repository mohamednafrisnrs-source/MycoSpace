"""Shared planning input, action/outcome models, strategy interface, and isolated KPI evaluator.

Phase 2 models conventional optimization baselines while keeping the
:class:`PlanningStrategy` protocol open for Phase 3 (fungal-inspired strategy).
Candidate plans are evaluated exclusively on isolated simulation copies and
never mutate actual :class:`~mycospace.inventory.Inventory` state.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from enum import Enum
from types import MappingProxyType
from typing import Protocol, runtime_checkable

from .errors import (
    DuplicateEventError,
    NegativeStockError,
    StorageIncompatibilityError,
    UnknownReferenceError,
    ValidationError,
)
from .inventory import Inventory, InventorySnapshot
from .layout import WarehouseLayout, is_storage_compatible
from .ledger import apply_event_to, order_events
from .models import EventType, InventoryEvent, Route, StockKey, _optional_shelf, _require_id, _require_positive_int
from .numeric import DecimalLike, to_decimal
from .simulation import ProjectionResult, project


class PlanStatus(str, Enum):
    """Outcome classification for a candidate storage/relocation plan."""

    NO_MOVE = "no_move"
    FEASIBLE = "feasible"
    INFEASIBLE = "infeasible"


@dataclass(frozen=True, slots=True)
class DirectPutawayAction:
    """Redirect part or all of an inbound event from its scheduled zone to a compatible destination zone.

    Uses a traverse along ``route_id`` (from ``original_zone_id`` to ``target_zone_id``).
    """

    action_id: str
    event_id: str
    sku_id: str
    original_zone_id: str
    target_zone_id: str
    quantity: int
    route_id: str
    timestamp: datetime

    def __post_init__(self) -> None:
        _require_id(self.action_id, "action_id")
        _require_id(self.event_id, "event_id")
        _require_id(self.sku_id, "sku_id")
        _require_id(self.original_zone_id, "original_zone_id")
        _require_id(self.target_zone_id, "target_zone_id")
        if self.original_zone_id == self.target_zone_id:
            raise ValidationError(
                f"DirectPutawayAction {self.action_id}: target_zone_id must differ from original_zone_id"
            )
        _require_positive_int(self.quantity, "quantity")
        _require_id(self.route_id, "route_id")
        if not isinstance(self.timestamp, datetime) or self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise ValidationError(f"DirectPutawayAction {self.action_id}: timestamp must be timezone-aware")


@dataclass(frozen=True, slots=True)
class RelocationAction:
    """Relocate existing inventory from ``source_zone_id`` to ``target_zone_id`` at ``timestamp``.

    ``source_shelf_id`` identifies which stock bucket is drawn from; Phase 2 does
    not assign shelves at the destination (stock arrives unshelved in ``target_zone_id``).
    """

    action_id: str
    timestamp: datetime
    sku_id: str
    source_zone_id: str
    target_zone_id: str
    quantity: int
    route_id: str
    source_shelf_id: str | None = None

    def __post_init__(self) -> None:
        _require_id(self.action_id, "action_id")
        if not isinstance(self.timestamp, datetime) or self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise ValidationError(f"RelocationAction {self.action_id}: timestamp must be timezone-aware")
        _require_id(self.sku_id, "sku_id")
        _require_id(self.source_zone_id, "source_zone_id")
        _require_id(self.target_zone_id, "target_zone_id")
        if self.source_zone_id == self.target_zone_id:
            raise ValidationError(
                f"RelocationAction {self.action_id}: source and target zones must differ"
            )
        _require_positive_int(self.quantity, "quantity")
        _require_id(self.route_id, "route_id")
        _optional_shelf(self.source_shelf_id)

    @property
    def source_key(self) -> StockKey:
        return StockKey(self.sku_id, self.source_zone_id, self.source_shelf_id)


@dataclass(frozen=True)
class PlanningInput:
    """Immutable planning problem passed to any strategy (baselines or Phase 3).

    ``threshold_override`` optionally overrides zone warning thresholds as the
    operational target ceiling (e.g. ``Decimal("0.95")``). When ``None``, each
    zone's configured ``warning_threshold`` (default 95%) is used as its operational
    planning ceiling, while ``capacity_m3`` (100%) remains the strict physical limit.
    """

    snapshot: InventorySnapshot
    events: tuple[InventoryEvent, ...]
    blocked_route_ids: frozenset[str] = frozenset()
    threshold_override: Decimal | None = None
    relocation_handling_weight: Decimal = Decimal("2.0")
    putaway_handling_weight: Decimal = Decimal("1.0")

    @classmethod
    def from_inventory(
        cls,
        source: Inventory | InventorySnapshot,
        events: Iterable[InventoryEvent],
        *,
        blocked_route_ids: Iterable[str] = (),
        threshold_override: DecimalLike | None = None,
        relocation_handling_weight: DecimalLike = Decimal("2.0"),
        putaway_handling_weight: DecimalLike = Decimal("1.0"),
    ) -> PlanningInput:
        snapshot = source.snapshot() if isinstance(source, Inventory) else source
        ordered = order_events(
            events,
            seen_event_ids=snapshot.applied_event_ids,
            not_before=snapshot.last_event_at,
        )
        for event in ordered:
            snapshot.layout.validate_event(event)
        override = (
            to_decimal(threshold_override, "threshold_override")
            if threshold_override is not None
            else None
        )
        return cls(
            snapshot=snapshot,
            events=tuple(ordered),
            blocked_route_ids=frozenset(blocked_route_ids),
            threshold_override=override,
            relocation_handling_weight=to_decimal(relocation_handling_weight, "relocation_handling_weight"),
            putaway_handling_weight=to_decimal(putaway_handling_weight, "putaway_handling_weight"),
        )

    def __post_init__(self) -> None:
        layout = self.snapshot.layout
        for rid in self.blocked_route_ids:
            if rid not in layout.routes:
                raise UnknownReferenceError(f"Unknown blocked route_id {rid!r}")
        if self.threshold_override is not None:
            override = to_decimal(self.threshold_override, "threshold_override")
            if not (Decimal(0) < override <= Decimal(1)):
                raise ValidationError("threshold_override must be in (0, 1]")
            object.__setattr__(self, "threshold_override", override)
        rel_w = to_decimal(self.relocation_handling_weight, "relocation_handling_weight")
        put_w = to_decimal(self.putaway_handling_weight, "putaway_handling_weight")
        if rel_w <= 0 or put_w <= 0:
            raise ValidationError("Handling weights must be > 0")
        object.__setattr__(self, "relocation_handling_weight", rel_w)
        object.__setattr__(self, "putaway_handling_weight", put_w)
        object.__setattr__(self, "events", tuple(self.events))
        object.__setattr__(self, "blocked_route_ids", frozenset(self.blocked_route_ids))

    @property
    def layout(self) -> WarehouseLayout:
        return self.snapshot.layout

    def planning_ceiling_m3(self, zone_id: str) -> Decimal:
        """Operational planning ceiling for ``zone_id`` (threshold * capacity_m3)."""
        zone = self.layout.zone(zone_id)
        if self.threshold_override is not None:
            return zone.capacity_m3 * self.threshold_override
        return zone.warning_level_m3

    def active_routes_from(self, origin_zone_id: str) -> tuple[Route, ...]:
        """Unblocked routes starting at ``origin_zone_id``, deterministically ordered."""
        routes = [
            r
            for r in self.layout.routes.values()
            if r.origin_zone_id == origin_zone_id and r.route_id not in self.blocked_route_ids
        ]
        routes.sort(key=lambda r: (r.distance_m, r.destination_zone_id, r.route_id))
        return tuple(routes)

    def best_active_route(self, origin_zone_id: str, destination_zone_id: str) -> Route | None:
        """Shortest active route between ``origin_zone_id`` and ``destination_zone_id``."""
        candidates = [
            r
            for r in self.layout.routes.values()
            if r.origin_zone_id == origin_zone_id
            and r.destination_zone_id == destination_zone_id
            and r.route_id not in self.blocked_route_ids
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda r: (r.distance_m, r.route_id))
        return candidates[0]


@dataclass(frozen=True)
class CandidatePlan:
    """Proposed set of direct-putaway redirections and inventory relocations."""

    strategy_name: str
    status: PlanStatus
    direct_putaways: tuple[DirectPutawayAction, ...] = ()
    relocations: tuple[RelocationAction, ...] = ()
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_id(self.strategy_name, "strategy_name")
        object.__setattr__(self, "status", PlanStatus(self.status))
        object.__setattr__(self, "direct_putaways", tuple(self.direct_putaways))
        object.__setattr__(self, "relocations", tuple(self.relocations))
        object.__setattr__(self, "notes", tuple(self.notes))

    @property
    def is_no_move(self) -> bool:
        return not self.direct_putaways and not self.relocations


@dataclass(frozen=True, slots=True)
class PlanKPIs:
    """Standardized evaluation metrics computed identically across all strategies."""

    handling_effort_m3: Decimal
    relocated_volume_m3: Decimal
    redirected_putaway_volume_m3: Decimal
    total_travel_distance_m: Decimal
    volume_distance_m4: Decimal
    unresolved_overflow_m3: Decimal
    unresolved_threshold_excess_m3: Decimal
    constraint_violation_count: int
    action_count: int
    relocation_count: int
    direct_putaway_count: int


@dataclass(frozen=True)
class PlanEvaluation:
    """Result of simulating a :class:`CandidatePlan` on an isolated copy of the warehouse."""

    plan: CandidatePlan
    kpis: PlanKPIs
    projection: ProjectionResult | None
    violations: tuple[str, ...] = field(default_factory=tuple)
    zone_peak_m3: Mapping[str, Decimal] = field(default_factory=dict)
    zone_final_m3: Mapping[str, Decimal] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "violations", tuple(self.violations))
        object.__setattr__(self, "zone_peak_m3", MappingProxyType(dict(self.zone_peak_m3)))
        object.__setattr__(self, "zone_final_m3", MappingProxyType(dict(self.zone_final_m3)))

    @property
    def is_valid(self) -> bool:
        """True if no hard physical, route, stock, compatibility, or conservation rules were violated."""
        return self.kpis.constraint_violation_count == 0


@runtime_checkable
class PlanningStrategy(Protocol):
    """Common interface for Phase 2 conventional baselines and Phase 3 fungal strategy."""

    @property
    def name(self) -> str: ...

    def build_plan(self, planning_input: PlanningInput) -> CandidatePlan: ...


def expected_sku_totals(planning_input: PlanningInput) -> dict[str, int]:
    """Total warehouse-wide units per SKU expected after all scheduled events."""
    totals: dict[str, int] = {}
    for key, qty in planning_input.snapshot.quantities.items():
        totals[key.sku_id] = totals.get(key.sku_id, 0) + qty
    for event in planning_input.events:
        totals[event.sku_id] = totals.get(event.sku_id, 0) + event.signed_quantity
    return {sku_id: qty for sku_id, qty in sorted(totals.items()) if qty != 0}


def build_transformed_events(
    planning_input: PlanningInput,
    plan: CandidatePlan,
) -> tuple[list[InventoryEvent], list[str]]:
    """Translate a candidate plan + scheduled events into a concrete event stream.

    Validates action IDs, route validity/blocking, storage compatibility, timestamps,
    and direct-putaway redirection quantities against the original inbound events.
    """
    layout = planning_input.layout
    violations: list[str] = []
    seen_action_ids: set[str] = set()

    inbound_by_id: dict[str, InventoryEvent] = {
        e.event_id: e for e in planning_input.events if e.event_type is EventType.INBOUND
    }
    putaways_by_event: dict[str, list[DirectPutawayAction]] = {}

    for dp in plan.direct_putaways:
        if dp.action_id in seen_action_ids:
            violations.append(f"Duplicate action_id {dp.action_id!r}")
        seen_action_ids.add(dp.action_id)

        orig = inbound_by_id.get(dp.event_id)
        if orig is None:
            violations.append(
                f"DirectPutaway {dp.action_id}: event {dp.event_id!r} is not a scheduled inbound event"
            )
            continue
        if dp.sku_id != orig.sku_id:
            violations.append(
                f"DirectPutaway {dp.action_id}: sku_id {dp.sku_id!r} != inbound sku_id {orig.sku_id!r}"
            )
        if dp.original_zone_id != orig.zone_id:
            violations.append(
                f"DirectPutaway {dp.action_id}: original_zone_id {dp.original_zone_id!r} != {orig.zone_id!r}"
            )
        if dp.timestamp != orig.timestamp:
            violations.append(
                f"DirectPutaway {dp.action_id}: timestamp {dp.timestamp.isoformat()} != inbound timestamp {orig.timestamp.isoformat()}"
            )
        _check_route_and_compatibility(
            layout,
            planning_input.blocked_route_ids,
            action_label=f"DirectPutaway {dp.action_id}",
            sku_id=dp.sku_id,
            origin_zone_id=dp.original_zone_id,
            target_zone_id=dp.target_zone_id,
            route_id=dp.route_id,
            violations=violations,
        )
        putaways_by_event.setdefault(dp.event_id, []).append(dp)

    for event_id, dps in putaways_by_event.items():
        orig = inbound_by_id[event_id]
        redirected_qty = sum(d.quantity for d in dps)
        if redirected_qty > orig.quantity:
            violations.append(
                f"Inbound event {event_id}: redirected quantity {redirected_qty} exceeds inbound quantity {orig.quantity}"
            )

    for rel in plan.relocations:
        if rel.action_id in seen_action_ids:
            violations.append(f"Duplicate action_id {rel.action_id!r}")
        seen_action_ids.add(rel.action_id)

        if planning_input.snapshot.last_event_at is not None and rel.timestamp < planning_input.snapshot.last_event_at:
            violations.append(
                f"Relocation {rel.action_id}: timestamp {rel.timestamp.isoformat()} is before snapshot last_event_at"
            )
        _check_route_and_compatibility(
            layout,
            planning_input.blocked_route_ids,
            action_label=f"Relocation {rel.action_id}",
            sku_id=rel.sku_id,
            origin_zone_id=rel.source_zone_id,
            target_zone_id=rel.target_zone_id,
            route_id=rel.route_id,
            violations=violations,
        )

    transformed: list[InventoryEvent] = []
    for event in planning_input.events:
        if event.event_id not in putaways_by_event:
            transformed.append(event)
            continue
        dps = sorted(putaways_by_event[event.event_id], key=lambda d: (d.target_zone_id, d.action_id))
        redirected_qty = sum(d.quantity for d in dps)
        remaining_qty = event.quantity - redirected_qty
        if remaining_qty > 0:
            transformed.append(
                InventoryEvent(
                    event_id=event.event_id,
                    timestamp=event.timestamp,
                    event_type=EventType.INBOUND,
                    sku_id=event.sku_id,
                    zone_id=event.zone_id,
                    quantity=remaining_qty,
                    shelf_id=event.shelf_id,
                    note=event.note,
                )
            )
        for dp in dps:
            transformed.append(
                InventoryEvent(
                    event_id=f"{event.event_id}__dp_{dp.action_id}",
                    timestamp=event.timestamp,
                    event_type=EventType.INBOUND,
                    sku_id=dp.sku_id,
                    zone_id=dp.target_zone_id,
                    quantity=dp.quantity,
                    shelf_id=None,
                    note=f"direct putaway from {dp.original_zone_id} via {dp.route_id}",
                )
            )

    # Naming relocation leg event IDs with numeric prefix "!0_rel_" ensures that at equal
    # timestamps, relocation outbounds ("!0_rel_..._0_out") and relocation inbounds
    # ("!0_rel_..._1_in") execute deterministically before regular events at that timestamp.
    for rel in sorted(plan.relocations, key=lambda r: (r.timestamp, r.action_id)):
        transformed.append(
            InventoryEvent(
                event_id=f"!0_rel_{rel.action_id}_0_out",
                timestamp=rel.timestamp,
                event_type=EventType.OUTBOUND,
                sku_id=rel.sku_id,
                zone_id=rel.source_zone_id,
                quantity=rel.quantity,
                shelf_id=rel.source_shelf_id,
                note=f"relocate to {rel.target_zone_id} via {rel.route_id}",
            )
        )
        transformed.append(
            InventoryEvent(
                event_id=f"!0_rel_{rel.action_id}_1_in",
                timestamp=rel.timestamp,
                event_type=EventType.INBOUND,
                sku_id=rel.sku_id,
                zone_id=rel.target_zone_id,
                quantity=rel.quantity,
                shelf_id=None,
                note=f"relocate from {rel.source_zone_id} via {rel.route_id}",
            )
        )

    return transformed, violations


def _check_route_and_compatibility(
    layout: WarehouseLayout,
    blocked_route_ids: frozenset[str],
    *,
    action_label: str,
    sku_id: str,
    origin_zone_id: str,
    target_zone_id: str,
    route_id: str,
    violations: list[str],
) -> None:
    if sku_id not in layout.skus:
        violations.append(f"{action_label}: unknown SKU {sku_id!r}")
        return
    if origin_zone_id not in layout.zones:
        violations.append(f"{action_label}: unknown origin zone {origin_zone_id!r}")
        return
    if target_zone_id not in layout.zones:
        violations.append(f"{action_label}: unknown target zone {target_zone_id!r}")
        return

    sku = layout.sku(sku_id)
    target_zone = layout.zone(target_zone_id)
    if not is_storage_compatible(sku, target_zone):
        violations.append(
            f"{action_label}: SKU {sku_id} ({sku.storage_class.value}) is incompatible with target zone {target_zone_id}"
        )

    route = layout.routes.get(route_id)
    if route is None:
        violations.append(f"{action_label}: unknown route {route_id!r}")
        return
    if route_id in blocked_route_ids:
        violations.append(f"{action_label}: route {route_id!r} is blocked")
    if route.origin_zone_id != origin_zone_id or route.destination_zone_id != target_zone_id:
        violations.append(
            f"{action_label}: route {route_id!r} connects {route.origin_zone_id}->{route.destination_zone_id}, "
            f"not {origin_zone_id}->{target_zone_id}"
        )


def evaluate_plan(planning_input: PlanningInput, plan: CandidatePlan) -> PlanEvaluation:
    """Evaluate ``plan`` on an isolated copy of ``planning_input.snapshot``.

    Computes handling effort, travel distance, unresolved overflow, threshold
    excess, and checks all hard constraints including inventory conservation.
    Never modifies real inventory.
    """
    layout = planning_input.layout
    relocated_m3 = Decimal(0)
    redirected_m3 = Decimal(0)
    total_distance_m = Decimal(0)
    volume_distance_m4 = Decimal(0)

    for rel in plan.relocations:
        if rel.sku_id in layout.skus:
            vol = layout.sku(rel.sku_id).volume_for(rel.quantity)
            relocated_m3 += vol
        else:
            vol = Decimal(0)
        route = layout.routes.get(rel.route_id)
        if route is not None:
            total_distance_m += route.distance_m
            volume_distance_m4 += vol * route.distance_m

    for dp in plan.direct_putaways:
        if dp.sku_id in layout.skus:
            vol = layout.sku(dp.sku_id).volume_for(dp.quantity)
            redirected_m3 += vol
        else:
            vol = Decimal(0)
        route = layout.routes.get(dp.route_id)
        if route is not None:
            total_distance_m += route.distance_m
            volume_distance_m4 += vol * route.distance_m

    handling_effort_m3 = (
        planning_input.relocation_handling_weight * relocated_m3
        + planning_input.putaway_handling_weight * redirected_m3
    )

    transformed_events, violations = build_transformed_events(planning_input, plan)

    projection: ProjectionResult | None = None
    if not violations:
        try:
            projection = project(planning_input.snapshot, transformed_events)
        except (
            NegativeStockError,
            StorageIncompatibilityError,
            DuplicateEventError,
            UnknownReferenceError,
            ValidationError,
        ) as exc:
            violations.append(f"Simulation failure: {exc}")

    if projection is None:
        # Step through events permissively only to gather any additional diagnostic violations,
        # while keeping projection=None and reporting unresolved overflow from baseline snapshot/0.
        _diagnose_stock_violations(planning_input, transformed_events, violations)
        baseline_proj = project(planning_input.snapshot, planning_input.events)
        unresolved_overflow = sum(
            (zp.peak_overflow_m3 for zp in baseline_proj.zones.values()), Decimal(0)
        )
        unresolved_threshold_excess = sum(
            (
                max(Decimal(0), zp.peak_m3 - planning_input.planning_ceiling_m3(zid))
                for zid, zp in baseline_proj.zones.items()
            ),
            Decimal(0),
        )
        kpis = PlanKPIs(
            handling_effort_m3=handling_effort_m3,
            relocated_volume_m3=relocated_m3,
            redirected_putaway_volume_m3=redirected_m3,
            total_travel_distance_m=total_distance_m,
            volume_distance_m4=volume_distance_m4,
            unresolved_overflow_m3=unresolved_overflow,
            unresolved_threshold_excess_m3=unresolved_threshold_excess,
            constraint_violation_count=len(violations),
            action_count=len(plan.relocations) + len(plan.direct_putaways),
            relocation_count=len(plan.relocations),
            direct_putaway_count=len(plan.direct_putaways),
        )
        return PlanEvaluation(plan=plan, kpis=kpis, projection=None, violations=tuple(violations))

    # Check inventory conservation across all zones/shelves per SKU.
    expected_totals = expected_sku_totals(planning_input)
    actual_totals: dict[str, int] = {}
    for key, qty in projection.projected_quantities.items():
        actual_totals[key.sku_id] = actual_totals.get(key.sku_id, 0) + qty
    actual_totals = {k: v for k, v in sorted(actual_totals.items()) if v != 0}
    if actual_totals != expected_totals:
        violations.append(
            f"Inventory conservation violated: expected {expected_totals}, got {actual_totals}"
        )

    unresolved_overflow = Decimal(0)
    unresolved_threshold_excess = Decimal(0)
    zone_peak_m3: dict[str, Decimal] = {}
    zone_final_m3: dict[str, Decimal] = {}

    for zone_id, zp in projection.zones.items():
        zone_peak_m3[zone_id] = zp.peak_m3
        zone_final_m3[zone_id] = zp.final_m3
        unresolved_overflow += zp.peak_overflow_m3
        ceiling = planning_input.planning_ceiling_m3(zone_id)
        if zp.peak_m3 > ceiling:
            unresolved_threshold_excess += zp.peak_m3 - ceiling
        # If a plan took active interventions (relocations or putaways) or claims FEASIBLE,
        # exceeding physical capacity in any active destination/zone is a physical violation
        # unless the strategy explicitly reported INFEASIBLE (e.g. static baseline or partial best-effort).
        if zp.overflow_detected and plan.status is not PlanStatus.INFEASIBLE and not plan.is_no_move:
            violations.append(
                f"Zone {zone_id} exceeds physical capacity: peak {zp.peak_m3} m³ > {zp.capacity_m3} m³"
            )

    # Specifically verify no action pushed its own target zone above physical capacity.
    target_zones = {dp.target_zone_id for dp in plan.direct_putaways} | {
        rel.target_zone_id for rel in plan.relocations
    }
    for tz in sorted(target_zones):
        zp = projection.zones[tz]
        if zp.overflow_detected:
            msg = f"Target zone {tz} overflowed due to planned moves: peak {zp.peak_m3} m³ > {zp.capacity_m3} m³"
            if msg not in violations:
                violations.append(msg)

    kpis = PlanKPIs(
        handling_effort_m3=handling_effort_m3,
        relocated_volume_m3=relocated_m3,
        redirected_putaway_volume_m3=redirected_m3,
        total_travel_distance_m=total_distance_m,
        volume_distance_m4=volume_distance_m4,
        unresolved_overflow_m3=unresolved_overflow,
        unresolved_threshold_excess_m3=unresolved_threshold_excess,
        constraint_violation_count=len(violations),
        action_count=len(plan.relocations) + len(plan.direct_putaways),
        relocation_count=len(plan.relocations),
        direct_putaway_count=len(plan.direct_putaways),
    )
    return PlanEvaluation(
        plan=plan,
        kpis=kpis,
        projection=projection,
        violations=tuple(violations),
        zone_peak_m3=zone_peak_m3,
        zone_final_m3=zone_final_m3,
    )


def _diagnose_stock_violations(
    planning_input: PlanningInput,
    events: list[InventoryEvent],
    violations: list[str],
) -> None:
    """Collect negative-stock diagnostics when transformed event replay fails."""
    try:
        ordered = sorted(events, key=InventoryEvent.sort_key)
    except Exception:
        return
    quantities = dict(planning_input.snapshot.quantities)
    volumes = planning_input.snapshot.zone_volumes()
    for ev in ordered:
        try:
            apply_event_to(planning_input.layout, quantities, volumes, ev)
        except Exception as exc:
            msg = str(exc)
            if msg not in violations:
                violations.append(msg)
            break
