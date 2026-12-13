"""Read-only warehouse operations composed from the existing planning engines.

This module deliberately owns no optimizer mathematics.  Availability probes use
the immutable inventory/shelf models, while optimization delegates to the Phase 2
and Phase 3 strategies and their isolated evaluator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from enum import Enum
from types import MappingProxyType, SimpleNamespace
from collections.abc import Iterable, Mapping

from .errors import ValidationError
from .inventory import Inventory, InventorySnapshot
from .layout import is_storage_compatible
from .models import EventType, InventoryEvent
from .mycelium import MycoSpaceAdaptiveStrategy
from .numeric import DecimalLike, to_decimal
from .planning import PlanEvaluation, PlanStatus, PlanningInput, evaluate_plan
from .shelf_identification import (
    PlanShelfIdentificationResult,
    ShelfIdentificationStatus,
    ShelfReservationTracker,
    WarehouseShelfCatalog,
    identify_shelves_for_evaluation,
)
from .simulation import project
from .strategies import CostAwareStrategy, GreedyStrategy


class AvailabilityStatus(str, Enum):
    AVAILABLE = "AVAILABLE"
    INSUFFICIENT_CAPACITY = "INSUFFICIENT_CAPACITY"
    UNVERIFIED = "UNVERIFIED"


@dataclass(frozen=True, slots=True)
class ZoneAvailability:
    zone_id: str
    zone_name: str
    compatible: bool
    occupied_volume_m3: Decimal
    available_volume_m3: Decimal
    required_volume_m3: Decimal
    remaining_capacity_m3: Decimal
    zone_capacity_sufficient: bool
    shelf_status: str
    eligible_locations: tuple[str, ...] = ()
    explanation: str = ""
    shelf_rejections: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "eligible_locations", tuple(self.eligible_locations))
        object.__setattr__(
            self,
            "shelf_rejections",
            MappingProxyType({k: tuple(v) for k, v in sorted(self.shelf_rejections.items())}),
        )


@dataclass(frozen=True, slots=True)
class AvailabilityResult:
    status: AvailabilityStatus
    sku_id: str
    quantity: int
    arrival_time: datetime | None
    required_volume_m3: Decimal
    zone_results: tuple[ZoneAvailability, ...]
    explanation: str
    inventory_fingerprint_before: tuple[tuple[str, str, str, int], ...]
    inventory_fingerprint_after: tuple[tuple[str, str, str, int], ...]
    is_synthetic_shelf_data: bool

    @property
    def inventory_unchanged(self) -> bool:
        return self.inventory_fingerprint_before == self.inventory_fingerprint_after


@dataclass(frozen=True, slots=True)
class OptimizationStrategyResult:
    strategy_name: str
    evaluation: PlanEvaluation
    shelf_identification: PlanShelfIdentificationResult
    explanation: str


@dataclass(frozen=True, slots=True)
class OptimizationResult:
    sku_id: str
    quantity: int
    target_zone_id: str
    arrival_time: datetime
    required_volume_m3: Decimal
    recommended_strategy: str | None
    strategies: tuple[OptimizationStrategyResult, ...]
    explanation: str
    inventory_fingerprint_before: tuple[tuple[str, str, str, int], ...]
    inventory_fingerprint_after: tuple[tuple[str, str, str, int], ...]

    @property
    def inventory_unchanged(self) -> bool:
        return self.inventory_fingerprint_before == self.inventory_fingerprint_after


def _snapshot(source: Inventory | InventorySnapshot) -> InventorySnapshot:
    return source.snapshot() if isinstance(source, Inventory) else source


def _fingerprint(snapshot: InventorySnapshot) -> tuple[tuple[str, str, str, int], ...]:
    return tuple(
        (key.sku_id, key.zone_id, key.shelf_id or "", qty)
        for key, qty in sorted(snapshot.quantities.items(), key=lambda item: item[0].sort_tuple())
    )


def _validate_quantity(quantity: int) -> None:
    if isinstance(quantity, bool) or not isinstance(quantity, int) or quantity <= 0:
        raise ValidationError(f"quantity must be a positive integer, got {quantity!r}")


def _snapshot_at(
    snapshot: InventorySnapshot,
    events: Iterable[InventoryEvent],
    arrival_time: datetime | None,
) -> InventorySnapshot:
    if arrival_time is None:
        return snapshot
    if arrival_time.tzinfo is None or arrival_time.utcoffset() is None:
        raise ValidationError("arrival_time must be timezone-aware")
    relevant = tuple(event for event in events if event.timestamp <= arrival_time)
    if not relevant:
        return snapshot
    projection = project(snapshot, relevant)
    return InventorySnapshot(
        layout=snapshot.layout,
        quantities=projection.projected_quantities,
        applied_event_ids=snapshot.applied_event_ids,
        last_event_at=snapshot.last_event_at,
    )


def check_availability(
    source: Inventory | InventorySnapshot,
    shelf_catalog: WarehouseShelfCatalog,
    *,
    sku_id: str,
    quantity: int,
    target_zone_id: str | None = None,
    arrival_time: datetime | None = None,
    scheduled_events: Iterable[InventoryEvent] = (),
) -> AvailabilityResult:
    """Check zone capacity and shelf placement without reserving or mutating stock."""
    _validate_quantity(quantity)
    original = _snapshot(source)
    before = _fingerprint(original)
    layout = original.layout
    sku = layout.sku(sku_id)
    if target_zone_id is not None:
        layout.zone(target_zone_id)
        zone_ids = (target_zone_id,)
    else:
        zone_ids = tuple(sorted(layout.zones))

    effective = _snapshot_at(original, scheduled_events, arrival_time)
    volumes = effective.zone_volumes()
    required = sku.volume_for(quantity)
    rows: list[ZoneAvailability] = []

    for zone_id in zone_ids:
        zone = layout.zone(zone_id)
        compatible = is_storage_compatible(sku, zone)
        available = max(Decimal(0), zone.capacity_m3 - volumes[zone_id])
        remaining = available - required
        zone_ok = compatible and remaining >= 0
        shelf_status = "NOT_CHECKED"
        eligible: tuple[str, ...] = ()
        rejections: dict[str, tuple[str, ...]] = {}

        if not compatible:
            explanation = (
                f"Zone supports {', '.join(sorted(c.value for c in zone.storage_classes))}; "
                f"SKU requires {sku.storage_class.value}."
            )
        elif not zone_ok:
            explanation = (
                f"Zone-level physical capacity is short by {-remaining:.3f} m³; "
                "shelf placement was not attempted."
            )
        else:
            # The existing tracker uses only these request fields.  A fresh tracker makes
            # this a probe: its internal reservation is discarded after this call.
            probe = SimpleNamespace(
                action_id="AVAILABILITY-PROBE",
                sku_id=sku_id,
                target_zone_id=zone_id,
                quantity=quantity,
            )
            recommendation = ShelfReservationTracker(
                layout, shelf_catalog, snapshot=effective
            ).identify_for_action(probe, parent_plan_status=PlanStatus.FEASIBLE)
            shelf_status = recommendation.status.value
            rejections = {
                sid: tuple(code.value for code in codes)
                for sid, codes in recommendation.shelf_rejections.items()
            }
            if recommendation.status is ShelfIdentificationStatus.ASSIGNED:
                eligible = tuple(
                    shelf.shelf_id
                    for shelf in shelf_catalog.shelves_in_zone(zone_id)
                    if shelf.shelf_id not in recommendation.shelf_rejections
                )
            explanation = recommendation.reason

        rows.append(
            ZoneAvailability(
                zone_id=zone_id,
                zone_name=zone.name,
                compatible=compatible,
                occupied_volume_m3=volumes[zone_id],
                available_volume_m3=available,
                required_volume_m3=required,
                remaining_capacity_m3=remaining,
                zone_capacity_sufficient=zone_ok,
                shelf_status=shelf_status,
                eligible_locations=eligible,
                explanation=explanation,
                shelf_rejections=rejections,
            )
        )

    if any(r.zone_capacity_sufficient and r.shelf_status == "ASSIGNED" for r in rows):
        status = AvailabilityStatus.AVAILABLE
        explanation = "Zone capacity and at least one shelf placement are verified."
    elif any(r.zone_capacity_sufficient and r.shelf_status == "UNVERIFIED" for r in rows):
        status = AvailabilityStatus.UNVERIFIED
        explanation = (
            "Zone-level capacity exists, but shelf placement cannot be verified from the "
            "configured dimensions, weight, or shelf state."
        )
    else:
        status = AvailabilityStatus.INSUFFICIENT_CAPACITY
        explanation = (
            "No requested zone has both sufficient physical capacity and a suitable configured shelf."
        )

    after = _fingerprint(_snapshot(source))
    return AvailabilityResult(
        status=status,
        sku_id=sku_id,
        quantity=quantity,
        arrival_time=arrival_time,
        required_volume_m3=required,
        zone_results=tuple(rows),
        explanation=explanation,
        inventory_fingerprint_before=before,
        inventory_fingerprint_after=after,
        is_synthetic_shelf_data=shelf_catalog.is_synthetic,
    )


def run_optimization(
    source: Inventory | InventorySnapshot,
    shelf_catalog: WarehouseShelfCatalog,
    *,
    sku_id: str,
    quantity: int,
    target_zone_id: str,
    arrival_time: datetime,
    threshold_fraction: DecimalLike = Decimal("0.95"),
    blocked_route_ids: Iterable[str] = (),
    distance_weight: DecimalLike = Decimal("0.02"),
) -> OptimizationResult:
    """Evaluate existing planners for one inbound shipment; never execute movements."""
    _validate_quantity(quantity)
    if arrival_time.tzinfo is None or arrival_time.utcoffset() is None:
        raise ValidationError("arrival_time must be timezone-aware")
    original = _snapshot(source)
    before = _fingerprint(original)
    layout = original.layout
    layout.validate_placement(sku_id, target_zone_id, "Optimization request")
    event = InventoryEvent(
        event_id="OPS-INBOUND-0001",
        timestamp=arrival_time,
        event_type=EventType.INBOUND,
        sku_id=sku_id,
        zone_id=target_zone_id,
        quantity=quantity,
    )
    planning_input = PlanningInput.from_inventory(
        original,
        (event,),
        blocked_route_ids=blocked_route_ids,
        threshold_override=to_decimal(threshold_fraction, "threshold_fraction"),
    )
    dw = to_decimal(distance_weight, "distance_weight")
    planners = (
        MycoSpaceAdaptiveStrategy(distance_weight=dw),
        CostAwareStrategy(distance_weight=dw),
        GreedyStrategy(),
    )
    strategy_rows: list[OptimizationStrategyResult] = []
    for planner in planners:
        plan = planner.build_plan(planning_input)
        evaluation = evaluate_plan(planning_input, plan)
        shelves = identify_shelves_for_evaluation(
            evaluation, layout, shelf_catalog, snapshot=original
        )
        if plan.status is PlanStatus.NO_MOVE:
            detail = "No-Move gate: the inbound remains within the operational ceiling."
        elif plan.status is PlanStatus.INFEASIBLE:
            detail = "Rejected: no feasible set of active routes and compatible capacity prevents overflow."
        else:
            detail = (
                f"{evaluation.kpis.action_count} recommended action(s), "
                f"{evaluation.kpis.handling_effort_m3:.3f} m³ handling effort, "
                f"{evaluation.kpis.volume_distance_m4:.3f} m³·m physical volume-distance."
            )
        if evaluation.violations:
            detail += " " + " ".join(evaluation.violations)
        if plan.notes:
            detail += " " + " ".join(plan.notes)
        actions = (*plan.relocations, *plan.direct_putaways)
        if actions:
            detail += " Routes: " + "; ".join(
                f"{action.route_id} "
                f"{getattr(action, 'original_zone_id', getattr(action, 'source_zone_id', '?'))}"
                f"→{action.target_zone_id} ({action.quantity} units)"
                for action in actions
            ) + "."
        if planning_input.blocked_route_ids:
            detail += (
                " Rejected blocked routes: "
                + ", ".join(sorted(planning_input.blocked_route_ids))
                + "."
            )
        shelf_rejections = [
            rec
            for rec in shelves.recommendations
            if rec.status is not ShelfIdentificationStatus.ASSIGNED
        ]
        if shelf_rejections:
            detail += " Shelf rejection(s): " + " ".join(
                f"{rec.action_id}: {rec.reason}" for rec in shelf_rejections
            )
        strategy_rows.append(
            OptimizationStrategyResult(planner.name, evaluation, shelves, detail)
        )

    feasible = [
        row
        for row in strategy_rows
        if row.evaluation.is_valid
        and row.evaluation.plan.status is not PlanStatus.INFEASIBLE
        and (
            row.evaluation.kpis.action_count == 0
            or (
                row.shelf_identification.identification_executed
                and row.shelf_identification.assigned_count
                == row.evaluation.kpis.action_count
            )
        )
    ]
    if feasible:
        strategy_priority = {"mycospace": 0, "cost_aware": 1, "greedy": 2}
        best = min(
            feasible,
            key=lambda row: (
                row.evaluation.kpis.unresolved_overflow_m3,
                row.evaluation.kpis.handling_effort_m3,
                row.evaluation.kpis.volume_distance_m4,
                strategy_priority.get(row.strategy_name, 99),
            ),
        )
        recommended = best.strategy_name
        explanation = (
            f"Recommend {recommended}; this is a read-only plan and no inventory movement was executed."
        )
    else:
        recommended = None
        explanation = (
            "No feasible recommendation passed the physical and safety constraints; no movement was executed."
        )

    after = _fingerprint(_snapshot(source))
    return OptimizationResult(
        sku_id=sku_id,
        quantity=quantity,
        target_zone_id=target_zone_id,
        arrival_time=arrival_time,
        required_volume_m3=layout.sku(sku_id).volume_for(quantity),
        recommended_strategy=recommended,
        strategies=tuple(strategy_rows),
        explanation=explanation,
        inventory_fingerprint_before=before,
        inventory_fingerprint_after=after,
    )
