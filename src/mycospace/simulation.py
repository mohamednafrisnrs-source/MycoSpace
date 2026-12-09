"""Forecasting: chronological projection of future events.

A projection reads an :class:`InventorySnapshot` and replays proposed events
on a private copy. It never mutates the :class:`Inventory`; committing actual
movements is done separately via :meth:`Inventory.apply_events`.

Capacity is *not* enforced here (that would hide the problem we want to
see). Instead every zone's occupancy is tracked after every event so that
intermediate peaks and overflows are detected, not just the final state.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import Enum
from types import MappingProxyType

from .inventory import Inventory, InventorySnapshot
from .ledger import apply_event_to, order_events
from .models import InventoryEvent, StockKey, Zone
from .occupancy import UTILIZATION_QUANTUM


class AlertLevel(int, Enum):
    NORMAL = 0
    WARNING = 1
    OVERFLOW = 2


def classify(zone: Zone, occupied_m3: Decimal) -> AlertLevel:
    if occupied_m3 > zone.capacity_m3:
        return AlertLevel.OVERFLOW
    if occupied_m3 >= zone.warning_level_m3:
        return AlertLevel.WARNING
    return AlertLevel.NORMAL


@dataclass(frozen=True, slots=True)
class OccupancyPoint:
    """Zone occupancy after an event (``event_id is None`` = starting state)."""

    occupied_m3: Decimal
    event_id: str | None = None
    timestamp: datetime | None = None


@dataclass(frozen=True, slots=True)
class CapacityAlert:
    """Raised when a zone escalates to WARNING or OVERFLOW."""

    level: AlertLevel
    zone_id: str
    occupied_m3: Decimal
    capacity_m3: Decimal
    event_id: str | None
    timestamp: datetime | None

    @property
    def utilization(self) -> Decimal:
        return (self.occupied_m3 / self.capacity_m3).quantize(UTILIZATION_QUANTUM)

    @property
    def excess_m3(self) -> Decimal:
        return max(Decimal(0), self.occupied_m3 - self.capacity_m3)

    def describe(self) -> str:
        where = f"after {self.event_id} @ {self.timestamp.isoformat()}" if self.event_id else "at start"
        text = (
            f"{self.level.name}: zone {self.zone_id} {where}: "
            f"{self.occupied_m3} / {self.capacity_m3} m³ ({self.utilization:.2%})"
        )
        if self.level is AlertLevel.OVERFLOW:
            text += f", over by {self.excess_m3} m³"
        return text


@dataclass(frozen=True)
class ZoneProjection:
    zone_id: str
    capacity_m3: Decimal
    warning_level_m3: Decimal
    timeline: tuple[OccupancyPoint, ...]
    alerts: tuple[CapacityAlert, ...]

    @property
    def initial_m3(self) -> Decimal:
        return self.timeline[0].occupied_m3

    @property
    def final_m3(self) -> Decimal:
        return self.timeline[-1].occupied_m3

    @property
    def peak(self) -> OccupancyPoint:
        """Highest occupancy; ties resolve to the earliest point."""
        best = self.timeline[0]
        for point in self.timeline[1:]:
            if point.occupied_m3 > best.occupied_m3:
                best = point
        return best

    @property
    def peak_m3(self) -> Decimal:
        return self.peak.occupied_m3

    @property
    def overflow_detected(self) -> bool:
        """True if the zone overflows at *any* point, even if it recovers."""
        return self.peak_m3 > self.capacity_m3

    @property
    def peak_overflow_m3(self) -> Decimal:
        return max(Decimal(0), self.peak_m3 - self.capacity_m3)

    @property
    def final_overflow(self) -> bool:
        return self.final_m3 > self.capacity_m3

    @property
    def first_overflow(self) -> CapacityAlert | None:
        return next((a for a in self.alerts if a.level is AlertLevel.OVERFLOW), None)

    @property
    def peak_exceeds_final(self) -> bool:
        return self.peak_m3 > self.final_m3


@dataclass(frozen=True)
class ProjectionResult:
    events: tuple[InventoryEvent, ...]
    zones: Mapping[str, ZoneProjection]
    projected_quantities: Mapping[StockKey, int]

    @property
    def alerts(self) -> tuple[CapacityAlert, ...]:
        """All alerts, in chronological (then zone) order."""
        return self._alerts

    @property
    def overflow_zones(self) -> tuple[str, ...]:
        return tuple(z for z, p in self.zones.items() if p.overflow_detected)

    def __post_init__(self) -> None:
        order = {e.event_id: i for i, e in enumerate(self.events)}
        alerts = [a for p in self.zones.values() for a in p.alerts]
        alerts.sort(key=lambda a: (-1 if a.event_id is None else order[a.event_id], a.zone_id))
        object.__setattr__(self, "_alerts", tuple(alerts))


def project(
    source: Inventory | InventorySnapshot, events: Iterable[InventoryEvent]
) -> ProjectionResult:
    """Replay ``events`` chronologically against a copy of ``source``."""
    snapshot = source.snapshot() if isinstance(source, Inventory) else source
    layout = snapshot.layout
    ordered = order_events(
        events,
        seen_event_ids=snapshot.applied_event_ids,
        not_before=snapshot.last_event_at,
    )

    quantities = dict(snapshot.quantities)
    volumes = snapshot.zone_volumes()
    timelines: dict[str, list[OccupancyPoint]] = {}
    alerts: dict[str, list[CapacityAlert]] = {}
    levels: dict[str, AlertLevel] = {}

    def record(zone: Zone, point: OccupancyPoint) -> None:
        timelines[zone.zone_id].append(point)
        level = classify(zone, point.occupied_m3)
        if level > levels.get(zone.zone_id, AlertLevel.NORMAL):
            alerts[zone.zone_id].append(
                CapacityAlert(
                    level, zone.zone_id, point.occupied_m3, zone.capacity_m3,
                    point.event_id, point.timestamp,
                )
            )
        levels[zone.zone_id] = level

    for zone_id in sorted(layout.zones):
        timelines[zone_id] = []
        alerts[zone_id] = []
        record(layout.zone(zone_id), OccupancyPoint(volumes[zone_id]))

    for event in ordered:
        apply_event_to(layout, quantities, volumes, event)
        record(
            layout.zone(event.zone_id),
            OccupancyPoint(volumes[event.zone_id], event.event_id, event.timestamp),
        )

    zones = {
        zone_id: ZoneProjection(
            zone_id=zone_id,
            capacity_m3=layout.zone(zone_id).capacity_m3,
            warning_level_m3=layout.zone(zone_id).warning_level_m3,
            timeline=tuple(timelines[zone_id]),
            alerts=tuple(alerts[zone_id]),
        )
        for zone_id in sorted(layout.zones)
    }
    return ProjectionResult(
        events=tuple(ordered),
        zones=MappingProxyType(zones),
        projected_quantities=MappingProxyType(quantities),
    )
