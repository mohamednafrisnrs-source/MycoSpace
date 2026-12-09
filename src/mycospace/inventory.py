"""The inventory ledger: the single source of truth for actual stock."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from types import MappingProxyType

from .errors import CapacityExceededError, ValidationError
from .layout import WarehouseLayout
from .ledger import apply_event_to, order_events
from .models import EventType, InventoryEvent, InventoryRecord, StockKey
from .occupancy import ZoneOccupancy, occupancy_by_zone, zone_occupancy


@dataclass(frozen=True)
class InventorySnapshot:
    """Read-only, point-in-time copy of the ledger used for forecasting."""

    layout: WarehouseLayout
    quantities: Mapping[StockKey, int]
    applied_event_ids: frozenset[str]
    last_event_at: datetime | None

    def zone_volumes(self) -> dict[str, Decimal]:
        return occupancy_by_zone(self.layout, self.quantities)


class Inventory:
    """Actual stock. Mutated *only* through :meth:`apply_event(s)`.

    Commits are atomic: a batch is validated on a working copy and swapped in
    only if every event is valid. Forecasts never write here; they read a
    :class:`InventorySnapshot`.
    """

    def __init__(
        self,
        layout: WarehouseLayout,
        records: Iterable[InventoryRecord] = (),
        *,
        enforce_capacity: bool = True,
    ) -> None:
        self._layout = layout
        self._enforce_capacity = enforce_capacity
        self._quantities: dict[StockKey, int] = {}
        self._applied_ids: set[str] = set()
        self._history: list[InventoryEvent] = []
        self._last_event_at: datetime | None = None

        for record in records:
            layout.validate_record(record)
            if record.key in self._quantities:
                raise ValidationError(f"Duplicate opening record for {record.key}")
            self._quantities[record.key] = record.quantity

        if enforce_capacity:
            for zone_id, volume in occupancy_by_zone(layout, self._quantities).items():
                capacity = layout.zone(zone_id).capacity_m3
                if volume > capacity:
                    raise CapacityExceededError(
                        f"Opening stock in zone {zone_id} is {volume} m³, exceeds {capacity} m³"
                    )

    # ----------------------------------------------------------------- reads
    @property
    def layout(self) -> WarehouseLayout:
        return self._layout

    @property
    def last_event_at(self) -> datetime | None:
        return self._last_event_at

    @property
    def applied_event_ids(self) -> frozenset[str]:
        return frozenset(self._applied_ids)

    @property
    def history(self) -> tuple[InventoryEvent, ...]:
        return tuple(self._history)

    def quantity(self, sku_id: str, zone_id: str, shelf_id: str | None = None) -> int:
        return self._quantities.get(StockKey(sku_id, zone_id, shelf_id), 0)

    def quantities(self) -> Mapping[StockKey, int]:
        return MappingProxyType(dict(self._quantities))

    def records(self) -> list[InventoryRecord]:
        """Current stock as records, deterministically ordered."""
        return [
            InventoryRecord(k.sku_id, k.zone_id, q, k.shelf_id)
            for k, q in sorted(self._quantities.items(), key=lambda kv: kv[0].sort_tuple())
        ]

    def occupancy(self, zone_id: str) -> ZoneOccupancy:
        return zone_occupancy(self._layout, self._quantities, zone_id)

    def occupancy_report(self) -> list[ZoneOccupancy]:
        volumes = occupancy_by_zone(self._layout, self._quantities)
        return [ZoneOccupancy.for_zone(self._layout.zone(z), v) for z, v in volumes.items()]

    def snapshot(self) -> InventorySnapshot:
        return InventorySnapshot(
            layout=self._layout,
            quantities=MappingProxyType(dict(self._quantities)),
            applied_event_ids=frozenset(self._applied_ids),
            last_event_at=self._last_event_at,
        )

    # ---------------------------------------------------------------- writes
    def apply_event(self, event: InventoryEvent) -> None:
        self.apply_events([event])

    def apply_events(self, events: Iterable[InventoryEvent]) -> None:
        ordered = order_events(
            events, seen_event_ids=self._applied_ids, not_before=self._last_event_at
        )
        if not ordered:
            return
        working = dict(self._quantities)
        volumes = occupancy_by_zone(self._layout, working)
        for event in ordered:
            apply_event_to(self._layout, working, volumes, event)
            if self._enforce_capacity and event.event_type is EventType.INBOUND:
                capacity = self._layout.zone(event.zone_id).capacity_m3
                if volumes[event.zone_id] > capacity:
                    raise CapacityExceededError(
                        f"Event {event.event_id}: zone {event.zone_id} would hold "
                        f"{volumes[event.zone_id]} m³, exceeds capacity {capacity} m³"
                    )
        # Every event valid: commit atomically.
        self._quantities = working
        self._applied_ids.update(e.event_id for e in ordered)
        self._history.extend(ordered)
        self._last_event_at = ordered[-1].timestamp
