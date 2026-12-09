"""Typed, immutable domain models.

All models validate themselves on construction so an invalid object can never
exist. Volumes are ``Decimal`` (m³); quantities are whole units (``int``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from enum import Enum

from .errors import ValidationError
from .numeric import to_decimal


class StorageClass(str, Enum):
    AMBIENT = "ambient"
    CHILLED = "chilled"
    FROZEN = "frozen"
    HAZMAT = "hazmat"
    BULK = "bulk"


class EventType(str, Enum):
    INBOUND = "inbound"
    OUTBOUND = "outbound"


DEFAULT_WARNING_THRESHOLD = Decimal("0.95")


def _require_id(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{field_name} must be a non-empty string")


def _require_positive_int(value: int, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"{field_name} must be an int, got {type(value).__name__}")
    if value <= 0:
        raise ValidationError(f"{field_name} must be > 0, got {value}")


def _optional_shelf(value: str | None) -> None:
    if value is not None:
        _require_id(value, "shelf_id")


@dataclass(frozen=True, slots=True)
class Zone:
    zone_id: str
    name: str
    capacity_m3: Decimal
    storage_classes: frozenset[StorageClass]
    warning_threshold: Decimal = DEFAULT_WARNING_THRESHOLD

    def __post_init__(self) -> None:
        _require_id(self.zone_id, "zone_id")
        _require_id(self.name, "name")
        capacity = to_decimal(self.capacity_m3, "capacity_m3")
        if capacity <= 0:
            raise ValidationError(f"Zone {self.zone_id}: capacity_m3 must be > 0")
        threshold = to_decimal(self.warning_threshold, "warning_threshold")
        if not (Decimal(0) < threshold <= Decimal(1)):
            raise ValidationError(f"Zone {self.zone_id}: warning_threshold must be in (0, 1]")
        classes = frozenset(StorageClass(c) for c in self.storage_classes)
        if not classes:
            raise ValidationError(f"Zone {self.zone_id}: at least one storage class required")
        object.__setattr__(self, "capacity_m3", capacity)
        object.__setattr__(self, "warning_threshold", threshold)
        object.__setattr__(self, "storage_classes", classes)

    @property
    def warning_level_m3(self) -> Decimal:
        return self.capacity_m3 * self.warning_threshold

    def accepts(self, storage_class: StorageClass) -> bool:
        return storage_class in self.storage_classes


@dataclass(frozen=True, slots=True)
class SKU:
    sku_id: str
    name: str
    unit_volume_m3: Decimal
    storage_class: StorageClass

    def __post_init__(self) -> None:
        _require_id(self.sku_id, "sku_id")
        _require_id(self.name, "name")
        volume = to_decimal(self.unit_volume_m3, "unit_volume_m3")
        if volume <= 0:
            raise ValidationError(f"SKU {self.sku_id}: unit_volume_m3 must be > 0")
        object.__setattr__(self, "unit_volume_m3", volume)
        object.__setattr__(self, "storage_class", StorageClass(self.storage_class))

    def volume_for(self, quantity: int) -> Decimal:
        return self.unit_volume_m3 * quantity


@dataclass(frozen=True, slots=True)
class InventoryRecord:
    """Opening stock of one SKU in one zone (optionally on one shelf).

    ``shelf_id`` is reserved for future shelf-level placement; Phase 1 only
    uses it as part of the stock key and never assigns it automatically.
    """

    sku_id: str
    zone_id: str
    quantity: int
    shelf_id: str | None = None

    def __post_init__(self) -> None:
        _require_id(self.sku_id, "sku_id")
        _require_id(self.zone_id, "zone_id")
        _require_positive_int(self.quantity, "quantity")
        _optional_shelf(self.shelf_id)

    @property
    def key(self) -> StockKey:
        return StockKey(self.sku_id, self.zone_id, self.shelf_id)


@dataclass(frozen=True, slots=True)
class StockKey:
    sku_id: str
    zone_id: str
    shelf_id: str | None = None

    def sort_tuple(self) -> tuple[str, str, str]:
        return (self.zone_id, self.sku_id, self.shelf_id or "")


@dataclass(frozen=True, slots=True)
class Route:
    """A directed path between two zones (used by later phases)."""

    route_id: str
    origin_zone_id: str
    destination_zone_id: str
    distance_m: Decimal

    def __post_init__(self) -> None:
        _require_id(self.route_id, "route_id")
        _require_id(self.origin_zone_id, "origin_zone_id")
        _require_id(self.destination_zone_id, "destination_zone_id")
        if self.origin_zone_id == self.destination_zone_id:
            raise ValidationError(f"Route {self.route_id}: origin and destination must differ")
        distance = to_decimal(self.distance_m, "distance_m")
        if distance <= 0:
            raise ValidationError(f"Route {self.route_id}: distance_m must be > 0")
        object.__setattr__(self, "distance_m", distance)


@dataclass(frozen=True, slots=True)
class InventoryEvent:
    event_id: str
    timestamp: datetime
    event_type: EventType
    sku_id: str
    zone_id: str
    quantity: int
    shelf_id: str | None = None
    note: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        _require_id(self.event_id, "event_id")
        if not isinstance(self.timestamp, datetime):
            raise ValidationError(f"Event {self.event_id}: timestamp must be a datetime")
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise ValidationError(f"Event {self.event_id}: timestamp must be timezone-aware")
        object.__setattr__(self, "event_type", EventType(self.event_type))
        _require_id(self.sku_id, "sku_id")
        _require_id(self.zone_id, "zone_id")
        _require_positive_int(self.quantity, "quantity")
        _optional_shelf(self.shelf_id)

    @property
    def key(self) -> StockKey:
        return StockKey(self.sku_id, self.zone_id, self.shelf_id)

    @property
    def signed_quantity(self) -> int:
        return self.quantity if self.event_type is EventType.INBOUND else -self.quantity

    def sort_key(self) -> tuple[datetime, str]:
        """Deterministic chronological order: timestamp, then event_id."""
        return (self.timestamp, self.event_id)
