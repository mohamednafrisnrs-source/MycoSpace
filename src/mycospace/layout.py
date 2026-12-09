"""Warehouse layout (static catalog) and reference / compatibility validation."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from .errors import StorageIncompatibilityError, UnknownReferenceError, ValidationError
from .models import SKU, InventoryEvent, InventoryRecord, Route, Zone


def is_storage_compatible(sku: SKU, zone: Zone) -> bool:
    """True if ``zone`` supports the storage class required by ``sku``."""
    return zone.accepts(sku.storage_class)


@dataclass(frozen=True)
class WarehouseLayout:
    """Static description of a warehouse: zones, SKUs and routes.

    The layout holds no stock; stock lives only in :class:`Inventory`.
    """

    zones: Mapping[str, Zone]
    skus: Mapping[str, SKU]
    routes: Mapping[str, Route] = field(default_factory=dict)

    @classmethod
    def build(
        cls,
        zones: Iterable[Zone],
        skus: Iterable[SKU],
        routes: Iterable[Route] = (),
    ) -> WarehouseLayout:
        return cls(
            zones=_index(zones, "zone_id", "zone"),
            skus=_index(skus, "sku_id", "SKU"),
            routes=_index(routes, "route_id", "route"),
        )

    def __post_init__(self) -> None:
        object.__setattr__(self, "zones", MappingProxyType(dict(self.zones)))
        object.__setattr__(self, "skus", MappingProxyType(dict(self.skus)))
        object.__setattr__(self, "routes", MappingProxyType(dict(self.routes)))
        for route in self.routes.values():
            for zone_id in (route.origin_zone_id, route.destination_zone_id):
                if zone_id not in self.zones:
                    raise UnknownReferenceError(
                        f"Route {route.route_id} references unknown zone {zone_id!r}"
                    )

    def zone(self, zone_id: str) -> Zone:
        try:
            return self.zones[zone_id]
        except KeyError:
            raise UnknownReferenceError(f"Unknown zone {zone_id!r}") from None

    def sku(self, sku_id: str) -> SKU:
        try:
            return self.skus[sku_id]
        except KeyError:
            raise UnknownReferenceError(f"Unknown SKU {sku_id!r}") from None

    def validate_placement(self, sku_id: str, zone_id: str, context: str) -> tuple[SKU, Zone]:
        """Resolve references and check storage compatibility."""
        sku = self.sku(sku_id)
        zone = self.zone(zone_id)
        if not is_storage_compatible(sku, zone):
            allowed = ", ".join(sorted(c.value for c in zone.storage_classes))
            raise StorageIncompatibilityError(
                f"{context}: SKU {sku_id} requires {sku.storage_class.value} storage; "
                f"zone {zone_id} supports [{allowed}]"
            )
        return sku, zone

    def validate_record(self, record: InventoryRecord) -> None:
        self.validate_placement(record.sku_id, record.zone_id, f"Record {record.key}")

    def validate_event(self, event: InventoryEvent) -> None:
        self.validate_placement(event.sku_id, event.zone_id, f"Event {event.event_id}")


def _index(items: Iterable, attr: str, label: str) -> dict:
    out: dict = {}
    for item in items:
        key = getattr(item, attr)
        if key in out:
            raise ValidationError(f"Duplicate {label} id {key!r}")
        out[key] = item
    return out
