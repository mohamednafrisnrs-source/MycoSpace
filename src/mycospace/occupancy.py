"""Zone occupancy calculations (exact, Decimal-based)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal

from .layout import WarehouseLayout
from .models import StockKey, Zone

UTILIZATION_QUANTUM = Decimal("0.0001")


@dataclass(frozen=True, slots=True)
class ZoneOccupancy:
    zone_id: str
    capacity_m3: Decimal
    occupied_m3: Decimal
    warning_level_m3: Decimal

    @classmethod
    def for_zone(cls, zone: Zone, occupied_m3: Decimal) -> ZoneOccupancy:
        return cls(zone.zone_id, zone.capacity_m3, occupied_m3, zone.warning_level_m3)

    @property
    def free_m3(self) -> Decimal:
        """Remaining capacity; negative when the zone is overflowing."""
        return self.capacity_m3 - self.occupied_m3

    @property
    def utilization(self) -> Decimal:
        """Occupied / capacity, quantized to 4 dp (e.g. 0.9000 == 90%)."""
        return (self.occupied_m3 / self.capacity_m3).quantize(UTILIZATION_QUANTUM)

    @property
    def is_warning(self) -> bool:
        return self.occupied_m3 >= self.warning_level_m3

    @property
    def is_overflow(self) -> bool:
        return self.occupied_m3 > self.capacity_m3

    @property
    def overflow_m3(self) -> Decimal:
        return max(Decimal(0), self.occupied_m3 - self.capacity_m3)


def occupancy_by_zone(
    layout: WarehouseLayout, quantities: Mapping[StockKey, int]
) -> dict[str, Decimal]:
    """Occupied m³ for every zone in the layout (zero for empty zones)."""
    totals: dict[str, Decimal] = {zone_id: Decimal(0) for zone_id in sorted(layout.zones)}
    for key, qty in quantities.items():
        totals[key.zone_id] += layout.sku(key.sku_id).volume_for(qty)
    return totals


def zone_occupancy(
    layout: WarehouseLayout, quantities: Mapping[StockKey, int], zone_id: str
) -> ZoneOccupancy:
    zone = layout.zone(zone_id)
    occupied = sum(
        (layout.sku(k.sku_id).volume_for(q) for k, q in quantities.items() if k.zone_id == zone_id),
        Decimal(0),
    )
    return ZoneOccupancy.for_zone(zone, occupied)
