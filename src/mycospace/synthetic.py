"""Reproducible synthetic data: a six-zone warehouse and event streams.

Everything is derived from an explicit seed via a private ``random.Random``
instance and iterates over sorted collections, so the same seed always yields
byte-identical layouts, inventories and events. No wall-clock time is used.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from .inventory import Inventory, InventorySnapshot
from .layout import WarehouseLayout, is_storage_compatible
from .models import (
    SKU,
    EventType,
    InventoryEvent,
    InventoryRecord,
    Route,
    StorageClass,
    StockKey,
    Zone,
)

DEFAULT_SEED = 42
DEFAULT_START = datetime(2027, 1, 4, 6, 0, tzinfo=timezone.utc)

_ZONES: tuple[tuple[str, str, int, tuple[StorageClass, ...]], ...] = (
    ("A", "Ambient Racking", 1200, (StorageClass.AMBIENT,)),
    ("B", "Ambient Bulk Floor", 1800, (StorageClass.AMBIENT, StorageClass.BULK)),
    ("C", "Chilled Room", 600, (StorageClass.CHILLED,)),
    ("D", "Frozen Room", 400, (StorageClass.FROZEN,)),
    ("E", "Hazmat Cage", 250, (StorageClass.HAZMAT,)),
    ("F", "Cross-dock Staging", 900, (StorageClass.AMBIENT, StorageClass.BULK)),
)

_ROUTES: tuple[tuple[str, str], ...] = (
    ("A", "B"), ("B", "A"), ("B", "F"), ("F", "B"), ("A", "F"), ("F", "A"),
    ("A", "C"), ("C", "A"), ("C", "D"), ("D", "C"), ("A", "E"), ("E", "A"),
)

SKUS_PER_CLASS = 4


def _cents(n: int) -> Decimal:
    return Decimal(n).scaleb(-2)


def build_synthetic_layout(seed: int = DEFAULT_SEED) -> WarehouseLayout:
    rng = random.Random(seed)
    zones = [Zone(zid, name, Decimal(cap), frozenset(classes)) for zid, name, cap, classes in _ZONES]
    skus = [
        SKU(
            sku_id=f"{sc.value[:3].upper()}-{i:03d}",
            name=f"{sc.value.title()} item {i}",
            unit_volume_m3=_cents(rng.randint(5, 250)),  # 0.05 – 2.50 m³
            storage_class=sc,
        )
        for sc in StorageClass
        for i in range(1, SKUS_PER_CLASS + 1)
    ]
    routes = [
        Route(f"R-{o}{d}", o, d, Decimal(rng.randint(20, 180)))
        for o, d in _ROUTES
    ]
    return WarehouseLayout.build(zones, skus, routes)


def build_synthetic_inventory(seed: int = DEFAULT_SEED) -> Inventory:
    """Six-zone warehouse with each zone filled to a seeded 40–70% of capacity."""
    layout = build_synthetic_layout(seed)
    rng = random.Random(seed + 1)
    records: list[InventoryRecord] = []
    for zone_id in sorted(layout.zones):
        zone = layout.zones[zone_id]
        compatible = [layout.skus[s] for s in sorted(layout.skus)
                      if is_storage_compatible(layout.skus[s], zone)]
        target = zone.capacity_m3 * _cents(rng.randint(40, 70))
        share = target / len(compatible)
        for sku in compatible:
            qty = int(share / sku.unit_volume_m3)
            if qty > 0:
                records.append(InventoryRecord(sku.sku_id, zone_id, qty))
    return Inventory(layout, records)


def generate_synthetic_events(
    source: Inventory | InventorySnapshot,
    count: int = 40,
    seed: int = DEFAULT_SEED,
    start: datetime = DEFAULT_START,
    inbound_bias: float = 0.6,
) -> list[InventoryEvent]:
    """Generate ``count`` valid events (never negative stock) against ``source``.

    Events are *proposals*: they are returned, not applied. Inbound volume is
    not capped, so projections can reveal warnings and overflows.
    """
    snapshot = source.snapshot() if isinstance(source, Inventory) else source
    layout = snapshot.layout
    rng = random.Random(seed + 2)
    working: dict[StockKey, int] = dict(snapshot.quantities)
    t = max(start, snapshot.last_event_at) if snapshot.last_event_at else start
    zone_ids = sorted(layout.zones)
    events: list[InventoryEvent] = []

    for i in range(1, count + 1):
        t += timedelta(minutes=rng.randint(5, 90))
        stocked = sorted((k for k, q in working.items() if q > 0), key=StockKey.sort_tuple)
        if rng.random() < inbound_bias or not stocked:
            zone = layout.zones[rng.choice(zone_ids)]
            compatible = [s for s in sorted(layout.skus)
                          if is_storage_compatible(layout.skus[s], zone)]
            sku = layout.skus[rng.choice(compatible)]
            budget = zone.capacity_m3 * _cents(rng.randint(2, 12))  # 2–12% of capacity
            qty = max(1, int(budget / sku.unit_volume_m3))
            key = StockKey(sku.sku_id, zone.zone_id)
            etype = EventType.INBOUND
            working[key] = working.get(key, 0) + qty
        else:
            key = rng.choice(stocked)
            qty = rng.randint(1, working[key])
            etype = EventType.OUTBOUND
            working[key] -= qty
        events.append(
            InventoryEvent(f"EVT-{i:05d}", t, etype, key.sku_id, key.zone_id, qty, key.shelf_id)
        )
    return events
