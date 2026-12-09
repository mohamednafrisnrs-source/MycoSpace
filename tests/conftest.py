from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from mycospace import (
    SKU,
    EventType,
    Inventory,
    InventoryEvent,
    InventoryRecord,
    StorageClass,
    WarehouseLayout,
    Zone,
)

T0 = datetime(2027, 1, 4, 8, 0, tzinfo=timezone.utc)


def at(minutes: int) -> datetime:
    return T0 + timedelta(minutes=minutes)


def inbound(eid: str, minutes: int, sku: str, zone: str, qty: int, shelf: str | None = None):
    return InventoryEvent(eid, at(minutes), EventType.INBOUND, sku, zone, qty, shelf)


def outbound(eid: str, minutes: int, sku: str, zone: str, qty: int, shelf: str | None = None):
    return InventoryEvent(eid, at(minutes), EventType.OUTBOUND, sku, zone, qty, shelf)


@pytest.fixture
def layout() -> WarehouseLayout:
    return WarehouseLayout.build(
        zones=[
            Zone("A", "Ambient", Decimal("100"), frozenset({StorageClass.AMBIENT})),
            Zone("C", "Chilled", Decimal("50"), frozenset({StorageClass.CHILLED}),
                 warning_threshold=Decimal("0.80")),
        ],
        skus=[
            SKU("BOX", "Box", Decimal("1"), StorageClass.AMBIENT),
            SKU("TOTE", "Tote", Decimal("0.25"), StorageClass.AMBIENT),
            SKU("MILK", "Milk crate", Decimal("0.1"), StorageClass.CHILLED),
        ],
    )


@pytest.fixture
def inventory(layout: WarehouseLayout) -> Inventory:
    return Inventory(layout, [InventoryRecord("BOX", "A", 90), InventoryRecord("MILK", "C", 100)])
