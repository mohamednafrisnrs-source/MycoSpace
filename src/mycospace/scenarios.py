"""Hand-built reference scenarios (including the Phase 1 acceptance case)."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

from .inventory import Inventory
from .layout import WarehouseLayout
from .models import SKU, EventType, InventoryEvent, InventoryRecord, StorageClass, Zone


def acceptance_scenario() -> tuple[Inventory, list[InventoryEvent]]:
    """Zone A: 100 m³ capacity, 90 m³ occupied; +16 m³ inbound then −3 m³ outbound.

    Expected: final 103 m³, peak 106 m³ after the inbound, overflow detected.
    """
    layout = WarehouseLayout.build(
        zones=[Zone("A", "Zone A", Decimal("100"), frozenset({StorageClass.AMBIENT}))],
        skus=[SKU("BOX-1M3", "One cubic metre box", Decimal("1"), StorageClass.AMBIENT)],
    )
    inventory = Inventory(layout, [InventoryRecord("BOX-1M3", "A", 90)])
    events = [
        InventoryEvent(
            "OUT-001", datetime(2027, 1, 4, 10, 0, tzinfo=timezone.utc),
            EventType.OUTBOUND, "BOX-1M3", "A", 3,
        ),
        InventoryEvent(
            "IN-001", datetime(2027, 1, 4, 9, 0, tzinfo=timezone.utc),
            EventType.INBOUND, "BOX-1M3", "A", 16,
        ),
    ]
    return inventory, events
