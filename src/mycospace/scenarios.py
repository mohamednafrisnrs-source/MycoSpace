"""Hand-built reference scenarios (Phase 1 acceptance + Phase 2 baseline benchmarks)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

from .inventory import Inventory
from .layout import WarehouseLayout, is_storage_compatible
from .models import SKU, EventType, InventoryEvent, InventoryRecord, StorageClass, Zone
from .planning import PlanningInput
from .synthetic import DEFAULT_SEED, DEFAULT_START, build_synthetic_inventory, generate_synthetic_events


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


def normal_baseline_scenario(seed: int = DEFAULT_SEED) -> PlanningInput:
    """Phase 2 normal operating scenario on the six-zone synthetic warehouse.

    Balanced inbound/outbound traffic (20 events) stays comfortably within the
    95% operational planning ceiling in every zone, so all well-behaved strategies
    should select ``NO_MOVE`` with zero handling effort and zero travel distance.
    """
    inventory = build_synthetic_inventory(seed)
    events = generate_synthetic_events(inventory, count=20, seed=seed, inbound_bias=0.55)
    return PlanningInput.from_inventory(inventory, events)


def inbound_surge_scenario(seed: int = DEFAULT_SEED) -> PlanningInput:
    """Phase 2 inbound-surge scenario on the six-zone synthetic warehouse.

    Starts from the seeded six-zone synthetic warehouse and injects a deterministic
    wave of heavy ambient/bulk arrivals concentrated on Zone A (Ambient Racking,
    1200 m³) and Zone F (Cross-dock Staging, 900 m³), pushing both zones well past
    100% physical capacity under static assignment while compatible capacity remains
    available in Zone B (Ambient Bulk Floor, 1800 m³) and across the network.

    Also includes a scheduled outbound pick from Zone A so planners must respect
    outbound stock conservation while relieving the surge.
    """
    inventory = build_synthetic_inventory(seed)
    layout = inventory.layout
    t0 = DEFAULT_START

    # Pick deterministic ambient & bulk SKUs from the synthetic catalog
    amb_skus = sorted(
        (s for s in layout.skus.values() if s.storage_class is StorageClass.AMBIENT),
        key=lambda s: s.sku_id,
    )
    bulk_skus = sorted(
        (s for s in layout.skus.values() if s.storage_class is StorageClass.BULK),
        key=lambda s: s.sku_id,
    )
    amb_primary = amb_skus[0]
    amb_secondary = amb_skus[1]
    bulk_primary = bulk_skus[0]

    # Zone A starts ~490.60 / 1200 m³ (ceiling 1140 m³); 3 inbound waves push peak >1200 m³.
    # Zone F starts ~626.09 / 900 m³ (ceiling 855 m³); 2 inbound waves push peak >900 m³.
    # Zone B starts ~878.33 / 1800 m³ (ceiling 1710 m³), leaving ~831 m³ of compatible ambient/bulk headroom.
    # Seed-42 routes include R-AF (26 m), R-AB (75 m), R-FA (163 m), and R-FB (174 m).
    qty_a1 = max(1, int(Decimal("320") / amb_primary.unit_volume_m3))
    qty_a2 = max(1, int(Decimal("280") / amb_secondary.unit_volume_m3))
    qty_a3 = max(1, int(Decimal("220") / amb_primary.unit_volume_m3))
    qty_f1 = max(1, int(Decimal("200") / amb_secondary.unit_volume_m3))
    qty_f2 = max(1, int(Decimal("160") / bulk_primary.unit_volume_m3))

    existing_a_qty = inventory.quantity(amb_primary.sku_id, "A")
    outbound_a_qty = max(1, existing_a_qty // 2) if existing_a_qty > 0 else 1

    events: list[InventoryEvent] = [
        InventoryEvent(
            "SRG-001", t0 + timedelta(minutes=15),
            EventType.INBOUND, amb_primary.sku_id, "A", qty_a1,
        ),
        InventoryEvent(
            "SRG-002", t0 + timedelta(minutes=30),
            EventType.INBOUND, amb_secondary.sku_id, "F", qty_f1,
        ),
        InventoryEvent(
            "SRG-003", t0 + timedelta(minutes=45),
            EventType.INBOUND, amb_secondary.sku_id, "A", qty_a2,
        ),
        InventoryEvent(
            "SRG-004", t0 + timedelta(minutes=60),
            EventType.INBOUND, bulk_primary.sku_id, "F", qty_f2,
        ),
        InventoryEvent(
            "SRG-005", t0 + timedelta(minutes=75),
            EventType.INBOUND, amb_primary.sku_id, "A", qty_a3,
        ),
        InventoryEvent(
            "SRG-006", t0 + timedelta(minutes=90),
            EventType.OUTBOUND, amb_primary.sku_id, "A", outbound_a_qty,
        ),
    ]
    # Ensure every event is layout-valid
    for e in events:
        assert is_storage_compatible(layout.sku(e.sku_id), layout.zone(e.zone_id))
    return PlanningInput.from_inventory(inventory, events)
