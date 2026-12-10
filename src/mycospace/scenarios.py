"""Hand-built reference scenarios (Phase 1 acceptance + Phase 2 baseline benchmarks)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

from .inventory import Inventory
from .layout import WarehouseLayout, is_storage_compatible
from .learning import EpisodeScenarioSpec, EpisodeWindow
from .models import SKU, EventType, InventoryEvent, InventoryRecord, Route, StorageClass, Zone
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


LEARNING_DEFAULT_SEED = 11


def adaptive_learning_48h_scenario(seed: int = LEARNING_DEFAULT_SEED) -> tuple[PlanningInput, EpisodeWindow]:
    """Phase 3 deterministic 48-hour multi-wave scenario demonstrating adaptive conductance learning.

    Built on the seeded six-zone synthetic warehouse (default ``seed=11``, where
    ``R-AF = 43 m`` and ``R-AB = 44 m``):
    1. Early morning staging fills Zone B and Cross-dock Zone F right up to their 95%
       operational planning ceilings.
    2. At Hour 4, an inbound wave pushes Zone A above 100% physical capacity. At uniform
       conductance ``C = 1.0``, myopic distance minimization (`CostAwareStrategy`, no-learning
       control, and Episode 1 of learning MycoSpace) diverts the spillover along the slightly
       shorter ``R-AF`` (43 m) into Cross-dock Zone F—where stock lingers above the 95%
       threshold for the remaining 44 hours.
    3. At Hour 6, scheduled outbound dispatch drains Bulk Floor Zone B well below its 95%
       ceiling, and a second afternoon surge at Hour 12 routes cleanly along ``R-AB`` (44 m)
       with high counterfactual pressure relief.
    4. Counterfactual evaluation assigns negligible/negative reward to ``R-AF`` and strong
       positive reward to ``R-AB``. From Episode 2 onward, persistent conductance on ``R-AB``
       reduces its effective distance below ``R-AF``, cutting 48-hour warehouse pressure by
       ~72% (from 1,939.20 to 543.12 m³-hours) while `CostAwareStrategy` and the no-learning
       MycoSpace control remain stuck at 1,939.20 m³-hours.
    """
    base_inv = build_synthetic_inventory(seed)
    base_layout = base_inv.layout
    t0 = DEFAULT_START
    window = EpisodeWindow.for_hours(t0, Decimal("48"))

    amb_skus = sorted(
        (s for s in base_layout.skus.values() if s.storage_class is StorageClass.AMBIENT),
        key=lambda s: s.sku_id,
    )
    bulk_skus = sorted(
        (s for s in base_layout.skus.values() if s.storage_class is StorageClass.BULK),
        key=lambda s: s.sku_id,
    )
    amb_1 = amb_skus[0]
    bulk_last = bulk_skus[-1]

    b_headroom = max(Decimal("1"), base_layout.zone("B").warning_level_m3 - base_inv.occupancy("B").occupied_m3)
    f_headroom = max(Decimal("1"), base_layout.zone("F").warning_level_m3 - base_inv.occupancy("F").occupied_m3)
    a_phys_room = max(Decimal("1"), base_layout.zone("A").capacity_m3 - base_inv.occupancy("A").occupied_m3)

    q_b_stage = max(1, int(b_headroom / bulk_last.unit_volume_m3))
    q_f_stage = max(1, int(f_headroom / bulk_last.unit_volume_m3))
    q_a_surge1 = max(1, int((a_phys_room + Decimal("33.5")) / amb_1.unit_volume_m3))
    q_b_dispatch = max(1, min(q_b_stage, int(Decimal("312") / bulk_last.unit_volume_m3)))
    q_a_surge2 = max(1, int(Decimal("48") / amb_1.unit_volume_m3))

    events: list[InventoryEvent] = [
        InventoryEvent("EP-001", t0 + timedelta(hours=1), EventType.INBOUND, bulk_last.sku_id, "B", q_b_stage),
        InventoryEvent("EP-002", t0 + timedelta(hours=2), EventType.INBOUND, bulk_last.sku_id, "F", q_f_stage),
        InventoryEvent("EP-003", t0 + timedelta(hours=4), EventType.INBOUND, amb_1.sku_id, "A", q_a_surge1),
        InventoryEvent("EP-004", t0 + timedelta(hours=6), EventType.OUTBOUND, bulk_last.sku_id, "B", q_b_dispatch),
        InventoryEvent("EP-005", t0 + timedelta(hours=12), EventType.INBOUND, amb_1.sku_id, "A", q_a_surge2),
    ]
    for e in events:
        assert is_storage_compatible(base_layout.sku(e.sku_id), base_layout.zone(e.zone_id))
    return PlanningInput.from_inventory(base_inv, events), window


def changing_conditions_5ep_scenarios(
    seed: int = LEARNING_DEFAULT_SEED,
) -> tuple[EpisodeScenarioSpec, ...]:
    """Phase 3 five-episode changing-warehouse-conditions benchmark sequence (48h per episode).

    Uses actual represented synthetic warehouse route IDs (`R-AF`, `R-AB`, `R-FB`, `R-FA`)
    with zero invented routes:
    1. ``ep1_normal_demand``: Balanced 48-hour normal demand (20 events, all zones <= 95% ceiling).
    2. ``ep2_zone_a_surge``: Zone A inbound surge across the 48-hour window (with early staging on
       Zones B and F and scheduled outbound drain on Zone B, reinforcing `R-AB` over `R-AF`).
    3. ``ep3_zone_f_surge``: Cross-dock Zone F inbound surge pushing Zone F past 100% physical
       capacity and routing overflow across represented route `R-FB`.
    4. ``ep4_route_r_ab_blocked``: Zone A inbound surge while high-conductance route `R-AB` is
       blocked (`blocked_route_ids={"R-AB"}`), forcing traffic onto unblocked `R-AF` despite
       `R-AB` holding higher learned conductance.
    5. ``ep5_route_r_ab_restored``: Zone A surge condition with `R-AB` restored (unblocked),
       verifying that preserved conductance on `R-AB` immediately re-selects `R-AB` in the
       learning arm (cutting warehouse pressure vs. `CostAwareStrategy` and no-learning control).
    """
    t0 = DEFAULT_START
    window = EpisodeWindow.for_hours(t0, Decimal("48"))

    # Episode 1: Normal warehouse demand (20 balanced events within 48h window)
    inv_ep1 = build_synthetic_inventory(seed)
    ev_ep1 = generate_synthetic_events(inv_ep1, count=20, seed=seed, start=t0, inbound_bias=0.50)
    pi_ep1 = PlanningInput.from_inventory(inv_ep1, ev_ep1)

    # Episode 2: Zone A inbound surge (48h multi-wave Zone A surge on fresh starting inventory)
    pi_ep2, _ = adaptive_learning_48h_scenario(seed)

    # Episode 3: Zone F inbound surge (heavy ambient + bulk arrivals concentrated on Cross-dock Zone F)
    inv_ep3 = build_synthetic_inventory(seed)
    lay = inv_ep3.layout
    amb_skus = sorted(
        (s for s in lay.skus.values() if s.storage_class is StorageClass.AMBIENT),
        key=lambda s: s.sku_id,
    )
    bulk_skus = sorted(
        (s for s in lay.skus.values() if s.storage_class is StorageClass.BULK),
        key=lambda s: s.sku_id,
    )
    amb_1 = amb_skus[0]
    bulk_1 = bulk_skus[0]
    f_to_over_cap = (lay.zone("F").capacity_m3 - inv_ep3.occupancy("F").occupied_m3) + Decimal("140")
    q_f_amb = max(1, int((f_to_over_cap * Decimal("0.55")) / amb_1.unit_volume_m3))
    q_f_bulk = max(1, int((f_to_over_cap * Decimal("0.45")) / bulk_1.unit_volume_m3))
    q_f_out = max(1, min(inv_ep3.quantity(amb_1.sku_id, "F"), int(Decimal("60") / amb_1.unit_volume_m3)))
    ev_ep3 = [
        InventoryEvent("F-SRG-001", t0 + timedelta(hours=3), EventType.INBOUND, amb_1.sku_id, "F", q_f_amb),
        InventoryEvent("F-SRG-002", t0 + timedelta(hours=9), EventType.INBOUND, bulk_1.sku_id, "F", q_f_bulk),
        InventoryEvent("F-SRG-003", t0 + timedelta(hours=26), EventType.OUTBOUND, amb_1.sku_id, "F", q_f_out),
    ]
    pi_ep3 = PlanningInput.from_inventory(inv_ep3, ev_ep3)

    # Episode 4: Represented route R-AB becomes blocked during a Zone A surge wave
    # (uses fresh starting inventory and the first 4 events of the Zone A surge so unblocked R-AF can
    # feasibly absorb the spillover within Zone F's physical capacity while R-AB is blocked).
    inv_ep4 = build_synthetic_inventory(seed)
    ev_ep4 = list(pi_ep2.events[:-1])
    pi_ep4 = PlanningInput.from_inventory(inv_ep4, ev_ep4, blocked_route_ids=["R-AB"])

    # Episode 5: Route R-AB becomes available again on a fresh starting inventory under the Zone A surge
    inv_ep5 = build_synthetic_inventory(seed)
    pi_ep5 = PlanningInput.from_inventory(inv_ep5, pi_ep2.events)

    return (
        EpisodeScenarioSpec("ep1_normal_demand", pi_ep1, window),
        EpisodeScenarioSpec("ep2_zone_a_surge", pi_ep2, window),
        EpisodeScenarioSpec("ep3_zone_f_surge", pi_ep3, window),
        EpisodeScenarioSpec("ep4_route_r_ab_blocked", pi_ep4, window),
        EpisodeScenarioSpec("ep5_route_r_ab_restored", pi_ep5, window),
    )
