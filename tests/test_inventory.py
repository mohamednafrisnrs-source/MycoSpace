from __future__ import annotations

from decimal import Decimal

import pytest

from mycospace import (
    CapacityExceededError,
    ChronologyError,
    DuplicateEventError,
    Inventory,
    InventoryRecord,
    NegativeStockError,
    StorageIncompatibilityError,
    ValidationError,
    occupancy_by_zone,
)

from conftest import inbound, outbound


class TestOccupancy:
    def test_decimal_exact(self, layout):
        inv = Inventory(layout, [InventoryRecord("TOTE", "A", 3), InventoryRecord("MILK", "C", 3)])
        assert inv.occupancy("A").occupied_m3 == Decimal("0.75")
        # 3 * 0.1 is exactly 0.3 with Decimal (float would give 0.30000000000000004)
        assert inv.occupancy("C").occupied_m3 == Decimal("0.3")

    def test_metrics(self, inventory):
        occ = inventory.occupancy("A")
        assert occ.occupied_m3 == Decimal("90")
        assert occ.free_m3 == Decimal("10")
        assert occ.utilization == Decimal("0.9000")
        assert not occ.is_warning and not occ.is_overflow
        assert occ.overflow_m3 == 0

    def test_all_zones_reported_including_empty(self, layout):
        inv = Inventory(layout)
        assert occupancy_by_zone(layout, inv.quantities()) == {"A": 0, "C": 0}

    def test_shelves_sum_into_zone(self, layout):
        inv = Inventory(layout, [
            InventoryRecord("BOX", "A", 10, shelf_id="A-01"),
            InventoryRecord("BOX", "A", 5, shelf_id="A-02"),
            InventoryRecord("BOX", "A", 1),
        ])
        assert inv.occupancy("A").occupied_m3 == Decimal("16")
        assert inv.quantity("BOX", "A", "A-01") == 10
        assert inv.quantity("BOX", "A") == 1

    def test_shelved_and_unshelved_no_double_counting(self, layout):
        inv = Inventory(layout, [
            InventoryRecord("BOX", "A", 10, shelf_id="A-01"),
            InventoryRecord("BOX", "A", 7),
            InventoryRecord("TOTE", "A", 4, shelf_id="A-01"),
            InventoryRecord("TOTE", "A", 8),
        ])
        # BOX: (10 + 7) * 1.0 = 17.0; TOTE: (4 + 8) * 0.25 = 3.0 -> 20.0 total
        assert inv.occupancy("A").occupied_m3 == Decimal("20.00")
        assert occupancy_by_zone(layout, inv.quantities())["A"] == Decimal("20.00")
        inv.apply_events([
            inbound("S1", 0, "BOX", "A", 3, shelf="A-01"),
            outbound("S2", 5, "BOX", "A", 2),
        ])
        # BOX: (13 + 5) * 1.0 = 18.0; TOTE: 3.0 -> 21.0 total
        assert inv.occupancy("A").occupied_m3 == Decimal("21.00")
        assert occupancy_by_zone(layout, inv.quantities())["A"] == Decimal("21.00")


class TestOpeningRecords:
    def test_incompatible_rejected(self, layout):
        with pytest.raises(StorageIncompatibilityError):
            Inventory(layout, [InventoryRecord("MILK", "A", 1)])

    def test_duplicate_record_rejected(self, layout):
        with pytest.raises(ValidationError):
            Inventory(layout, [InventoryRecord("BOX", "A", 1), InventoryRecord("BOX", "A", 2)])

    def test_over_capacity_rejected(self, layout):
        with pytest.raises(CapacityExceededError):
            Inventory(layout, [InventoryRecord("BOX", "A", 101)])


class TestApplyEvents:
    def test_inbound_outbound(self, inventory):
        inventory.apply_events([inbound("E1", 0, "BOX", "A", 5), outbound("E2", 10, "BOX", "A", 20)])
        assert inventory.quantity("BOX", "A") == 75
        assert inventory.occupancy("A").occupied_m3 == Decimal("75")
        assert [e.event_id for e in inventory.history] == ["E1", "E2"]

    def test_applied_in_chronological_order(self, inventory):
        # Outbound of 95 is only valid if the earlier inbound is applied first.
        inventory.apply_events([outbound("E2", 10, "BOX", "A", 95), inbound("E1", 0, "BOX", "A", 10)])
        assert inventory.quantity("BOX", "A") == 5

    def test_zero_stock_removes_key(self, inventory):
        inventory.apply_event(outbound("E1", 0, "BOX", "A", 90))
        assert inventory.quantity("BOX", "A") == 0
        assert all(r.sku_id != "BOX" for r in inventory.records())

    def test_negative_stock_prevented(self, inventory):
        with pytest.raises(NegativeStockError):
            inventory.apply_event(outbound("E1", 0, "BOX", "A", 91))
        assert inventory.quantity("BOX", "A") == 90

    def test_outbound_shelf_is_exact(self, layout):
        inv = Inventory(layout, [InventoryRecord("BOX", "A", 10, shelf_id="A-01")])
        with pytest.raises(NegativeStockError):
            inv.apply_event(outbound("E1", 0, "BOX", "A", 1))  # unshelved bucket is empty
        inv.apply_event(outbound("E2", 0, "BOX", "A", 4, shelf="A-01"))
        assert inv.quantity("BOX", "A", "A-01") == 6

    def test_duplicate_in_batch(self, inventory):
        with pytest.raises(DuplicateEventError):
            inventory.apply_events([inbound("E1", 0, "BOX", "A", 1), inbound("E1", 5, "BOX", "A", 1)])
        assert inventory.quantity("BOX", "A") == 90

    def test_duplicate_across_batches(self, inventory):
        inventory.apply_event(inbound("E1", 0, "BOX", "A", 1))
        with pytest.raises(DuplicateEventError):
            inventory.apply_event(inbound("E1", 0, "BOX", "A", 1))
        assert inventory.quantity("BOX", "A") == 91

    def test_chronology_enforced(self, inventory):
        inventory.apply_event(inbound("E1", 60, "BOX", "A", 1))
        with pytest.raises(ChronologyError):
            inventory.apply_event(inbound("E0", 30, "BOX", "A", 1))
        inventory.apply_event(inbound("E2", 60, "BOX", "A", 1))  # same instant is allowed

    def test_incompatible_event(self, inventory):
        with pytest.raises(StorageIncompatibilityError):
            inventory.apply_event(inbound("E1", 0, "MILK", "A", 1))

    def test_capacity_enforced_on_actual(self, inventory):
        with pytest.raises(CapacityExceededError):
            inventory.apply_event(inbound("E1", 0, "BOX", "A", 11))
        inventory.apply_event(inbound("E2", 0, "BOX", "A", 10))  # exactly full is fine
        assert inventory.occupancy("A").occupied_m3 == Decimal("100")

    def test_capacity_checked_mid_batch(self, inventory):
        # Final would be 95, but the intermediate 106 is physically impossible.
        with pytest.raises(CapacityExceededError):
            inventory.apply_events([inbound("E1", 0, "BOX", "A", 16), outbound("E2", 5, "BOX", "A", 11)])

    def test_batch_is_atomic(self, inventory):
        snapshot_before = inventory.records()
        with pytest.raises(NegativeStockError):
            inventory.apply_events([inbound("E1", 0, "BOX", "A", 5), outbound("E2", 5, "BOX", "A", 999)])
        assert inventory.records() == snapshot_before
        assert inventory.applied_event_ids == frozenset()
        assert inventory.last_event_at is None
        inventory.apply_event(inbound("E1", 0, "BOX", "A", 5))  # E1 was not consumed

    def test_quantities_view_is_read_only(self, inventory):
        with pytest.raises(TypeError):
            inventory.quantities()[next(iter(inventory.quantities()))] = 0  # type: ignore[index]
