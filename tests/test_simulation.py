from __future__ import annotations

from decimal import Decimal

import pytest

from mycospace import (
    AlertLevel,
    ChronologyError,
    DuplicateEventError,
    Inventory,
    InventoryRecord,
    NegativeStockError,
    StorageIncompatibilityError,
    project,
)
from mycospace.scenarios import acceptance_scenario

from conftest import inbound, outbound


class TestAcceptance:
    """Zone A 100 m³, 90 occupied, +16 in, −3 out → final 103, peak 106, overflow."""

    def test_final_peak_and_overflow(self):
        inventory, events = acceptance_scenario()
        result = project(inventory, events)
        a = result.zones["A"]

        assert a.initial_m3 == Decimal("90")
        assert a.final_m3 == Decimal("103")
        assert a.peak_m3 == Decimal("106")
        assert a.peak.event_id == "IN-001"
        assert a.peak_exceeds_final
        assert a.overflow_detected and a.final_overflow
        assert a.peak_overflow_m3 == Decimal("6")
        assert a.first_overflow is not None
        assert a.first_overflow.event_id == "IN-001"
        assert a.first_overflow.excess_m3 == Decimal("6")
        assert result.overflow_zones == ("A",)

    def test_events_sorted_chronologically(self):
        inventory, events = acceptance_scenario()  # supplied OUT before IN
        result = project(inventory, events)
        assert [e.event_id for e in result.events] == ["IN-001", "OUT-001"]
        assert [p.occupied_m3 for p in result.zones["A"].timeline] == [90, 106, 103]

    def test_alerts(self):
        inventory, events = acceptance_scenario()
        alerts = project(inventory, events).alerts
        assert [(a.level, a.event_id) for a in alerts] == [
            (AlertLevel.OVERFLOW, "IN-001"),  # 90% is below default 95% threshold; jumps to 106%
        ]

    def test_forecast_does_not_touch_actual_inventory(self):
        inventory, events = acceptance_scenario()
        project(inventory, events)
        assert inventory.quantity("BOX-1M3", "A") == 90
        assert inventory.occupancy("A").occupied_m3 == Decimal("90")
        assert inventory.applied_event_ids == frozenset()


class TestPeakDetection:
    def test_transient_overflow_detected_even_if_final_ok(self, inventory):
        result = project(inventory, [inbound("E1", 0, "BOX", "A", 15), outbound("E2", 30, "BOX", "A", 20)])
        a = result.zones["A"]
        assert a.final_m3 == Decimal("85")
        assert not a.final_overflow
        assert a.overflow_detected
        assert a.peak_m3 == Decimal("105") and a.peak.event_id == "E1"

    def test_peak_tie_resolves_to_earliest(self, inventory):
        result = project(inventory, [
            inbound("E1", 0, "BOX", "A", 5), outbound("E2", 10, "BOX", "A", 5),
            inbound("E3", 20, "BOX", "A", 5),
        ])
        assert result.zones["A"].peak.event_id == "E1"

    def test_peak_at_start_when_only_outbound(self, inventory):
        a = project(inventory, [outbound("E1", 0, "BOX", "A", 10)]).zones["A"]
        assert a.peak.event_id is None and a.peak_m3 == Decimal("90")

    def test_exactly_full_is_not_overflow(self, inventory):
        a = project(inventory, [inbound("E1", 0, "BOX", "A", 10)]).zones["A"]
        assert a.peak_m3 == a.capacity_m3
        assert not a.overflow_detected
        assert [x.level for x in a.alerts] == [AlertLevel.WARNING]

    def test_untouched_zone_has_single_point(self, inventory):
        c = project(inventory, [inbound("E1", 0, "BOX", "A", 1)]).zones["C"]
        assert len(c.timeline) == 1 and c.final_m3 == Decimal("10.0")


class TestWarnings:
    def test_warning_on_threshold_crossing(self, layout):
        inv = Inventory(layout, [InventoryRecord("BOX", "A", 50)])
        result = project(inv, [
            inbound("E1", 0, "BOX", "A", 44),   # 94 -> normal
            inbound("E2", 10, "BOX", "A", 1),   # 95 -> warning (>= threshold)
            inbound("E3", 20, "BOX", "A", 1),   # 96 -> still warning, no new alert
        ])
        alerts = result.zones["A"].alerts
        assert [(a.level, a.event_id) for a in alerts] == [(AlertLevel.WARNING, "E2")]

    def test_rewarn_after_recovery(self, layout):
        inv = Inventory(layout, [InventoryRecord("BOX", "A", 96)])
        result = project(inv, [
            outbound("E1", 0, "BOX", "A", 20),  # 76 normal
            inbound("E2", 10, "BOX", "A", 20),  # 96 warning again
        ])
        assert [(a.level, a.event_id) for a in result.zones["A"].alerts] == [
            (AlertLevel.WARNING, None), (AlertLevel.WARNING, "E2"),
        ]

    def test_per_zone_threshold(self, inventory):
        # Zone C: 50 m³, threshold 0.80 -> 40 m³. Starts at 10 m³ (100 x 0.1).
        result = project(inventory, [inbound("E1", 0, "MILK", "C", 300)])
        c = result.zones["C"]
        assert c.final_m3 == Decimal("40.0")
        assert [a.level for a in c.alerts] == [AlertLevel.WARNING]

    def test_alert_ordering_across_zones(self, layout):
        inv = Inventory(layout, [InventoryRecord("BOX", "A", 96), InventoryRecord("MILK", "C", 100)])
        result = project(inv, [
            inbound("E2", 10, "BOX", "A", 14), inbound("E1", 0, "MILK", "C", 450),
        ])
        assert [(a.zone_id, a.event_id) for a in result.alerts] == [
            ("A", None), ("C", "E1"), ("A", "E2"),
        ]


class TestProjectionValidation:
    def test_negative_stock(self, inventory):
        with pytest.raises(NegativeStockError):
            project(inventory, [outbound("E1", 0, "BOX", "A", 50), outbound("E2", 1, "BOX", "A", 50)])

    def test_duplicate_in_batch(self, inventory):
        with pytest.raises(DuplicateEventError):
            project(inventory, [inbound("E1", 0, "BOX", "A", 1), outbound("E1", 1, "BOX", "A", 1)])

    def test_duplicate_of_committed_event(self, inventory):
        inventory.apply_event(inbound("E1", 0, "BOX", "A", 1))
        with pytest.raises(DuplicateEventError):
            project(inventory, [inbound("E1", 5, "BOX", "A", 1)])

    def test_cannot_forecast_before_last_commit(self, inventory):
        inventory.apply_event(inbound("E1", 60, "BOX", "A", 1))
        with pytest.raises(ChronologyError):
            project(inventory, [inbound("E2", 0, "BOX", "A", 1)])

    def test_incompatible(self, inventory):
        with pytest.raises(StorageIncompatibilityError):
            project(inventory, [inbound("E1", 0, "BOX", "C", 1)])

    def test_projection_from_snapshot_is_stable(self, inventory):
        snap = inventory.snapshot()
        inventory.apply_event(inbound("E1", 0, "BOX", "A", 5))
        result = project(snap, [inbound("E2", 0, "BOX", "A", 1)])
        assert result.zones["A"].final_m3 == Decimal("91")
        assert inventory.quantity("BOX", "A") == 95

    def test_projected_quantities_are_separate(self, inventory):
        result = project(inventory, [inbound("E1", 0, "BOX", "A", 5)])
        assert sum(result.projected_quantities.values()) == 195
        assert inventory.quantity("BOX", "A") == 90
