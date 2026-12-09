from __future__ import annotations

from decimal import Decimal

from mycospace import EventType, is_storage_compatible, project
from mycospace.cli import main
from mycospace.synthetic import (
    build_synthetic_inventory,
    build_synthetic_layout,
    generate_synthetic_events,
)


def _fingerprint(seed: int, n: int = 60):
    inv = build_synthetic_inventory(seed)
    events = generate_synthetic_events(inv, n, seed)
    result = project(inv, events)
    return (
        inv.records(),
        events,
        {z: (p.initial_m3, p.peak_m3, p.peak.event_id, p.final_m3) for z, p in result.zones.items()},
        [a.describe() for a in result.alerts],
    )


class TestSyntheticWarehouse:
    def test_six_zones(self):
        layout = build_synthetic_layout()
        assert sorted(layout.zones) == ["A", "B", "C", "D", "E", "F"]
        assert len(layout.routes) == 12
        assert all(isinstance(s.unit_volume_m3, Decimal) for s in layout.skus.values())

    def test_every_storage_class_has_a_zone(self):
        layout = build_synthetic_layout()
        for sku in layout.skus.values():
            assert any(is_storage_compatible(sku, z) for z in layout.zones.values())

    def test_opening_stock_valid_and_within_capacity(self):
        inv = build_synthetic_inventory()
        for occ in inv.occupancy_report():
            assert Decimal("0") < occ.occupied_m3 <= occ.capacity_m3 * Decimal("0.70")

    def test_deterministic_same_seed(self):
        assert _fingerprint(7) == _fingerprint(7)

    def test_different_seed_differs(self):
        assert _fingerprint(7) != _fingerprint(8)

    def test_generated_events_are_valid_and_unique(self):
        inv = build_synthetic_inventory(3)
        events = generate_synthetic_events(inv, 200, 3)
        assert len({e.event_id for e in events}) == 200
        assert [e.timestamp for e in events] == sorted(e.timestamp for e in events)
        assert {e.event_type for e in events} == {EventType.INBOUND, EventType.OUTBOUND}
        project(inv, events)  # raises if any event is invalid (e.g. negative stock)

    def test_overflow_reachable(self):
        # Heavy inbound stream must eventually overflow at least one zone.
        inv = build_synthetic_inventory(42)
        events = generate_synthetic_events(inv, 150, 42, inbound_bias=0.9)
        result = project(inv, events)
        assert result.overflow_zones
        for zone_id in result.overflow_zones:
            assert result.zones[zone_id].first_overflow is not None

    def test_generator_does_not_mutate_inventory(self):
        inv = build_synthetic_inventory(5)
        before = inv.records()
        generate_synthetic_events(inv, 50, 5)
        assert inv.records() == before


class TestCli:
    def test_acceptance_output(self, capsys):
        assert main(["acceptance"]) == 0
        out = capsys.readouterr().out
        assert "final 103 m³" in out
        assert "peak 106 m³ after IN-001" in out
        assert "OVERFLOW" in out
        assert "unchanged by forecast: True" in out

    def test_synthetic_output_is_deterministic(self, capsys):
        main(["synthetic", "--seed", "11", "--events", "20"])
        first = capsys.readouterr().out
        main(["synthetic", "--seed", "11", "--events", "20"])
        assert capsys.readouterr().out == first
