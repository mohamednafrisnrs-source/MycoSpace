"""Phase 3, Task 1 tests: Adaptive Network Foundation."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import pytest

from mycospace import (
    DEFAULT_DECAY_RATE,
    DEFAULT_INITIAL_CONDUCTANCE,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MAX_CONDUCTANCE,
    DEFAULT_MIN_CONDUCTANCE,
    SKU,
    AdaptiveNetwork,
    BlockedRouteError,
    CandidatePlan,
    ConductanceConfig,
    DirectPutawayAction,
    EventType,
    Inventory,
    InventoryEvent,
    InventoryRecord,
    PlanStatus,
    PlanningInput,
    Route,
    RouteUsageSample,
    StorageClass,
    UnknownReferenceError,
    ValidationError,
    WarehouseLayout,
    Zone,
    aggregate_route_feedback,
    clamp_conductance,
    compute_effective_distance,
    evaluate_plan,
    update_conductance_value,
)
from mycospace.synthetic import build_synthetic_inventory


def _directed_layout() -> WarehouseLayout:
    return WarehouseLayout.build(
        zones=[
            Zone("A", "Zone A", Decimal("100"), frozenset({StorageClass.AMBIENT})),
            Zone("B", "Zone B", Decimal("100"), frozenset({StorageClass.AMBIENT})),
            Zone("C", "Zone C", Decimal("100"), frozenset({StorageClass.AMBIENT})),
        ],
        skus=[SKU("BOX", "Standard Box", Decimal("1"), StorageClass.AMBIENT)],
        routes=[
            Route("R-AB", "A", "B", Decimal("100")),
            Route("R-BA", "B", "A", Decimal("80")),
            Route("R-AC-SHORT", "A", "C", Decimal("60")),
            Route("R-AC-LONG", "A", "C", Decimal("90")),
        ],
    )


class TestConductanceDefaultsAndValidation:
    def test_exact_specification_defaults(self):
        cfg = ConductanceConfig()
        assert DEFAULT_INITIAL_CONDUCTANCE == Decimal("1.0")
        assert DEFAULT_MIN_CONDUCTANCE == Decimal("0.25")
        assert DEFAULT_MAX_CONDUCTANCE == Decimal("4.0")
        assert DEFAULT_LEARNING_RATE == Decimal("0.20")
        assert DEFAULT_DECAY_RATE == Decimal("0.10")

        assert cfg.initial_conductance == Decimal("1.0")
        assert cfg.min_conductance == Decimal("0.25")
        assert cfg.max_conductance == Decimal("4.0")
        assert cfg.learning_rate == Decimal("0.20")
        assert cfg.decay_rate == Decimal("0.10")

    def test_custom_configuration_accepted(self):
        cfg = ConductanceConfig(
            initial_conductance="1.5",
            min_conductance="0.50",
            max_conductance="3.0",
            learning_rate="0.35",
            decay_rate="0.05",
        )
        assert cfg.initial_conductance == Decimal("1.5")
        assert cfg.min_conductance == Decimal("0.50")
        assert cfg.max_conductance == Decimal("3.0")
        assert cfg.learning_rate == Decimal("0.35")
        assert cfg.decay_rate == Decimal("0.05")

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"min_conductance": "0"},
            {"min_conductance": "-0.5"},
            {"min_conductance": "2.0", "max_conductance": "1.0", "initial_conductance": "1.5"},
            {"initial_conductance": "0.10"},  # below default min 0.25
            {"initial_conductance": "5.00"},  # above default max 4.0
            {"learning_rate": "-0.01"},
            {"decay_rate": "-0.1"},
            {"decay_rate": "1.01"},
        ],
    )
    def test_invalid_config_values_rejected(self, kwargs):
        with pytest.raises(ValidationError):
            ConductanceConfig(**kwargs)

    @pytest.mark.parametrize(
        "bad_val",
        [1.0, True, False, "NaN", "Infinity"],
    )
    def test_float_bool_and_non_finite_rejected(self, bad_val):
        with pytest.raises((TypeError, ValueError, ValidationError)):
            ConductanceConfig(initial_conductance=bad_val)  # type: ignore[arg-type]

    def test_invalid_route_usage_samples_rejected(self):
        with pytest.raises(ValidationError):
            RouteUsageSample("", Decimal("10"), Decimal("1.0"))
        with pytest.raises(ValidationError):
            RouteUsageSample("R-AB", Decimal("0"), Decimal("1.0"))
        with pytest.raises(ValidationError):
            RouteUsageSample("R-AB", Decimal("-5"), Decimal("1.0"))
        with pytest.raises(TypeError):
            RouteUsageSample("R-AB", 2.5, Decimal("1.0"))  # type: ignore[arg-type]


class TestMathematicalOperationsAndBounds:
    def test_effective_distance_formula(self):
        # effective_distance = physical_distance / conductance
        assert compute_effective_distance("100", "1.0") == Decimal("100.000000")
        assert compute_effective_distance("100", "2.0") == Decimal("50.000000")
        assert compute_effective_distance("100", "4.0") == Decimal("25.000000")
        assert compute_effective_distance("100", "0.25") == Decimal("400.000000")

    def test_effective_distance_rejects_non_positive_inputs(self):
        with pytest.raises(ValidationError):
            compute_effective_distance("0", "1.0")
        with pytest.raises(ValidationError):
            compute_effective_distance("-10", "1.0")
        with pytest.raises(ValidationError):
            compute_effective_distance("10", "0")
        with pytest.raises(ValidationError):
            compute_effective_distance("10", "-0.5")

    def test_reinforcement_and_decay_step_math(self):
        cfg = ConductanceConfig()  # C0=1.0, min=0.25, max=4.0, lr=0.20, decay=0.10
        # 1. C0=1, current=1, reward=0 (or None) gives 1
        assert update_conductance_value("1.0", cfg, reward="0") == Decimal("1.000000")
        assert update_conductance_value("1.0", cfg, reward=None) == Decimal("1.000000")

        # 2. C0=1, current=2, reward=0 gives 1 + 0.9*(2 - 1) = 1.9
        assert update_conductance_value("2.0", cfg, reward="0") == Decimal("1.900000")
        assert update_conductance_value("2.0", cfg, reward=None) == Decimal("1.900000")

        # 3. C0=1, current=0.5, reward=0 gives 1 + 0.9*(0.5 - 1) = 0.55
        assert update_conductance_value("0.5", cfg, reward="0") == Decimal("0.550000")
        assert update_conductance_value("0.5", cfg, reward=None) == Decimal("0.550000")

        # 4. C0=1, current=1, reward=0.5, lr=0.2, decay=0.1 gives 1 + 0 + 0.1 = 1.1
        assert update_conductance_value("1.0", cfg, reward="0.5") == Decimal("1.100000")

        # Additional positive & negative reward checks
        # C0=1, current=1, reward=2.5 -> 1.0 + 0 + 0.20 * 2.5 = 1.50
        assert update_conductance_value("1.0", cfg, reward="2.5") == Decimal("1.500000")
        # C0=1, current=1, reward=-1.5 -> 1.0 + 0 + 0.20 * (-1.5) = 0.70
        assert update_conductance_value("1.0", cfg, reward="-1.5") == Decimal("0.700000")

    def test_custom_initial_conductance_equation(self):
        # 5. Custom initial conductance C0=1.5
        cfg = ConductanceConfig(
            initial_conductance="1.5",
            min_conductance="0.25",
            max_conductance="4.0",
            learning_rate="0.20",
            decay_rate="0.10",
        )
        # At baseline C_current=C0=1.5, reward=0 stays at 1.5
        assert update_conductance_value("1.5", cfg, reward="0") == Decimal("1.500000")
        # Above baseline C_current=2.5, reward=0 relaxes toward 1.5: 1.5 + 0.9*(2.5 - 1.5) = 2.4
        assert update_conductance_value("2.5", cfg, reward="0") == Decimal("2.400000")
        # Below baseline C_current=0.5, reward=0 relaxes upward toward 1.5: 1.5 + 0.9*(0.5 - 1.5) = 0.6
        assert update_conductance_value("0.5", cfg, reward="0") == Decimal("0.600000")
        # With reward=1.0 from C_current=2.5: 2.4 + 0.20*1.0 = 2.6
        assert update_conductance_value("2.5", cfg, reward="1.0") == Decimal("2.600000")

        # Verify through AdaptiveNetwork episode updates as well
        net = AdaptiveNetwork(_directed_layout(), cfg)
        assert net.conductance("R-AB") == Decimal("1.5")
        res = net.apply_episode_update([RouteUsageSample("R-AB", Decimal("10"), Decimal("1.0"))])
        # R-AB used: 1.5 + 0.9*(1.5 - 1.5) + 0.2*1.0 = 1.7; R-BA unused (reward=0): stays at 1.5
        assert res.new_snapshot.conductance("R-AB") == Decimal("1.700000")
        assert res.new_snapshot.conductance("R-BA") == Decimal("1.500000")

    def test_lower_and_upper_bounds_clamped_strictly(self):
        cfg = ConductanceConfig()  # [0.25, 4.0]
        assert clamp_conductance(Decimal("0.01"), cfg.min_conductance, cfg.max_conductance) == Decimal("0.25")
        assert clamp_conductance(Decimal("9.99"), cfg.min_conductance, cfg.max_conductance) == Decimal("4.0")

        # Repeated negative reward never drops below min_conductance = 0.25
        c = Decimal("1.0")
        for _ in range(50):
            c = update_conductance_value(c, cfg, reward="-2.0")
            assert cfg.min_conductance <= c <= cfg.max_conductance
        assert c == Decimal("0.25")

        # Repeated strong reinforcement never exceeds max_conductance = 4.0
        c = Decimal("1.0")
        for _ in range(50):
            c = update_conductance_value(c, cfg, reward="5.0")
            assert cfg.min_conductance <= c <= cfg.max_conductance
        assert c == Decimal("4.0")

    def test_volume_weighted_reward_aggregation(self):
        # Route R-AB used 3 times in one episode:
        #   10 m³ @ reward 1.0 -> 10
        #   30 m³ @ reward 2.0 -> 60
        #   10 m³ @ reward 0.5 ->  5
        # Total volume = 50 m³; weighted sum = 75 -> weighted_reward = 75 / 50 = 1.500000
        samples = [
            RouteUsageSample("R-AB", Decimal("10"), Decimal("1.0")),
            RouteUsageSample("R-AB", Decimal("30"), Decimal("2.0")),
            RouteUsageSample("R-AB", Decimal("10"), Decimal("0.5")),
        ]
        agg = aggregate_route_feedback(samples)
        fb = agg["R-AB"]
        assert fb.usage_count == 3
        assert fb.total_volume_m3 == Decimal("50")
        assert fb.weighted_reward == Decimal("1.500000")

        # Verify large-volume shipment dominates small-volume shipment vs simple unweighted mean
        # Unweighted mean of (1.0, 2.0, 0.5) would be 1.166667 != 1.500000
        net = AdaptiveNetwork(_directed_layout())
        res = net.apply_episode_update(samples)
        # Next C(R-AB) = 1.0 + 0.90*(1.0 - 1.0) + 0.20 * 1.50 = 1.0 + 0.30 = 1.30
        assert res.new_snapshot.conductance("R-AB") == Decimal("1.300000")
        assert net.conductance("R-AB") == Decimal("1.300000")


class TestDirectionalityBlockedRoutesAndPhysicalDistances:
    def test_route_directionality_preserved(self):
        """Reinforcing A -> B must never reinforce reverse route B -> A."""
        net = AdaptiveNetwork(
            _directed_layout(),
            initial_conductances={"R-AB": Decimal("1.0"), "R-BA": Decimal("2.0")},
        )
        net.apply_episode_update([RouteUsageSample("R-AB", Decimal("25"), Decimal("2.0"))])

        # R-AB reinforced: 1.0 + 0.90*(1.0 - 1.0) + 0.20 * 2.0 = 1.40
        assert net.conductance("R-AB") == Decimal("1.400000")
        # R-BA unused (reward=0) -> relaxes toward C0=1.0: 1.0 + 0.90*(2.0 - 1.0) = 1.90
        assert net.conductance("R-BA") == Decimal("1.900000")

        # Effective distances reflect independent directional conductances
        assert net.effective_distance("R-AB") == compute_effective_distance("100", "1.400000")
        assert net.effective_distance("R-BA") == compute_effective_distance("80", "1.900000")

    def test_high_conductance_flips_effective_route_preference_without_changing_physical_distance(self):
        """R-AC-SHORT is 60 m physical; R-AC-LONG is 90 m physical.
        If R-AC-LONG is reinforced to conductance 3.0 (effective = 30 m) while R-AC-SHORT is at 1.0 (effective = 60 m),
        best_active_edge picks R-AC-LONG for routing, yet both routes retain their exact physical distances (60 m and 90 m).
        """
        layout = _directed_layout()
        net = AdaptiveNetwork(
            layout,
            initial_conductances={"R-AC-SHORT": Decimal("1.0"), "R-AC-LONG": Decimal("3.0")},
        )
        best = net.best_active_edge("A", "C")
        assert best is not None
        assert best.route_id == "R-AC-LONG"
        assert best.effective_distance_m == Decimal("30.000000")
        assert best.physical_distance_m == Decimal("90")
        assert net.physical_distance("R-AC-LONG") == Decimal("90")
        assert net.physical_distance("R-AC-SHORT") == Decimal("60")
        assert layout.routes["R-AC-LONG"].distance_m == Decimal("90")

        # Evaluating a plan that uses R-AC-LONG still reports physical distance = 90 m in PlanKPIs!
        t0 = datetime(2027, 1, 4, 9, 0, tzinfo=timezone.utc)
        inv = Inventory(layout, [InventoryRecord("BOX", "A", 90)])
        ev = [InventoryEvent("IN-1", t0, EventType.INBOUND, "BOX", "A", 15)]
        p_input = PlanningInput.from_inventory(inv, ev)
        plan = CandidatePlan(
            "test_phys",
            PlanStatus.FEASIBLE,
            direct_putaways=(
                DirectPutawayAction("DP-1", "IN-1", "BOX", "A", "C", 10, "R-AC-LONG", t0),
            ),
        )
        evaluation = evaluate_plan(p_input, plan)
        assert evaluation.is_valid
        assert evaluation.kpis.total_travel_distance_m == Decimal("90")
        assert evaluation.kpis.volume_distance_m4 == Decimal("900")
        # Actual inventory untouched
        assert inv.quantity("BOX", "A") == 90

    def test_blocked_routes_unusable_even_at_max_conductance(self):
        layout = _directed_layout()
        net = AdaptiveNetwork(
            layout,
            initial_conductances={"R-AC-SHORT": Decimal("4.0"), "R-AC-LONG": Decimal("0.5")},
        )
        blocked = {"R-AC-SHORT"}

        # Querying effective_distance on blocked route raises BlockedRouteError
        with pytest.raises(BlockedRouteError):
            net.effective_distance("R-AC-SHORT", blocked_route_ids=blocked)
        with pytest.raises(BlockedRouteError):
            net.snapshot().effective_distance("R-AC-SHORT", blocked_route_ids=blocked)

        # edge_view marks blocked and exposes effective_distance_m = None, while keeping physical_distance_m intact
        view = net.edge_view("R-AC-SHORT", blocked_route_ids=blocked)
        assert view.is_blocked
        assert view.effective_distance_m is None
        assert view.physical_distance_m == Decimal("60")

        # active_edges_from and best_active_edge exclude R-AC-SHORT despite max conductance 4.0
        active_ac = [e.route_id for e in net.active_edges_from("A", blocked_route_ids=blocked)]
        assert "R-AC-SHORT" not in active_ac
        best = net.best_active_edge("A", "C", blocked_route_ids=blocked)
        assert best is not None and best.route_id == "R-AC-LONG"

        # Recording usage feedback on a blocked route is rejected atomically without mutating state
        with pytest.raises(BlockedRouteError):
            net.apply_episode_update(
                [RouteUsageSample("R-AC-SHORT", Decimal("10"), Decimal("1.0"))],
                blocked_route_ids=blocked,
            )
        assert net.episode_index == 0
        assert net.conductance("R-AC-SHORT") == Decimal("4.0")

        # When omitted from usage samples, a blocked route relaxes cleanly toward C0=1.0: 1 + 0.9*(4 - 1) = 3.7
        net.apply_episode_update([], blocked_route_ids=blocked)
        assert net.episode_index == 1
        assert net.conductance("R-AC-SHORT") == Decimal("3.700000")

    def test_unknown_route_or_zone_references_rejected(self):
        net = AdaptiveNetwork(_directed_layout())
        with pytest.raises(UnknownReferenceError):
            net.conductance("R-UNKNOWN")
        with pytest.raises(UnknownReferenceError):
            net.physical_distance("R-UNKNOWN")
        with pytest.raises(UnknownReferenceError):
            net.effective_distance("R-UNKNOWN")
        with pytest.raises(UnknownReferenceError):
            net.active_edges_from("NO-SUCH-ZONE")
        with pytest.raises(UnknownReferenceError):
            net.apply_episode_update([RouteUsageSample("R-UNKNOWN", Decimal("5"), Decimal("1.0"))])
        with pytest.raises(UnknownReferenceError):
            net.apply_episode_update([], blocked_route_ids=["R-UNKNOWN"])


class TestImmutableSnapshotsExplicitUpdatesAndDeterminism:
    def test_snapshots_are_immutable_and_only_explicit_update_mutates_network(self):
        net = AdaptiveNetwork(_directed_layout())
        snap0 = net.snapshot()
        assert snap0.episode_index == 0
        assert snap0.conductance("R-AB") == Decimal("1.0")

        # Mapping proxies reject in-place mutation
        with pytest.raises(TypeError):
            snap0.conductances["R-AB"] = Decimal("3.0")  # type: ignore[index]
        with pytest.raises(TypeError):
            snap0.physical_distances_m["R-AB"] = Decimal("1")  # type: ignore[index]
        with pytest.raises(AttributeError):
            snap0.episode_index = 99  # type: ignore[misc]

        # Reading edges/snapshots never advances episode or mutates conductances
        _ = net.active_edges_from("A")
        _ = net.best_active_edge("A", "C")
        assert net.episode_index == 0
        assert net.conductance("R-AB") == Decimal("1.0")

        # Explicit post-episode update advances network while leaving snap0 untouched
        # 1.0 + 0.90*(1.0 - 1.0) + 0.20 * 1.5 = 1.30
        result = net.apply_episode_update([RouteUsageSample("R-AB", Decimal("20"), Decimal("1.5"))])
        assert snap0.episode_index == 0
        assert snap0.conductance("R-AB") == Decimal("1.0")
        assert result.previous_snapshot == snap0
        assert result.new_snapshot.episode_index == 1
        assert result.new_snapshot.conductance("R-AB") == Decimal("1.300000")
        assert net.episode_index == 1

    def test_inventory_never_mutated_by_network_lifecycle(self):
        inv = build_synthetic_inventory(42)
        before_records = inv.records()
        before_ids = inv.applied_event_ids

        net = AdaptiveNetwork(inv.layout)
        first_route = sorted(inv.layout.routes)[0]
        net.apply_episode_update([RouteUsageSample(first_route, Decimal("50"), Decimal("1.25"))])
        net.apply_episode_update([])

        assert inv.records() == before_records
        assert inv.applied_event_ids == before_ids

    def test_deterministic_across_sample_and_route_ordering(self):
        zones = [
            Zone("A", "Zone A", Decimal("100"), frozenset({StorageClass.AMBIENT})),
            Zone("B", "Zone B", Decimal("100"), frozenset({StorageClass.AMBIENT})),
            Zone("C", "Zone C", Decimal("100"), frozenset({StorageClass.AMBIENT})),
        ]
        routes_a = [
            Route("R-AB", "A", "B", Decimal("50")),
            Route("R-BA", "B", "A", Decimal("50")),
            Route("R-BC", "B", "C", Decimal("50")),
        ]
        routes_b = list(reversed(routes_a))
        skus = [SKU("BOX", "Box", Decimal("1"), StorageClass.AMBIENT)]

        net1 = AdaptiveNetwork(WarehouseLayout.build(zones, skus, routes_a))
        net2 = AdaptiveNetwork(WarehouseLayout.build(list(reversed(zones)), skus, routes_b))

        episode_samples = [
            RouteUsageSample("R-AB", Decimal("12.5"), Decimal("1.2")),
            RouteUsageSample("R-BC", Decimal("40.0"), Decimal("0.8")),
            RouteUsageSample("R-AB", Decimal("37.5"), Decimal("1.8")),
            RouteUsageSample("R-BC", Decimal("10.0"), Decimal("1.6")),
        ]

        res1 = net1.apply_episode_update(episode_samples)
        res2 = net2.apply_episode_update(list(reversed(episode_samples)))

        assert res1.feedback_by_route == res2.feedback_by_route
        assert res1.new_snapshot == res2.new_snapshot
        assert list(res1.new_snapshot.conductances.items()) == list(res2.new_snapshot.conductances.items())
        assert net1.active_edges_from("A") == net2.active_edges_from("A")
