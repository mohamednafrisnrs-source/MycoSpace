"""Phase 2 tests for planning models, evaluator, conventional baseline strategies, and scenarios."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from mycospace import (
    DEFAULT_WARNING_THRESHOLD,
    SKU,
    CandidatePlan,
    CostAwareStrategy,
    DirectPutawayAction,
    EventType,
    GreedyStrategy,
    Inventory,
    InventoryEvent,
    InventoryRecord,
    PlanStatus,
    PlanningInput,
    PlanningStrategy,
    RelocationAction,
    Route,
    StaticBaselineStrategy,
    StorageClass,
    UnknownReferenceError,
    ValidationError,
    WarehouseLayout,
    Zone,
    compare_strategies,
    default_baseline_strategies,
    evaluate_plan,
)
from mycospace.cli import main
from mycospace.planning import expected_sku_totals
from mycospace.scenarios import inbound_surge_scenario, normal_baseline_scenario

T0 = datetime(2027, 1, 4, 8, 0, tzinfo=timezone.utc)


def _ts(minutes: int) -> datetime:
    return T0 + timedelta(minutes=minutes)


def _three_zone_layout() -> WarehouseLayout:
    """Multi-zone test layout:
    - Zone A: 100 m³, AMBIENT + HAZMAT (warning threshold 95% = 95 m³)
    - Zone B: 100 m³, AMBIENT (near buffer: R-AB = 15 m, plenty or tight room)
    - Zone D: 100 m³, AMBIENT (far large buffer: R-AD = 120 m)
    - Zone C: 100 m³, CHILLED (incompatible with AMBIENT/HAZMAT: R-AC = 10 m)
    """
    return WarehouseLayout.build(
        zones=[
            Zone("A", "Primary Mixed", Decimal("100"), frozenset({StorageClass.AMBIENT, StorageClass.HAZMAT})),
            Zone("B", "Near Ambient", Decimal("100"), frozenset({StorageClass.AMBIENT})),
            Zone("D", "Far Ambient", Decimal("100"), frozenset({StorageClass.AMBIENT})),
            Zone("C", "Chilled Only", Decimal("100"), frozenset({StorageClass.CHILLED})),
        ],
        skus=[
            SKU("AMB-1", "Ambient 1m3", Decimal("1"), StorageClass.AMBIENT),
            SKU("AMB-2", "Ambient 2m3", Decimal("2"), StorageClass.AMBIENT),
            SKU("HAZ-1", "Hazmat 1m3", Decimal("1"), StorageClass.HAZMAT),
            SKU("CHI-1", "Chilled 1m3", Decimal("1"), StorageClass.CHILLED),
        ],
        routes=[
            Route("R-AB", "A", "B", Decimal("15")),
            Route("R-AD", "A", "D", Decimal("120")),
            Route("R-AC", "A", "C", Decimal("10")),
            Route("R-BD", "B", "D", Decimal("30")),
        ],
    )


def _assert_inventory_conserved(planning_input: PlanningInput, evaluation) -> None:
    assert evaluation.projection is not None
    expected = expected_sku_totals(planning_input)
    actual: dict[str, int] = {}
    for key, qty in evaluation.projection.projected_quantities.items():
        actual[key.sku_id] = actual.get(key.sku_id, 0) + qty
    actual = {k: v for k, v in sorted(actual.items()) if v != 0}
    assert actual == expected


class TestThresholdAndPhase3Extensibility:
    def test_default_threshold_is_95_percent(self):
        assert DEFAULT_WARNING_THRESHOLD == Decimal("0.95")
        z_default = Zone("Z1", "Default", Decimal("200"), frozenset({StorageClass.AMBIENT}))
        z_custom = Zone(
            "Z2", "Custom", Decimal("200"), frozenset({StorageClass.AMBIENT}),
            warning_threshold=Decimal("0.80"),
        )
        assert z_default.warning_level_m3 == Decimal("190.00")
        assert z_custom.warning_level_m3 == Decimal("160.00")

    def test_strategy_protocol_open_for_phase3(self):
        for strat in default_baseline_strategies():
            assert isinstance(strat, PlanningStrategy)

        class DummyPhase3FungalStub:
            @property
            def name(self) -> str:
                return "mycelial_stub"

            def build_plan(self, planning_input: PlanningInput) -> CandidatePlan:
                return CandidatePlan(self.name, PlanStatus.NO_MOVE)

        stub = DummyPhase3FungalStub()
        assert isinstance(stub, PlanningStrategy)
        p_input = normal_baseline_scenario()
        results = compare_strategies(p_input, [*default_baseline_strategies(), stub])
        assert [r.plan.strategy_name for r in results] == [
            "static", "greedy", "cost_aware", "mycelial_stub"
        ]


class TestActionAndInputValidation:
    def test_action_models_validate_fields(self):
        with pytest.raises(ValidationError):
            DirectPutawayAction("A1", "E1", "AMB-1", "A", "A", 5, "R-AB", _ts(0))
        with pytest.raises(ValidationError):
            RelocationAction("R1", _ts(0), "AMB-1", "A", "A", 5, "R-AB")
        with pytest.raises(ValidationError):
            RelocationAction("R1", datetime(2027, 1, 4, 8, 0), "AMB-1", "A", "B", 5, "R-AB")

    def test_unknown_blocked_route_rejected(self):
        layout = _three_zone_layout()
        inv = Inventory(layout, [InventoryRecord("AMB-1", "A", 10)])
        with pytest.raises(UnknownReferenceError):
            PlanningInput.from_inventory(inv, [], blocked_route_ids=["R-NOPE"])


class TestNoMoveOutcome:
    def test_no_move_when_below_95_percent_threshold(self):
        layout = _three_zone_layout()
        inv = Inventory(layout, [InventoryRecord("AMB-1", "A", 80)])
        # +15 brings A to 95 m³ == 95% planning ceiling -> no excess, no move required!
        events = [InventoryEvent("IN-1", _ts(10), EventType.INBOUND, "AMB-1", "A", 15)]
        p_input = PlanningInput.from_inventory(inv, events)

        for ev in compare_strategies(p_input):
            assert ev.plan.status is PlanStatus.NO_MOVE
            assert ev.plan.is_no_move
            assert ev.kpis.action_count == 0
            assert ev.kpis.handling_effort_m3 == Decimal(0)
            assert ev.kpis.total_travel_distance_m == Decimal(0)
            assert ev.kpis.unresolved_overflow_m3 == Decimal(0)
            assert ev.kpis.constraint_violation_count == 0
            _assert_inventory_conserved(p_input, ev)


class TestDirectPutawayAndGreedyVsCostAware:
    def test_direct_putaway_resolves_overflow_and_differentiates_greedy_vs_cost_aware(self):
        """Zone A at 90 m³ receives +20 m³ AMB-1 (would reach 110 m³, 15 m³ over 95 m³ ceiling).
        - Zone B (near, 15 m) starts at 70 m³ -> 25 m³ safe ceiling headroom.
        - Zone D (far, 120 m) starts at 10 m³ -> 85 m³ safe ceiling headroom.
        Greedy picks largest free headroom (Zone D, 120 m).
        CostAware picks lowest marginal cost / shortest route (Zone B, 15 m).
        """
        layout = _three_zone_layout()
        inv = Inventory(
            layout,
            [
                InventoryRecord("AMB-1", "A", 90),
                InventoryRecord("AMB-1", "B", 70),
                InventoryRecord("AMB-1", "D", 10),
            ],
        )
        before_records = inv.records()
        events = [InventoryEvent("IN-1", _ts(10), EventType.INBOUND, "AMB-1", "A", 20)]
        p_input = PlanningInput.from_inventory(inv, events)

        static_ev, greedy_ev, cost_ev = compare_strategies(p_input)

        # Static overflows by 10 m³
        assert static_ev.plan.status is PlanStatus.INFEASIBLE
        assert static_ev.kpis.unresolved_overflow_m3 == Decimal("10")

        # Greedy chooses D (largest headroom: 85 m³ > 25 m³)
        assert greedy_ev.plan.status is PlanStatus.FEASIBLE
        assert len(greedy_ev.plan.direct_putaways) == 1
        assert greedy_ev.plan.direct_putaways[0].target_zone_id == "D"
        assert greedy_ev.plan.direct_putaways[0].quantity == 15
        assert greedy_ev.kpis.unresolved_overflow_m3 == Decimal("0")
        assert greedy_ev.kpis.constraint_violation_count == 0

        # Cost-aware chooses B (shortest compatible route: 15 m < 120 m)
        assert cost_ev.plan.status is PlanStatus.FEASIBLE
        assert len(cost_ev.plan.direct_putaways) == 1
        assert cost_ev.plan.direct_putaways[0].target_zone_id == "B"
        assert cost_ev.plan.direct_putaways[0].quantity == 15
        assert cost_ev.kpis.total_travel_distance_m < greedy_ev.kpis.total_travel_distance_m
        assert cost_ev.kpis.volume_distance_m4 < greedy_ev.kpis.volume_distance_m4
        assert cost_ev.kpis.unresolved_overflow_m3 == Decimal("0")
        assert cost_ev.kpis.constraint_violation_count == 0

        # Real inventory untouched
        assert inv.records() == before_records
        for ev in (static_ev, greedy_ev, cost_ev):
            _assert_inventory_conserved(p_input, ev)


class TestFeasibleRelocationAndDirectPutawayComparison:
    def test_relocates_existing_stock_when_inbound_sku_only_fits_current_zone(self):
        """Zone A holds 85 m³ of AMB-1 and 5 m³ of HAZ-1 (90 m³ total).
        Inbound brings +20 m³ of HAZ-1 to Zone A (projected 110 m³).
        HAZ-1 is ONLY compatible with Zone A (cannot be direct-putawayed to B, D, or C).
        Strategies must relocate 15 m³ of existing AMB-1 out of A so HAZ-1 fits in A!
        """
        layout = _three_zone_layout()
        inv = Inventory(
            layout,
            [
                InventoryRecord("AMB-1", "A", 85, shelf_id="A-S1"),
                InventoryRecord("HAZ-1", "A", 5),
                InventoryRecord("AMB-1", "B", 60),
                InventoryRecord("AMB-1", "D", 20),
            ],
        )
        events = [InventoryEvent("IN-HAZ", _ts(15), EventType.INBOUND, "HAZ-1", "A", 20)]
        p_input = PlanningInput.from_inventory(inv, events)

        _, greedy_ev, cost_ev = compare_strategies(p_input)

        for ev in (greedy_ev, cost_ev):
            assert ev.plan.status is PlanStatus.FEASIBLE
            assert len(ev.plan.direct_putaways) == 0
            assert len(ev.plan.relocations) == 1
            rel = ev.plan.relocations[0]
            assert rel.sku_id == "AMB-1"
            assert rel.source_zone_id == "A"
            assert rel.source_shelf_id == "A-S1"
            assert rel.quantity == 15
            assert ev.kpis.unresolved_overflow_m3 == Decimal(0)
            assert ev.kpis.constraint_violation_count == 0
            assert ev.zone_peak_m3["A"] == Decimal("95")
            _assert_inventory_conserved(p_input, ev)

        # Greedy relocates to D (more headroom: 75 vs 35); CostAware relocates to B (15 m vs 120 m)
        assert greedy_ev.plan.relocations[0].target_zone_id == "D"
        assert cost_ev.plan.relocations[0].target_zone_id == "B"

    def test_cost_aware_compares_direct_putaway_against_cheaper_nearby_relocation(self):
        """Direct comparison between direct putaway vs relocating existing inventory:
        - Zone A (SPECIAL + AMBIENT) has 90 m³ of AMB-1.
        - Zone B (AMBIENT only) is right next door (distance 5 m -> reloc marginal cost = 2.0 + 0.02*5 = 2.10/m³).
        - Zone S (SPECIAL only) is far away (distance 200 m -> direct putaway marginal cost = 1.0 + 0.02*200 = 5.00/m³).
        When +15 m³ of SPECIAL arrives at Zone A:
        - Direct putaway of SPECIAL to far Zone S costs 5.00/m³.
        - Relocating existing AMB-1 to adjacent Zone B costs 2.10/m³.
        CostAwareStrategy compares both and selects relocating AMB-1 to Zone B!
        Conversely, if Zone S is close (distance 10 m -> DP cost 1.20/m³ < Reloc 2.10/m³),
        CostAwareStrategy selects direct putaway to Zone S.
        """
        skus = [
            SKU("AMB-1", "Ambient", Decimal("1"), StorageClass.AMBIENT),
            SKU("SPC-1", "Special Frozen", Decimal("1"), StorageClass.FROZEN),
        ]
        zones = [
            Zone("A", "Mixed Hub", Decimal("100"), frozenset({StorageClass.AMBIENT, StorageClass.FROZEN})),
            Zone("B", "Adjacent Ambient", Decimal("100"), frozenset({StorageClass.AMBIENT})),
            Zone("S", "Remote Freezer", Decimal("100"), frozenset({StorageClass.FROZEN})),
        ]

        # Case 1: Remote freezer S is 200 m away -> Relocation to adjacent B (5 m) wins
        far_layout = WarehouseLayout.build(
            zones=zones,
            skus=skus,
            routes=[Route("R-AB", "A", "B", Decimal("5")), Route("R-AS", "A", "S", Decimal("200"))],
        )
        far_inv = Inventory(far_layout, [InventoryRecord("AMB-1", "A", 90)])
        in_ev = [InventoryEvent("IN-SPC", _ts(10), EventType.INBOUND, "SPC-1", "A", 15)]
        far_input = PlanningInput.from_inventory(far_inv, in_ev)

        far_plan = CostAwareStrategy().build_plan(far_input)
        far_eval = evaluate_plan(far_input, far_plan)
        assert far_eval.is_valid and far_plan.status is PlanStatus.FEASIBLE
        assert len(far_plan.relocations) == 1 and len(far_plan.direct_putaways) == 0
        assert far_plan.relocations[0].target_zone_id == "B"

        # Case 2: Freezer S is 10 m away -> Direct putaway to S (10 m) beats double-handling relocation to B
        near_layout = WarehouseLayout.build(
            zones=zones,
            skus=skus,
            routes=[Route("R-AB", "A", "B", Decimal("5")), Route("R-AS", "A", "S", Decimal("10"))],
        )
        near_inv = Inventory(near_layout, [InventoryRecord("AMB-1", "A", 90)])
        near_input = PlanningInput.from_inventory(near_inv, in_ev)

        near_plan = CostAwareStrategy().build_plan(near_input)
        near_eval = evaluate_plan(near_input, near_plan)
        assert near_eval.is_valid and near_plan.status is PlanStatus.FEASIBLE
        assert len(near_plan.direct_putaways) == 1 and len(near_plan.relocations) == 0
        assert near_plan.direct_putaways[0].target_zone_id == "S"


class TestHardConstraintsAndFailureModes:
    def test_incompatible_destinations_never_selected_and_flagged_by_evaluator(self):
        """Zone A (AMBIENT) only has an active route to Zone C (CHILLED).
        Strategies must refuse to use C and report INFEASIBLE without constraint violations.
        And if a rogue plan tries to send AMBIENT to C, evaluate_plan flags a violation.
        """
        layout = WarehouseLayout.build(
            zones=[
                Zone("A", "Ambient", Decimal("100"), frozenset({StorageClass.AMBIENT})),
                Zone("C", "Chilled", Decimal("100"), frozenset({StorageClass.CHILLED})),
            ],
            skus=[SKU("AMB-1", "Ambient", Decimal("1"), StorageClass.AMBIENT)],
            routes=[Route("R-AC", "A", "C", Decimal("10"))],
        )
        inv = Inventory(layout, [InventoryRecord("AMB-1", "A", 90)])
        events = [InventoryEvent("IN-1", _ts(10), EventType.INBOUND, "AMB-1", "A", 20)]
        p_input = PlanningInput.from_inventory(inv, events)

        for ev in compare_strategies(p_input):
            assert ev.plan.status is PlanStatus.INFEASIBLE
            assert ev.plan.is_no_move
            assert ev.kpis.constraint_violation_count == 0
            assert ev.kpis.unresolved_overflow_m3 == Decimal("10")

        # Verify evaluator catches an invalid manual plan targeting incompatible zone C
        bad_plan = CandidatePlan(
            strategy_name="bad",
            status=PlanStatus.FEASIBLE,
            direct_putaways=(
                DirectPutawayAction("DP-BAD", "IN-1", "AMB-1", "A", "C", 15, "R-AC", _ts(10)),
            ),
        )
        bad_eval = evaluate_plan(p_input, bad_plan)
        assert not bad_eval.is_valid
        assert bad_eval.kpis.constraint_violation_count >= 1
        assert any("incompatible" in v for v in bad_eval.violations)

    def test_blocked_routes_avoided_and_flagged_if_used(self):
        layout = _three_zone_layout()
        inv = Inventory(layout, [InventoryRecord("AMB-1", "A", 90)])
        events = [InventoryEvent("IN-1", _ts(10), EventType.INBOUND, "AMB-1", "A", 20)]

        # Block R-AB (15 m); CostAware must automatically fall back to R-AD (120 m)
        p_blocked_ab = PlanningInput.from_inventory(inv, events, blocked_route_ids=["R-AB"])
        cost_ev = evaluate_plan(p_blocked_ab, CostAwareStrategy().build_plan(p_blocked_ab))
        assert cost_ev.is_valid and cost_ev.plan.status is PlanStatus.FEASIBLE
        assert cost_ev.plan.direct_putaways[0].route_id == "R-AD"

        # Block BOTH R-AB and R-AD -> no valid compatible route remains -> INFEASIBLE, 0 violations
        p_blocked_all = PlanningInput.from_inventory(inv, events, blocked_route_ids=["R-AB", "R-AD"])
        for ev in compare_strategies(p_blocked_all):
            assert ev.plan.status is PlanStatus.INFEASIBLE
            assert ev.plan.is_no_move
            assert ev.kpis.constraint_violation_count == 0

        # Rogue plan using blocked route R-AB is caught by evaluator
        rogue = CandidatePlan(
            "rogue",
            PlanStatus.FEASIBLE,
            direct_putaways=(
                DirectPutawayAction("DP-1", "IN-1", "AMB-1", "A", "B", 15, "R-AB", _ts(10)),
            ),
        )
        rogue_eval = evaluate_plan(p_blocked_ab, rogue)
        assert not rogue_eval.is_valid
        assert any("blocked" in v for v in rogue_eval.violations)

    def test_inadequate_capacity_never_exceeds_destination_physical_limit(self):
        """Zone A at 90 m³ gets +30 m³ (120 m³, +20 m³ physical overflow).
        Zone B is at 92 m³ (only 8 m³ physical space left) and Zone D is at 95 m³ (only 5 m³ left).
        Total spare physical capacity across B + D is 13 m³ < 20 m³ overflow.
        Strategies move at most 13 m³ (filling B and D up to 100 m³, NEVER > 100 m³) and report INFEASIBLE
        with 7 m³ unresolved overflow in A and 0 constraint violations.
        """
        layout = _three_zone_layout()
        inv = Inventory(
            layout,
            [
                InventoryRecord("AMB-1", "A", 90),
                InventoryRecord("AMB-1", "B", 92),
                InventoryRecord("AMB-1", "D", 95),
            ],
        )
        events = [InventoryEvent("IN-1", _ts(10), EventType.INBOUND, "AMB-1", "A", 30)]
        p_input = PlanningInput.from_inventory(inv, events)

        _, greedy_ev, cost_ev = compare_strategies(p_input)
        for ev in (greedy_ev, cost_ev):
            assert ev.plan.status is PlanStatus.INFEASIBLE
            assert ev.is_valid
            assert ev.kpis.constraint_violation_count == 0
            assert ev.zone_peak_m3["B"] <= Decimal("100")
            assert ev.zone_peak_m3["D"] <= Decimal("100")
            assert ev.kpis.unresolved_overflow_m3 == Decimal("7")
            _assert_inventory_conserved(p_input, ev)

    def test_nonexistent_stock_and_outbound_starvation_prevented(self):
        """Zone A has 90 units of AMB-1, followed by +20 inbound at t=10 and -105 outbound at t=20.
        Because 105 units are picked from Zone A at t=20, at most 5 units of the 90+20=110 peak can leave Zone A!
        Strategies move only 5 units (reducing A's peak from 110 to 105) rather than starving the t=20 outbound.
        """
        layout = _three_zone_layout()
        inv = Inventory(layout, [InventoryRecord("AMB-1", "A", 90)])
        events = [
            InventoryEvent("IN-1", _ts(10), EventType.INBOUND, "AMB-1", "A", 20),
            InventoryEvent("OUT-1", _ts(20), EventType.OUTBOUND, "AMB-1", "A", 105),
        ]
        p_input = PlanningInput.from_inventory(inv, events)

        _, greedy_ev, cost_ev = compare_strategies(p_input)
        for ev in (greedy_ev, cost_ev):
            assert ev.is_valid
            assert ev.kpis.constraint_violation_count == 0
            assert ev.plan.status is PlanStatus.INFEASIBLE  # 105 m³ peak > 100 m³ physical cap
            assert ev.kpis.unresolved_overflow_m3 == Decimal("5")
            _assert_inventory_conserved(p_input, ev)

        # Verify evaluator catches a rogue relocation of nonexistent stock
        rogue_rel = CandidatePlan(
            "rogue_stock",
            PlanStatus.FEASIBLE,
            relocations=(
                RelocationAction("REL-BAD", _ts(5), "AMB-2", "A", "B", 10, "R-AB"),
            ),
        )
        rogue_eval = evaluate_plan(p_input, rogue_rel)
        assert not rogue_eval.is_valid
        assert rogue_eval.kpis.constraint_violation_count >= 1


class TestDeterminismAndTieBreaking:
    def test_deterministic_tie_breaking_when_zones_and_routes_are_identical(self):
        """Two compatible destinations B and D have identical capacities, identical occupancies,
        and identical route distances (25 m). Both strategies must deterministically pick B
        over D on every run, regardless of zone/route construction order.
        """
        zones_fwd = [
            Zone("A", "Origin", Decimal("100"), frozenset({StorageClass.AMBIENT})),
            Zone("B", "Dest B", Decimal("100"), frozenset({StorageClass.AMBIENT})),
            Zone("D", "Dest D", Decimal("100"), frozenset({StorageClass.AMBIENT})),
        ]
        routes_fwd = [
            Route("R-AD", "A", "D", Decimal("25")),
            Route("R-AB", "A", "B", Decimal("25")),
        ]
        layout1 = WarehouseLayout.build(
            zones=zones_fwd,
            skus=[SKU("AMB-1", "Box", Decimal("1"), StorageClass.AMBIENT)],
            routes=routes_fwd,
        )
        layout2 = WarehouseLayout.build(
            zones=list(reversed(zones_fwd)),
            skus=[SKU("AMB-1", "Box", Decimal("1"), StorageClass.AMBIENT)],
            routes=list(reversed(routes_fwd)),
        )
        ev = [InventoryEvent("IN-1", _ts(10), EventType.INBOUND, "AMB-1", "A", 20)]
        in1 = PlanningInput.from_inventory(Inventory(layout1, [InventoryRecord("AMB-1", "A", 90)]), ev)
        in2 = PlanningInput.from_inventory(Inventory(layout2, [InventoryRecord("AMB-1", "A", 90)]), ev)

        for strat in (GreedyStrategy(), CostAwareStrategy()):
            p1 = strat.build_plan(in1)
            p2 = strat.build_plan(in2)
            assert p1 == p2
            assert p1.direct_putaways[0].target_zone_id == "B"

    def test_repeated_benchmark_runs_are_byte_identical(self):
        first = compare_strategies(inbound_surge_scenario(42))
        second = compare_strategies(inbound_surge_scenario(42))
        assert first == second


class TestBenchmarkScenariosAndCLI:
    def test_normal_scenario_requires_no_moves(self):
        p_input = normal_baseline_scenario(42)
        evals = compare_strategies(p_input)
        assert len(evals) == 3
        for ev in evals:
            assert ev.is_valid
            assert ev.plan.status is PlanStatus.NO_MOVE
            assert ev.kpis.unresolved_overflow_m3 == Decimal(0)
            assert ev.kpis.handling_effort_m3 == Decimal(0)
            _assert_inventory_conserved(p_input, ev)

    def test_inbound_surge_scenario_resolves_overflow_and_conserves_inventory(self):
        p_input = inbound_surge_scenario(42)
        static_ev, greedy_ev, cost_ev = compare_strategies(p_input)

        assert static_ev.plan.status is PlanStatus.INFEASIBLE
        assert static_ev.kpis.unresolved_overflow_m3 > Decimal(0)

        for ev in (greedy_ev, cost_ev):
            assert ev.is_valid
            assert ev.plan.status is PlanStatus.FEASIBLE
            assert ev.kpis.unresolved_overflow_m3 == Decimal(0)
            assert ev.kpis.constraint_violation_count == 0
            _assert_inventory_conserved(p_input, ev)

        # Cost-aware achieves lower or equal handling effort and volume-distance than greedy
        assert cost_ev.kpis.handling_effort_m3 <= greedy_ev.kpis.handling_effort_m3
        assert cost_ev.kpis.volume_distance_m4 <= greedy_ev.kpis.volume_distance_m4

    def test_cli_baselines_and_existing_commands_preserved(self, capsys):
        assert main(["acceptance"]) == 0
        acc_out = capsys.readouterr().out
        assert "final 103 m³" in acc_out

        assert main(["synthetic", "--seed", "42", "--events", "10", "--quiet"]) == 0
        syn_out = capsys.readouterr().out
        assert "Synthetic warehouse, seed=42, events=10" in syn_out

        assert main(["baselines", "--scenario", "both", "--seed", "42"]) == 0
        bas_out = capsys.readouterr().out
        assert "Normal scenario (seed=42)" in bas_out
        assert "Inbound-surge scenario (seed=42)" in bas_out
        assert "cost_aware" in bas_out
