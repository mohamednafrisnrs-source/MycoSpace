"""Phase 3, Task 2 tests: MycoSpaceAdaptiveStrategy."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from mycospace import (
    SKU,
    AdaptiveNetwork,
    CandidatePlan,
    ConductanceConfig,
    CostAwareStrategy,
    EventType,
    Inventory,
    InventoryEvent,
    InventoryRecord,
    MycoSpaceAdaptiveStrategy,
    PlanStatus,
    PlanningInput,
    PlanningStrategy,
    Route,
    StorageClass,
    ValidationError,
    WarehouseLayout,
    Zone,
    compare_strategies,
    default_baseline_strategies,
    evaluate_plan,
)
from mycospace.planning import expected_sku_totals
from mycospace.scenarios import inbound_surge_scenario, normal_baseline_scenario

T0 = datetime(2027, 1, 4, 8, 0, tzinfo=timezone.utc)


def _ts(minutes: int) -> datetime:
    return T0 + timedelta(minutes=minutes)


def _strip_action_ids(plan: CandidatePlan):
    """Compare semantic action tuples across strategies (ignoring strategy name & action_id prefix)."""
    dps = tuple(
        (d.event_id, d.sku_id, d.original_zone_id, d.target_zone_id, d.quantity, d.route_id, d.timestamp)
        for d in plan.direct_putaways
    )
    rels = tuple(
        (r.timestamp, r.sku_id, r.source_zone_id, r.target_zone_id, r.quantity, r.route_id, r.source_shelf_id)
        for r in plan.relocations
    )
    return (plan.status, dps, rels)


def _assert_conserved(planning_input: PlanningInput, evaluation) -> None:
    assert evaluation.projection is not None
    expected = expected_sku_totals(planning_input)
    actual: dict[str, int] = {}
    for key, qty in evaluation.projection.projected_quantities.items():
        actual[key.sku_id] = actual.get(key.sku_id, 0) + qty
    actual = {k: v for k, v in sorted(actual.items()) if v != 0}
    assert actual == expected


def _adaptive_test_layout() -> WarehouseLayout:
    """Four-zone layout:
    - Zone A: 100 m³, AMBIENT + HAZMAT
    - Zone B: 100 m³, AMBIENT (R-AB = 40 m physical)
    - Zone D: 100 m³, AMBIENT (R-AD = 60 m physical; also parallel R-AD-ALT = 80 m)
    - Zone C: 100 m³, CHILLED (incompatible with AMBIENT: R-AC = 10 m physical)
    - Reverse route R-BA = 20 m physical (B -> A only, to test directionality)
    """
    return WarehouseLayout.build(
        zones=[
            Zone("A", "Zone A", Decimal("100"), frozenset({StorageClass.AMBIENT, StorageClass.HAZMAT})),
            Zone("B", "Zone B", Decimal("100"), frozenset({StorageClass.AMBIENT})),
            Zone("D", "Zone D", Decimal("100"), frozenset({StorageClass.AMBIENT})),
            Zone("C", "Zone C", Decimal("100"), frozenset({StorageClass.CHILLED})),
        ],
        skus=[
            SKU("AMB-1", "Ambient 1m3", Decimal("1"), StorageClass.AMBIENT),
            SKU("HAZ-1", "Hazmat 1m3", Decimal("1"), StorageClass.HAZMAT),
            SKU("CHI-1", "Chilled 1m3", Decimal("1"), StorageClass.CHILLED),
        ],
        routes=[
            Route("R-AB", "A", "B", Decimal("40")),
            Route("R-BA", "B", "A", Decimal("20")),
            Route("R-AD", "A", "D", Decimal("60")),
            Route("R-AD-ALT", "A", "D", Decimal("80")),
            Route("R-AC", "A", "C", Decimal("10")),
        ],
    )


class TestEquivalenceAtUniformConductance:
    """1. All conductances equal 1.0: MycoSpace produces the exact same plan as CostAwareStrategy."""

    def test_unit_conductance_matches_cost_aware_on_benchmark_scenarios(self):
        for p_input in (normal_baseline_scenario(42), inbound_surge_scenario(42)):
            snap = AdaptiveNetwork(p_input.layout).snapshot()
            myco = MycoSpaceAdaptiveStrategy(conductance_snapshot=snap)
            cost = CostAwareStrategy()

            assert isinstance(myco, PlanningStrategy)
            myco_plan = myco.build_plan(p_input)
            cost_plan = cost.build_plan(p_input)

            assert _strip_action_ids(myco_plan) == _strip_action_ids(cost_plan)

            myco_eval = evaluate_plan(p_input, myco_plan)
            cost_eval = evaluate_plan(p_input, cost_plan)
            assert myco_eval.kpis == cost_eval.kpis

    def test_registered_alongside_three_baselines_in_compare_strategies(self):
        p_input = inbound_surge_scenario(42)
        snap = AdaptiveNetwork(p_input.layout).snapshot()
        all_strategies = (*default_baseline_strategies(), MycoSpaceAdaptiveStrategy(snap))
        results = compare_strategies(p_input, all_strategies)
        assert [r.plan.strategy_name for r in results] == [
            "static",
            "greedy",
            "cost_aware",
            "mycospace",
        ]
        assert results[3].is_valid
        assert results[3].kpis == results[2].kpis


class TestConductanceDrivenRouteSelection:
    """2 & 3. Higher and lower conductances influence route preference appropriately."""

    def test_higher_conductance_redirects_preference_to_physically_longer_route(self):
        """Zone A at 90 m³ receives +20 m³ AMB-1 (needs 15 m³ relief).
        - R-AB is 40 m physical; R-AD is 60 m physical.
        - At uniform C=1.0, R-AB wins (40 m < 60 m).
        - When R-AD is reinforced to C=3.0 (effective distance = 60 / 3.0 = 20 m < 40 m),
          MycoSpace selects Zone D via R-AD.
        - Also tests parallel routes to D: if R-AD-ALT (80 m) has C=4.0 (eff 20 m) vs R-AD (60 m) at C=2.0 (eff 30 m),
          MycoSpace selects R-AD-ALT!
        """
        layout = _adaptive_test_layout()
        inv = Inventory(layout, [InventoryRecord("AMB-1", "A", 90)])
        events = [InventoryEvent("IN-1", _ts(10), EventType.INBOUND, "AMB-1", "A", 20)]
        p_input = PlanningInput.from_inventory(inv, events)

        # Uniform C=1.0 -> picks B via R-AB (40 m)
        base_snap = AdaptiveNetwork(layout).snapshot()
        base_plan = MycoSpaceAdaptiveStrategy(base_snap).build_plan(p_input)
        assert base_plan.direct_putaways[0].route_id == "R-AB"
        assert base_plan.direct_putaways[0].target_zone_id == "B"

        # Reinforce R-AD to C=3.0 -> eff(R-AD)=20 m < eff(R-AB)=40 m -> picks D via R-AD
        high_snap = AdaptiveNetwork(
            layout, initial_conductances={"R-AD": Decimal("3.0")}
        ).snapshot()
        high_plan = MycoSpaceAdaptiveStrategy(high_snap).build_plan(p_input)
        assert len(high_plan.direct_putaways) == 1
        assert high_plan.direct_putaways[0].route_id == "R-AD"
        assert high_plan.direct_putaways[0].target_zone_id == "D"
        assert high_plan.direct_putaways[0].quantity == 15

        # Reinforce parallel route R-AD-ALT (80 m) to C=4.0 (eff 20 m) while R-AD (60 m) has C=2.0 (eff 30 m)
        alt_snap = AdaptiveNetwork(
            layout,
            initial_conductances={"R-AD": Decimal("2.0"), "R-AD-ALT": Decimal("4.0")},
        ).snapshot()
        alt_plan = MycoSpaceAdaptiveStrategy(alt_snap).build_plan(p_input)
        assert alt_plan.direct_putaways[0].route_id == "R-AD-ALT"

    def test_lower_conductance_penalizes_physically_shorter_route(self):
        """R-AB is 40 m physical; R-AD is 60 m physical.
        When R-AB decays to C=0.50 (effective distance = 40 / 0.50 = 80 m > 60 m) while R-AD stays at C=1.0 (60 m),
        MycoSpace shifts away from R-AB to R-AD.
        """
        layout = _adaptive_test_layout()
        inv = Inventory(layout, [InventoryRecord("AMB-1", "A", 90)])
        events = [InventoryEvent("IN-1", _ts(10), EventType.INBOUND, "AMB-1", "A", 20)]
        p_input = PlanningInput.from_inventory(inv, events)

        decayed_snap = AdaptiveNetwork(
            layout, initial_conductances={"R-AB": Decimal("0.50")}
        ).snapshot()
        plan = MycoSpaceAdaptiveStrategy(decayed_snap).build_plan(p_input)
        assert len(plan.direct_putaways) == 1
        assert plan.direct_putaways[0].route_id == "R-AD"
        assert plan.direct_putaways[0].target_zone_id == "D"

    def test_conductance_can_tip_joint_putaway_vs_relocation_objective(self):
        """Preserves existing cost-aware objective components (handling_weight + distance_weight * eff_distance):
        - Zone A (AMBIENT + FROZEN) holds 90 m³ AMB-1; receives +15 m³ FROZEN.
        - Zone S (FROZEN) is 80 m away (R-AS): at C=1.0, DP marginal cost = 1.0 + 0.02*80 = 2.60/m³.
        - Zone B (AMBIENT) is 20 m away (R-AB): at C=1.0, Relocation marginal cost = 2.0 + 0.02*20 = 2.40/m³.
        At C=1.0, Relocation to B wins (2.40 < 2.60).
        When R-AS is reinforced to C=4.0 (eff distance = 20 m), DP marginal cost drops to 1.0 + 0.02*20 = 1.40/m³ < 2.40/m³,
        so MycoSpace switches cleanly to Direct Putaway to S!
        """
        layout = WarehouseLayout.build(
            zones=[
                Zone("A", "Mixed", Decimal("100"), frozenset({StorageClass.AMBIENT, StorageClass.FROZEN})),
                Zone("B", "Ambient", Decimal("100"), frozenset({StorageClass.AMBIENT})),
                Zone("S", "Freezer", Decimal("100"), frozenset({StorageClass.FROZEN})),
            ],
            skus=[
                SKU("AMB-1", "Ambient", Decimal("1"), StorageClass.AMBIENT),
                SKU("FRO-1", "Frozen", Decimal("1"), StorageClass.FROZEN),
            ],
            routes=[
                Route("R-AB", "A", "B", Decimal("20")),
                Route("R-AS", "A", "S", Decimal("80")),
            ],
        )
        inv = Inventory(layout, [InventoryRecord("AMB-1", "A", 90)])
        events = [InventoryEvent("IN-FRO", _ts(10), EventType.INBOUND, "FRO-1", "A", 15)]
        p_input = PlanningInput.from_inventory(inv, events)

        # At C=1.0 -> Relocation to B wins (2.40 < 2.60)
        plan_c1 = MycoSpaceAdaptiveStrategy(AdaptiveNetwork(layout).snapshot()).build_plan(p_input)
        assert len(plan_c1.relocations) == 1 and len(plan_c1.direct_putaways) == 0
        assert plan_c1.relocations[0].route_id == "R-AB"

        # Reinforce R-AS to C=4.0 -> Direct Putaway to S wins (1.40 < 2.40)
        snap_c4 = AdaptiveNetwork(layout, initial_conductances={"R-AS": Decimal("4.0")}).snapshot()
        plan_c4 = MycoSpaceAdaptiveStrategy(snap_c4).build_plan(p_input)
        assert len(plan_c4.direct_putaways) == 1 and len(plan_c4.relocations) == 0
        assert plan_c4.direct_putaways[0].route_id == "R-AS"


class TestSafetyDirectionalityPhysicalKPIsAndImmutability:
    """4, 5, 6, 7, 8, 9. Blocked routes, directionality, physical KPIs, immutability, safety."""

    def test_blocked_route_excluded_even_at_max_conductance(self):
        layout = _adaptive_test_layout()
        inv = Inventory(layout, [InventoryRecord("AMB-1", "A", 90)])
        events = [InventoryEvent("IN-1", _ts(10), EventType.INBOUND, "AMB-1", "A", 20)]
        p_input = PlanningInput.from_inventory(inv, events, blocked_route_ids=["R-AB"])

        # R-AB has max conductance 4.0 and shortest physical distance (40 m), while all unblocked routes are at min conductance 0.25
        snap = AdaptiveNetwork(
            layout,
            initial_conductances={
                "R-AB": Decimal("4.0"),
                "R-AD": Decimal("0.25"),
                "R-AD-ALT": Decimal("0.25"),
            },
        ).snapshot()
        plan = MycoSpaceAdaptiveStrategy(snap).build_plan(p_input)
        evaluation = evaluate_plan(p_input, plan)

        assert evaluation.is_valid
        assert plan.status is PlanStatus.FEASIBLE
        assert plan.direct_putaways[0].route_id != "R-AB"
        assert plan.direct_putaways[0].route_id == "R-AD"

    def test_directionality_preserved_and_missing_reverse_routes_never_invented(self):
        """1) High conductance on reverse route R-BA (B -> A, C=4.0) does NOT boost forward route R-AB (A -> B, C=1.0).
        2) Zone D only has incoming routes (A -> D) and NO outgoing routes (D -> *); when Zone D overflows,
           MycoSpace never invents a reverse D -> A route even if R-AD has C=4.0.
        """
        layout = _adaptive_test_layout()
        # R-BA (B->A) is at 4.0, R-AB (A->B, 40 m) is at 0.5 (eff 80 m), R-AD (A->D, 60 m) is at 1.0 (eff 60 m).
        # Forward A->B must use R-AB (eff 80 m), NOT R-BA, so A->D (eff 60 m) wins!
        inv_a = Inventory(layout, [InventoryRecord("AMB-1", "A", 90)])
        ev_a = [InventoryEvent("IN-A", _ts(10), EventType.INBOUND, "AMB-1", "A", 20)]
        p_a = PlanningInput.from_inventory(inv_a, ev_a)
        snap = AdaptiveNetwork(
            layout,
            initial_conductances={
                "R-BA": Decimal("4.0"),
                "R-AB": Decimal("0.5"),
                "R-AD": Decimal("1.0"),
            },
        ).snapshot()
        plan_a = MycoSpaceAdaptiveStrategy(snap).build_plan(p_a)
        assert plan_a.direct_putaways[0].route_id == "R-AD"

        # Now surge into Zone D (which has NO outgoing routes in layout): must report INFEASIBLE with 0 moves
        inv_d = Inventory(layout, [InventoryRecord("AMB-1", "D", 90)])
        ev_d = [InventoryEvent("IN-D", _ts(10), EventType.INBOUND, "AMB-1", "D", 20)]
        p_d = PlanningInput.from_inventory(inv_d, ev_d)
        snap_d = AdaptiveNetwork(layout, initial_conductances={"R-AD": Decimal("4.0")}).snapshot()
        plan_d = MycoSpaceAdaptiveStrategy(snap_d).build_plan(p_d)
        eval_d = evaluate_plan(p_d, plan_d)
        assert plan_d.status is PlanStatus.INFEASIBLE
        assert plan_d.is_no_move
        assert eval_d.is_valid

    def test_physical_distance_unchanged_in_reported_kpis(self):
        """R-AD has physical distance 60 m and conductance 3.0 (effective distance 20 m).
        Reported KPIs must use physical 60 m (and 15 m³ * 60 m = 900 m³·m), never 20 m.
        """
        layout = _adaptive_test_layout()
        inv = Inventory(layout, [InventoryRecord("AMB-1", "A", 90)])
        events = [InventoryEvent("IN-1", _ts(10), EventType.INBOUND, "AMB-1", "A", 20)]
        p_input = PlanningInput.from_inventory(inv, events)

        snap = AdaptiveNetwork(layout, initial_conductances={"R-AD": Decimal("3.0")}).snapshot()
        plan = MycoSpaceAdaptiveStrategy(snap).build_plan(p_input)
        evaluation = evaluate_plan(p_input, plan)

        assert evaluation.is_valid
        assert plan.direct_putaways[0].route_id == "R-AD"
        assert evaluation.kpis.total_travel_distance_m == Decimal("60")
        assert evaluation.kpis.volume_distance_m4 == Decimal("900")
        assert evaluation.kpis.handling_effort_m3 == Decimal("15.0")

    def test_inventory_and_conductance_snapshot_remain_unchanged(self):
        layout = _adaptive_test_layout()
        inv = Inventory(layout, [InventoryRecord("AMB-1", "A", 90)])
        before_records = inv.records()
        before_applied = inv.applied_event_ids

        net = AdaptiveNetwork(
            layout,
            initial_conductances={"R-AB": Decimal("1.5"), "R-AD": Decimal("3.0")},
        )
        snap = net.snapshot()
        before_conds = dict(snap.conductances)
        before_ep = snap.episode_index

        events = [InventoryEvent("IN-1", _ts(10), EventType.INBOUND, "AMB-1", "A", 20)]
        p_input = PlanningInput.from_inventory(inv, events)

        strat = MycoSpaceAdaptiveStrategy(snap)
        plan = strat.build_plan(p_input)
        evaluation = evaluate_plan(p_input, plan)

        assert evaluation.is_valid
        assert inv.records() == before_records
        assert inv.applied_event_ids == before_applied
        assert dict(snap.conductances) == before_conds
        assert snap.episode_index == before_ep
        assert net.episode_index == 0
        assert dict(net.snapshot().conductances) == before_conds
        _assert_conserved(p_input, evaluation)

    def test_high_conductance_cannot_override_compatibility_or_physical_capacity(self):
        """R-AC (A -> Chilled C, 10 m) has max conductance 4.0 (effective distance 2.5 m!).
        Zone B (Ambient, R-AB 40 m) only has 5 m³ of physical space left (95/100 occupied).
        Zone D (Ambient, R-AD 60 m) has plenty of space (20/100 occupied).
        When +20 m³ of AMB-1 arrives at Zone A (90/100):
        - Incompatible Zone C MUST NOT receive any AMB-1 despite 4.0 conductance.
        - Zone B MUST NOT exceed 100 m³ physical capacity even when R-AB also has 4.0 conductance.
        - Remaining volume spills safely into compatible Zone D!
        """
        layout = _adaptive_test_layout()
        inv = Inventory(
            layout,
            [
                InventoryRecord("AMB-1", "A", 90),
                InventoryRecord("AMB-1", "B", 95),  # 0 ceiling headroom, 5 m³ physical headroom
                InventoryRecord("AMB-1", "D", 20),  # 75 m³ ceiling headroom
            ],
        )
        events = [InventoryEvent("IN-1", _ts(10), EventType.INBOUND, "AMB-1", "A", 20)]
        p_input = PlanningInput.from_inventory(inv, events)

        snap = AdaptiveNetwork(
            layout,
            initial_conductances={
                "R-AC": Decimal("4.0"),
                "R-AB": Decimal("4.0"),
                "R-AD": Decimal("0.5"),
            },
        ).snapshot()
        plan = MycoSpaceAdaptiveStrategy(snap).build_plan(p_input)
        evaluation = evaluate_plan(p_input, plan)

        assert evaluation.is_valid
        assert plan.status is PlanStatus.FEASIBLE
        assert evaluation.kpis.constraint_violation_count == 0
        assert all(dp.target_zone_id != "C" for dp in plan.direct_putaways)
        assert evaluation.zone_peak_m3["B"] <= Decimal("100")
        assert evaluation.zone_peak_m3["D"] <= Decimal("95")
        _assert_conserved(p_input, evaluation)


class TestDeterminismDirectPutawayNoMoveAndInfeasible:
    """10, 11, 12. Deterministic tie-breaking, direct putaway + relocation, no-move, infeasible."""

    def test_deterministic_tie_breaking_with_equal_effective_distances(self):
        """R-AB is 20 m @ C=1.0 (eff 20 m); R-AD is 40 m @ C=2.0 (eff 20 m).
        Marginal costs and effective distances are tied (eff 20 m); physical distance breaks the tie
        deterministically in favor of R-AB (20 m < 40 m), independent of construction order.
        When physical distances and conductances are ALSO identical, lexical destination_zone_id ('B' < 'D') breaks the tie.
        """
        zones = [
            Zone("A", "A", Decimal("100"), frozenset({StorageClass.AMBIENT})),
            Zone("B", "B", Decimal("100"), frozenset({StorageClass.AMBIENT})),
            Zone("D", "D", Decimal("100"), frozenset({StorageClass.AMBIENT})),
        ]
        skus = [SKU("AMB-1", "Box", Decimal("1"), StorageClass.AMBIENT)]

        # Subcase A: equal effective distance (20 m), different physical distance (20 m vs 40 m) -> R-AB wins
        routes_diff_phys = [
            Route("R-AD", "A", "D", Decimal("40")),
            Route("R-AB", "A", "B", Decimal("20")),
        ]
        l1 = WarehouseLayout.build(zones, skus, routes_diff_phys)
        l2 = WarehouseLayout.build(list(reversed(zones)), skus, list(reversed(routes_diff_phys)))
        ev = [InventoryEvent("IN-1", _ts(10), EventType.INBOUND, "AMB-1", "A", 20)]

        s1 = AdaptiveNetwork(l1, initial_conductances={"R-AB": "1.0", "R-AD": "2.0"}).snapshot()
        s2 = AdaptiveNetwork(l2, initial_conductances={"R-AB": "1.0", "R-AD": "2.0"}).snapshot()
        p1 = MycoSpaceAdaptiveStrategy(s1).build_plan(
            PlanningInput.from_inventory(Inventory(l1, [InventoryRecord("AMB-1", "A", 90)]), ev)
        )
        p2 = MycoSpaceAdaptiveStrategy(s2).build_plan(
            PlanningInput.from_inventory(Inventory(l2, [InventoryRecord("AMB-1", "A", 90)]), ev)
        )
        assert p1 == p2
        assert p1.direct_putaways[0].route_id == "R-AB"

        # Subcase B: equal physical distance (30 m) AND equal conductance (2.0) -> lexical dest 'B' < 'D' wins
        routes_eq = [
            Route("R-AD", "A", "D", Decimal("30")),
            Route("R-AB", "A", "B", Decimal("30")),
        ]
        l3 = WarehouseLayout.build(zones, skus, routes_eq)
        s3 = AdaptiveNetwork(l3, initial_conductances={"R-AB": "2.0", "R-AD": "2.0"}).snapshot()
        p3 = MycoSpaceAdaptiveStrategy(s3).build_plan(
            PlanningInput.from_inventory(Inventory(l3, [InventoryRecord("AMB-1", "A", 90)]), ev)
        )
        assert p3.direct_putaways[0].target_zone_id == "B"

    def test_no_move_gate_never_forces_movement_on_max_conductance(self):
        """Even when every route has maximum conductance 4.0, if occupancy stays <= 95% ceiling,
        MycoSpace returns NO_MOVE with 0 actions.
        """
        layout = _adaptive_test_layout()
        inv = Inventory(layout, [InventoryRecord("AMB-1", "A", 80)])
        events = [InventoryEvent("IN-1", _ts(10), EventType.INBOUND, "AMB-1", "A", 15)]  # 95 / 100 == ceiling
        p_input = PlanningInput.from_inventory(inv, events)

        max_conds = {rid: Decimal("4.0") for rid in layout.routes}
        snap = AdaptiveNetwork(layout, initial_conductances=max_conds).snapshot()
        plan = MycoSpaceAdaptiveStrategy(snap).build_plan(p_input)
        evaluation = evaluate_plan(p_input, plan)

        assert plan.status is PlanStatus.NO_MOVE
        assert plan.is_no_move
        assert evaluation.is_valid
        assert evaluation.kpis.action_count == 0
        assert evaluation.kpis.handling_effort_m3 == Decimal(0)

    def test_infeasible_and_relocation_fallback_handled_cleanly(self):
        """1) Relocation: HAZ-1 arrives at Zone A (only A accepts HAZMAT), forcing relocation of shelved AMB-1
           along the higher-conductance route R-AD.
        2) Infeasible: When B and D are already 100% full, MycoSpace reports INFEASIBLE with 0 violations.
        """
        layout = _adaptive_test_layout()

        # 1) Relocation of shelved AMB-1 when HAZ-1 arrives
        inv_rel = Inventory(
            layout,
            [
                InventoryRecord("AMB-1", "A", 85, shelf_id="A-S1"),
                InventoryRecord("HAZ-1", "A", 5),
            ],
        )
        ev_haz = [InventoryEvent("IN-HAZ", _ts(10), EventType.INBOUND, "HAZ-1", "A", 20)]
        p_rel = PlanningInput.from_inventory(inv_rel, ev_haz)
        snap_rel = AdaptiveNetwork(layout, initial_conductances={"R-AD": Decimal("3.0")}).snapshot()
        plan_rel = MycoSpaceAdaptiveStrategy(snap_rel).build_plan(p_rel)
        eval_rel = evaluate_plan(p_rel, plan_rel)

        assert eval_rel.is_valid and plan_rel.status is PlanStatus.FEASIBLE
        assert len(plan_rel.direct_putaways) == 0 and len(plan_rel.relocations) == 1
        assert plan_rel.relocations[0].route_id == "R-AD"
        assert plan_rel.relocations[0].source_shelf_id == "A-S1"
        _assert_conserved(p_rel, eval_rel)

        # 2) Infeasible when all compatible destinations are at 100% physical capacity
        inv_full = Inventory(
            layout,
            [
                InventoryRecord("AMB-1", "A", 90),
                InventoryRecord("AMB-1", "B", 100),
                InventoryRecord("AMB-1", "D", 100),
            ],
        )
        ev_full = [InventoryEvent("IN-AMB", _ts(10), EventType.INBOUND, "AMB-1", "A", 20)]
        p_full = PlanningInput.from_inventory(inv_full, ev_full)
        plan_full = MycoSpaceAdaptiveStrategy(snap_rel).build_plan(p_full)
        eval_full = evaluate_plan(p_full, plan_full)

        assert plan_full.status is PlanStatus.INFEASIBLE
        assert plan_full.is_no_move
        assert eval_full.is_valid
        assert eval_full.kpis.unresolved_overflow_m3 == Decimal("10")

    def test_mismatched_snapshot_layout_rejected(self):
        other_layout = WarehouseLayout.build(
            zones=[
                Zone("X", "X", Decimal("100"), frozenset({StorageClass.AMBIENT})),
                Zone("Y", "Y", Decimal("100"), frozenset({StorageClass.AMBIENT})),
            ],
            skus=[SKU("AMB-1", "Box", Decimal("1"), StorageClass.AMBIENT)],
            routes=[Route("R-XY", "X", "Y", Decimal("10"))],
        )
        wrong_snap = AdaptiveNetwork(other_layout).snapshot()

        layout = _adaptive_test_layout()
        inv = Inventory(layout, [InventoryRecord("AMB-1", "A", 50)])
        p_input = PlanningInput.from_inventory(inv, [])

        with pytest.raises(ValidationError):
            MycoSpaceAdaptiveStrategy(wrong_snap).build_plan(p_input)
