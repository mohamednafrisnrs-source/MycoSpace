"""Phase 3, Task 3 tests: Episode Learning Engine."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from mycospace import (
    DEFAULT_EPISODE_DURATION_HOURS,
    DEFAULT_VD_REFERENCE_M4,
    SKU,
    AdaptiveNetwork,
    CandidatePlan,
    ConductanceConfig,
    DirectPutawayAction,
    EpisodeScenarioSpec,
    EpisodeWindow,
    EventType,
    Inventory,
    InventoryEvent,
    InventoryRecord,
    PlanStatus,
    PlanningInput,
    RelocationAction,
    RewardConfig,
    Route,
    StorageClass,
    ValidationError,
    WarehouseLayout,
    Zone,
    compute_action_reward_terms,
    compute_warehouse_pressure,
    evaluate_action_rewards,
    evaluate_plan,
    project,
    run_episode,
    run_learning_experiment,
    run_scenario_sequence_experiment,
)
from mycospace.cli import main
from mycospace.planning import expected_sku_totals
from mycospace.scenarios import (
    LEARNING_DEFAULT_SEED,
    adaptive_learning_48h_scenario,
    changing_conditions_5ep_scenarios,
)

T0 = datetime(2027, 1, 4, 6, 0, tzinfo=timezone.utc)


def _h(hours: int | Decimal) -> datetime:
    return T0 + timedelta(seconds=float(Decimal(str(hours)) * Decimal("3600")))


def _learning_test_layout() -> WarehouseLayout:
    """Four-zone test layout:
    - Zone A: 100 m³, AMBIENT + HAZMAT (95% threshold = 95 m³)
    - Zone F: 100 m³, AMBIENT (R-AF = 40 m physical)
    - Zone B: 100 m³, AMBIENT (R-AB = 42 m physical)
    - Zone C: 100 m³, CHILLED (R-AC = 10 m physical, incompatible with AMBIENT)
    """
    return WarehouseLayout.build(
        zones=[
            Zone("A", "Zone A", Decimal("100"), frozenset({StorageClass.AMBIENT, StorageClass.HAZMAT})),
            Zone("F", "Zone F", Decimal("100"), frozenset({StorageClass.AMBIENT})),
            Zone("B", "Zone B", Decimal("100"), frozenset({StorageClass.AMBIENT})),
            Zone("C", "Zone C", Decimal("100"), frozenset({StorageClass.CHILLED})),
        ],
        skus=[
            SKU("BOX", "Ambient Box 1m3", Decimal("1"), StorageClass.AMBIENT),
            SKU("HAZ", "Hazmat Drum 1m3", Decimal("1"), StorageClass.HAZMAT),
            SKU("CHI", "Chilled Crate 1m3", Decimal("1"), StorageClass.CHILLED),
        ],
        routes=[
            Route("R-AF", "A", "F", Decimal("40")),
            Route("R-AB", "A", "B", Decimal("42")),
            Route("R-FB", "F", "B", Decimal("30")),
            Route("R-AC", "A", "C", Decimal("10")),
        ],
    )


def _assert_conserved(planning_input: PlanningInput, evaluation) -> None:
    assert evaluation.projection is not None
    expected = expected_sku_totals(planning_input)
    actual: dict[str, int] = {}
    for key, qty in evaluation.projection.projected_quantities.items():
        actual[key.sku_id] = actual.get(key.sku_id, 0) + qty
    actual = {k: v for k, v in sorted(actual.items()) if v != 0}
    assert actual == expected


class TestEpisodeWindowAndPressureIntegration:
    def test_default_48_hour_window_and_validation(self):
        assert DEFAULT_EPISODE_DURATION_HOURS == Decimal("48")
        win = EpisodeWindow.for_hours(T0)
        assert win.duration_hours == Decimal("48.000000")
        assert win.end == T0 + timedelta(hours=48)

        with pytest.raises(ValidationError):
            EpisodeWindow(T0, T0)
        with pytest.raises(ValidationError):
            EpisodeWindow(T0, T0 - timedelta(hours=1))
        with pytest.raises(ValidationError):
            EpisodeWindow.for_hours(T0, "0")
        with pytest.raises(ValidationError):
            EpisodeWindow(datetime(2027, 1, 4, 6, 0), T0 + timedelta(hours=1))

    def test_piecewise_constant_pressure_integration_exact_m3_hours(self):
        """Zone A (capacity 100, warning_threshold 0.95 -> threshold_A = 95 m³):
        - [0h, 10h): 90 m³ -> excess 0 -> 0 m³·h
        - [10h, 22h): +15 inbound -> 105 m³ -> excess 10 m³ for 12 h -> 120 m³·h
        - [22h, 30h): -7 outbound -> 98 m³ -> excess 3 m³ for 8 h -> 24 m³·h
        - [30h, 48h]: -5 outbound -> 93 m³ -> excess 0 for 18 h -> 0 m³·h
        Zone F (capacity 100, custom warning_threshold 0.80 -> threshold_F = 80 m³):
        - [0h, 24h): 85 m³ -> excess 5 m³ for 24 h -> 120 m³·h
        - [24h, 48h]: -10 outbound -> 75 m³ -> excess 0 for 24 h -> 0 m³·h
        Total warehouse pressure = 144 + 120 = 264.000000 m³·h.
        """
        layout = WarehouseLayout.build(
            zones=[
                Zone("A", "Zone A", Decimal("100"), frozenset({StorageClass.AMBIENT})),
                Zone(
                    "F",
                    "Zone F",
                    Decimal("100"),
                    frozenset({StorageClass.AMBIENT}),
                    warning_threshold=Decimal("0.80"),
                ),
            ],
            skus=[SKU("BOX", "Box", Decimal("1"), StorageClass.AMBIENT)],
        )
        inv = Inventory(layout, [InventoryRecord("BOX", "A", 90), InventoryRecord("BOX", "F", 85)])
        events = [
            InventoryEvent("E1", _h(10), EventType.INBOUND, "BOX", "A", 15),
            InventoryEvent("E2", _h(22), EventType.OUTBOUND, "BOX", "A", 7),
            InventoryEvent("E3", _h(24), EventType.OUTBOUND, "BOX", "F", 10),
            InventoryEvent("E4", _h(30), EventType.OUTBOUND, "BOX", "A", 5),
        ]
        p_input = PlanningInput.from_inventory(inv, events)
        proj = project(p_input.snapshot, p_input.events)
        win = EpisodeWindow.for_hours(T0, 48)

        breakdown = compute_warehouse_pressure(p_input, proj, win)
        assert breakdown.zone_pressure_m3_hours["A"] == Decimal("144.000000")
        assert breakdown.zone_pressure_m3_hours["F"] == Decimal("120.000000")
        assert breakdown.total_pressure_m3_hours == Decimal("264.000000")

    def test_event_outside_episode_window_rejected(self):
        layout = _learning_test_layout()
        inv = Inventory(layout, [InventoryRecord("BOX", "A", 50)])
        events = [InventoryEvent("E-LATE", _h(50), EventType.INBOUND, "BOX", "A", 5)]
        p_input = PlanningInput.from_inventory(inv, events)
        proj = project(p_input.snapshot, p_input.events)
        win = EpisodeWindow.for_hours(T0, 48)
        with pytest.raises(ValidationError):
            compute_warehouse_pressure(p_input, proj, win)


class TestCounterfactualRewardsAndPhysicalCostNormalization:
    def test_reward_config_validation_and_exact_formula_terms(self):
        assert DEFAULT_VD_REFERENCE_M4 > Decimal(0)
        with pytest.raises(ValidationError):
            RewardConfig(vd_reference_m4="0")
        with pytest.raises(ValidationError):
            RewardConfig(vd_reference_m4="-100")
        with pytest.raises(ValidationError):
            RewardConfig(epsilon="0")

        cfg = RewardConfig(vd_reference_m4=Decimal("1000"), epsilon=Decimal("0.000001"))
        # P_without = 200, P_with = 50 -> B_a = (200 - 50)/200 = 0.75
        # VD_a = 250, VD_ref = 1000 -> K_a = 0.25
        # R_a = 0.7 * 0.75 - 0.3 * 0.25 = 0.525 - 0.075 = 0.45
        b, k, r = compute_action_reward_terms(
            pressure_with_m3_hours="50",
            pressure_without_m3_hours="200",
            physical_volume_distance_m4="250",
            reward_config=cfg,
        )
        assert b == Decimal("0.750000")
        assert k == Decimal("0.250000")
        assert r == Decimal("0.450000")

        # Action that WORSENS pressure (P_without = 100, P_with = 250 -> raw B = -1.5 -> clipped to -1.0)
        # and has huge VD (VD_a = 5000 -> raw K = 5.0 -> clipped to 1.0)
        # R_a = clip(0.7 * (-1.0) - 0.3 * 1.0, -1, 1) = -1.0
        b2, k2, r2 = compute_action_reward_terms(
            pressure_with_m3_hours="250",
            pressure_without_m3_hours="100",
            physical_volume_distance_m4="5000",
            reward_config=cfg,
        )
        assert b2 == Decimal("-1.000000")
        assert k2 == Decimal("1.000000")
        assert r2 == Decimal("-1.000000")

        # Zero counterfactual pressure (unnecessary move: P_without = 0, P_with = 0 -> B_a = 0, R_a = -0.3 * K_a)
        b3, k3, r3 = compute_action_reward_terms(
            pressure_with_m3_hours="0",
            pressure_without_m3_hours="0",
            physical_volume_distance_m4="500",
            reward_config=cfg,
        )
        assert b3 == Decimal("0.000000")
        assert k3 == Decimal("0.500000")
        assert r3 == Decimal("-0.150000")

    def test_uses_physical_volume_distance_not_effective_distance(self):
        """Even when R-AF has high conductance C=4.0 (effective distance = 40 / 4 = 10 m),
        K_a MUST normalize using physical volume-distance (15 m³ * 40 m = 600 m³·m), NOT 15 * 10 = 150!
        """
        layout = _learning_test_layout()
        inv = Inventory(layout, [InventoryRecord("BOX", "A", 90)])
        events = [InventoryEvent("E1", _h(8), EventType.INBOUND, "BOX", "A", 20)]
        p_input = PlanningInput.from_inventory(inv, events)
        win = EpisodeWindow.for_hours(T0, 48)

        net = AdaptiveNetwork(layout, initial_conductances={"R-AF": Decimal("4.0")})
        ep_res = run_episode(
            p_input,
            network=net,
            window=win,
            reward_config=RewardConfig(vd_reference_m4=Decimal("1200")),
            learning_enabled=False,
        )
        assert len(ep_res.action_rewards) == 1
        rec = ep_res.action_rewards[0]
        assert rec.route_id == "R-AF"
        assert rec.volume_m3 == Decimal("15")
        assert rec.physical_distance_m == Decimal("40")
        assert rec.physical_volume_distance_m4 == Decimal("600")
        # K_a = 600 / 1200 = 0.500000 (if effective distance 10 m were wrongly used, K_a would be 150 / 1200 = 0.125)
        assert rec.cost_k == Decimal("0.500000")
        # Without action, Zone A sits at 110 m³ (15 over 95 threshold) for 40 hours -> P_without = 600 m³·h; P_with = 0
        assert rec.pressure_without_m3_hours == Decimal("600.000000")
        assert rec.pressure_with_m3_hours == Decimal("0.000000")
        assert rec.benefit_b == Decimal("1.000000")
        # R_a = 0.7 * 1.0 - 0.3 * 0.5 = 0.550000
        assert rec.reward_r == Decimal("0.550000")

    def test_unreliable_counterfactual_skips_feedback_without_inventing_reward(self):
        """If action A1 relocates 10 BOX from A -> F at h=2, and action A2 relocates those exact 10 BOX
        from F -> B at h=4 (when F started empty), then removing A1 alone makes A2 fail with NegativeStockError!
        evaluate_action_rewards must NOT invent a synthetic reward for A1: it marks counterfactual_reliable=False
        and omits A1 from RouteUsageSample aggregation while still evaluating reliable action A2 cleanly.
        """
        layout = _learning_test_layout()
        inv = Inventory(layout, [InventoryRecord("BOX", "A", 98)])  # F starts at 0
        events = [InventoryEvent("E-IN", _h(6), EventType.INBOUND, "BOX", "A", 5)]
        p_input = PlanningInput.from_inventory(inv, events)
        win = EpisodeWindow.for_hours(T0, 48)

        chained_plan = CandidatePlan(
            strategy_name="manual_chain",
            status=PlanStatus.FEASIBLE,
            relocations=(
                RelocationAction("REL-1", _h(2), "BOX", "A", "F", 10, "R-AF"),
                RelocationAction("REL-2", _h(4), "BOX", "F", "B", 10, "R-FB"),
            ),
        )
        evaluation = evaluate_plan(p_input, chained_plan)
        assert evaluation.is_valid

        records, samples = evaluate_action_rewards(p_input, evaluation, win)
        assert len(records) == 2
        r1, r2 = records
        assert r1.action_id == "REL-1"
        assert not r1.counterfactual_reliable
        assert r1.reward_r is None
        assert "only 0 available" in r1.skipped_reason

        assert r2.action_id == "REL-2"
        assert r2.counterfactual_reliable
        assert r2.reward_r is not None

        # Only REL-2 emitted a RouteUsageSample; R-AF received no invented feedback
        assert [s.route_id for s in samples] == ["R-FB"]


class TestEpisodeLifecyclePersistenceResetAndAggregation:
    def test_volume_weighted_route_aggregation_and_single_post_episode_update(self):
        """Two waves in one episode both use R-AF with different volumes and rewards.
        Network snapshot remains frozen throughout planning/evaluation, updates ONCE at episode end
        using volume-weighted reward, and leaves unused routes at reward=0.
        """
        layout = _learning_test_layout()
        inv = Inventory(
            layout,
            [
                InventoryRecord("BOX", "A", 95),
                InventoryRecord("BOX", "B", 60),
            ],
        )
        # Wave 1 at h=4 (+10 BOX -> 10 m³ via R-AF, relieves 44 h of pressure)
        # Wave 2 at h=40 (+30 BOX -> 30 m³ via R-AF, relieves 8 h of pressure)
        events = [
            InventoryEvent("W1", _h(4), EventType.INBOUND, "BOX", "A", 10),
            InventoryEvent("W2", _h(40), EventType.INBOUND, "BOX", "A", 30),
        ]
        p_input = PlanningInput.from_inventory(inv, events)
        win = EpisodeWindow.for_hours(T0, 48)
        net = AdaptiveNetwork(
            layout,
            initial_conductances={"R-AF": Decimal("1.0"), "R-FB": Decimal("2.0")},
        )
        snap_before = net.snapshot()
        assert net.episode_index == 0

        ep_res = run_episode(
            p_input,
            network=net,
            window=win,
            reward_config=RewardConfig(vd_reference_m4=Decimal("2000")),
            learning_enabled=True,
        )

        # Exactly one conductance update occurred
        assert net.episode_index == 1
        assert ep_res.conductance_updated
        assert ep_res.conductance_before == snap_before
        assert ep_res.conductance_after == net.snapshot()

        # Both actions used R-AF (10 m³ and 30 m³ -> total 40 m³)
        assert len(ep_res.action_rewards) == 2
        fb = ep_res.route_feedback["R-AF"]
        assert fb.usage_count == 2
        assert fb.total_volume_m3 == Decimal("40")
        r1, r2 = ep_res.action_rewards[0].reward_r, ep_res.action_rewards[1].reward_r
        assert r1 is not None and r2 is not None
        expected_weighted = ((Decimal("10") * r1 + Decimal("30") * r2) / Decimal("40")).quantize(
            Decimal("0.000001")
        )
        assert fb.weighted_reward == expected_weighted

        # Unused route R-FB (started at 2.0, C0=1.0) received reward=0 -> relaxed to 1 + 0.9*(2 - 1) = 1.9
        assert net.conductance("R-FB") == Decimal("1.900000")

    def test_controlled_learning_experiment_persistence_vs_reset_and_pressure_reduction(self):
        """End-to-end 48-hour benchmark verification:
        - Starting inventory is reset identically every episode (never mutated).
        - Learning arm persists conductance across episodes and switches away from high-pressure R-AF to R-AB,
          cutting 48h warehouse pressure from 1939.20 to 543.12 m³-hours.
        - No-learning control resets conductance to C0 every episode (conductance_before == C0, conductance_updated == False)
          and reproduces Episode 1 identically on every episode.
        - CostAwareStrategy produces identical baseline KPIs on every episode.
        - Zero constraint violations and exact inventory conservation across all episodes and arms.
        """
        p_input, win = adaptive_learning_48h_scenario(LEARNING_DEFAULT_SEED)
        initial_quantities = dict(p_input.snapshot.quantities)

        exp = run_learning_experiment(p_input, num_episodes=4, window=win)
        assert exp.num_episodes == 4
        assert exp.window.duration_hours == Decimal("48.000000")

        # Snapshot untouched
        assert dict(p_input.snapshot.quantities) == initial_quantities

        ep1_learn = exp.learning_episodes[0]
        ep4_learn = exp.learning_episodes[-1]
        assert ep1_learn.pressure is not None and ep4_learn.pressure is not None

        # Episode 1: all three arms start at uniform conductance 1.0 -> identical pressure & KPIs
        assert (
            ep1_learn.pressure.total_pressure_m3_hours
            == exp.no_learning_episodes[0].pressure.total_pressure_m3_hours  # type: ignore[union-attr]
            == exp.cost_aware_episodes[0].pressure.total_pressure_m3_hours  # type: ignore[union-attr]
        )
        assert ep1_learn.evaluation.kpis == exp.cost_aware_episodes[0].evaluation.kpis

        # By Episode 2..4, learning arm reduces 48h pressure substantially below CostAware and no-learning control
        assert ep4_learn.pressure.total_pressure_m3_hours < ep1_learn.pressure.total_pressure_m3_hours
        assert (
            ep4_learn.pressure.total_pressure_m3_hours
            < exp.cost_aware_episodes[-1].pressure.total_pressure_m3_hours  # type: ignore[union-attr]
        )

        # Verify conductance persistence in learning arm vs strict reset in control arm
        for i in range(4):
            learn_ep = exp.learning_episodes[i]
            ctrl_ep = exp.no_learning_episodes[i]
            cost_ep = exp.cost_aware_episodes[i]

            assert learn_ep.conductance_updated
            assert learn_ep.conductance_before is not None
            assert learn_ep.conductance_after is not None
            assert learn_ep.conductance_before.episode_index == i
            assert learn_ep.conductance_after.episode_index == i + 1
            if i > 0:
                assert learn_ep.conductance_before == exp.learning_episodes[i - 1].conductance_after

            # Control arm resets every episode to episode_index=0 and all C=1.0
            assert not ctrl_ep.conductance_updated
            assert ctrl_ep.conductance_before is not None
            assert ctrl_ep.conductance_before.episode_index == 0
            assert all(c == Decimal("1.0") for c in ctrl_ep.conductance_before.conductances.values())
            assert ctrl_ep.conductance_after == ctrl_ep.conductance_before
            assert ctrl_ep.evaluation.kpis == exp.no_learning_episodes[0].evaluation.kpis

            # CostAware arm has no conductance state and is stationary across episodes
            assert not cost_ep.conductance_updated
            assert cost_ep.evaluation.kpis == exp.cost_aware_episodes[0].evaluation.kpis

            # Safety & conservation across every single episode in every arm
            for arm_ep in (learn_ep, ctrl_ep, cost_ep):
                assert arm_ep.evaluation.is_valid
                assert arm_ep.evaluation.kpis.constraint_violation_count == 0
                assert arm_ep.evaluation.kpis.unresolved_overflow_m3 == Decimal(0)
                _assert_conserved(p_input, arm_ep.evaluation)

    def test_blocked_routes_and_safety_preserved_across_multi_episode_learning(self):
        """Blocked routes remain excluded across all episodes and decay toward C0 without receiving feedback."""
        layout = _learning_test_layout()
        inv = Inventory(layout, [InventoryRecord("BOX", "A", 90)])
        events = [InventoryEvent("E1", _h(6), EventType.INBOUND, "BOX", "A", 20)]
        p_input = PlanningInput.from_inventory(inv, events, blocked_route_ids=["R-AF"])
        win = EpisodeWindow.for_hours(T0, 48)

        exp = run_learning_experiment(
            p_input,
            num_episodes=3,
            window=win,
            initial_conductances={"R-AF": Decimal("4.0"), "R-AC": Decimal("4.0")},
        )
        for ep in exp.learning_episodes:
            assert ep.evaluation.is_valid
            assert all(dp.route_id == "R-AB" for dp in ep.evaluation.plan.direct_putaways)
            assert "R-AF" not in ep.route_feedback
            assert "R-AC" not in ep.route_feedback
            # Physical travel distance reported for R-AB is always physical 42 m
            assert ep.evaluation.kpis.total_travel_distance_m == Decimal("42")

        # Blocked R-AF relaxed 3 times toward C0=1.0: 4.0 -> 3.7 -> 3.43 -> 3.187
        assert exp.final_network_snapshot.conductance("R-AF") == Decimal("3.187000")

    def test_experiment_and_cli_are_deterministic(self, capsys):
        p1, w1 = adaptive_learning_48h_scenario(11)
        p2, w2 = adaptive_learning_48h_scenario(11)
        assert run_learning_experiment(p1, num_episodes=4, window=w1) == run_learning_experiment(
            p2, num_episodes=4, window=w2
        )

        assert main(["experiment", "--episodes", "3", "--seed", "11"]) == 0
        out1 = capsys.readouterr().out
        assert "MycoSpace 48h Controlled Learning Experiment" in out1
        assert "mycospace_learn" in out1 and "mycospace_ctrl" in out1 and "cost_aware" in out1
        assert "543.12" in out1

        assert main(["experiment", "--episodes", "3", "--seed", "11"]) == 0
        out2 = capsys.readouterr().out
        assert _strip_runtime_col(out1) == _strip_runtime_col(out2)


def _strip_runtime_col(cli_output: str) -> list[str]:
    """Compare CLI experiment tables deterministically while ignoring wall-clock Time(ms) column."""
    cleaned: list[str] = []
    for line in cli_output.splitlines():
        if "mycospace_learn" in line or "mycospace_ctrl" in line or "cost_aware" in line:
            cleaned.append(line.rsplit(None, 1)[0])
        else:
            cleaned.append(line)
    return cleaned


class TestChangingWarehouseConditionsSequence:
    """Validation of the 5-episode changing-conditions sequence:
    1. Normal demand -> 2. Zone A surge -> 3. Zone F surge -> 4. Route R-AB blocked -> 5. Route R-AB restored.
    """

    def test_five_episode_changing_conditions_benchmark(self):
        specs = changing_conditions_5ep_scenarios(LEARNING_DEFAULT_SEED)
        assert [s.name for s in specs] == [
            "ep1_normal_demand",
            "ep2_zone_a_surge",
            "ep3_zone_f_surge",
            "ep4_route_r_ab_blocked",
            "ep5_route_r_ab_restored",
        ]

        # Capture initial snapshots of every scenario to prove per-episode inventory reset & immutability
        initial_snapshots = [dict(s.planning_input.snapshot.quantities) for s in specs]
        represented_routes = set(specs[0].planning_input.layout.routes.keys())
        assert "R-AB" in represented_routes and "R-AF" in represented_routes and "R-FB" in represented_routes

        res = run_scenario_sequence_experiment(specs)
        assert res.num_episodes == 5
        assert res.scenario_names == tuple(s.name for s in specs)

        # Every scenario's starting snapshot remained completely untouched
        for idx, spec in enumerate(specs):
            assert dict(spec.planning_input.snapshot.quantities) == initial_snapshots[idx]

        # Check controlled comparison invariants across all 5 episodes
        for i, spec in enumerate(specs):
            learn_ep = res.learning_episodes[i]
            ctrl_ep = res.no_learning_episodes[i]
            cost_ep = res.cost_aware_episodes[i]

            assert learn_ep.scenario_name == ctrl_ep.scenario_name == cost_ep.scenario_name == spec.name
            assert learn_ep.window == ctrl_ep.window == cost_ep.window == spec.window

            # Conductance persistence in learning arm vs strict reset in control arm
            assert learn_ep.conductance_before is not None and learn_ep.conductance_after is not None
            assert learn_ep.conductance_updated
            assert learn_ep.conductance_before.episode_index == i
            assert learn_ep.conductance_after.episode_index == i + 1
            if i > 0:
                assert learn_ep.conductance_before == res.learning_episodes[i - 1].conductance_after

            assert ctrl_ep.conductance_before is not None and ctrl_ep.conductance_after is not None
            assert not ctrl_ep.conductance_updated
            assert ctrl_ep.conductance_before.episode_index == 0
            assert all(c == Decimal("1.0") for c in ctrl_ep.conductance_before.conductances.values())
            assert ctrl_ep.conductance_after == ctrl_ep.conductance_before

            # At uniform C=1.0, no-learning control matches CostAwareStrategy on every single episode
            assert ctrl_ep.evaluation.kpis == cost_ep.evaluation.kpis
            assert ctrl_ep.pressure == cost_ep.pressure

            # Metrics, runtime, physical KPIs, conservation, and safety on all arms
            for arm_ep in (learn_ep, ctrl_ep, cost_ep):
                assert arm_ep.evaluation.is_valid
                assert arm_ep.evaluation.kpis.constraint_violation_count == 0
                assert arm_ep.evaluation.kpis.unresolved_overflow_m3 == Decimal(0)
                assert arm_ep.pressure is not None
                assert arm_ep.runtime_ms >= Decimal(0)
                _assert_conserved(spec.planning_input, arm_ep.evaluation)
                for dp in arm_ep.evaluation.plan.direct_putaways:
                    assert dp.route_id in represented_routes
                for rel in arm_ep.evaluation.plan.relocations:
                    assert rel.route_id in represented_routes

        # Episode 1: Normal demand -> NO_MOVE across all three arms, conductances remain 1.0
        ep1 = res.learning_episodes[0]
        assert ep1.evaluation.plan.status is PlanStatus.NO_MOVE
        assert ep1.total_moved_volume_m3 == Decimal(0)
        assert ep1.pressure.total_pressure_m3_hours == Decimal(0)  # type: ignore[union-attr]
        assert ep1.conductance_after.conductance("R-AB") == Decimal("1.000000")  # type: ignore[union-attr]

        # Episode 2: Zone A surge -> R-AB is reinforced (> 1.0), R-AF is slightly attenuated (< 1.0)
        ep2 = res.learning_episodes[1]
        assert ep2.evaluation.plan.status is PlanStatus.FEASIBLE
        assert ep2.conductance_after.conductance("R-AB") > Decimal("1.0")  # type: ignore[union-attr]
        assert ep2.conductance_after.conductance("R-AF") < Decimal("1.0")  # type: ignore[union-attr]

        # Episode 3: Zone F surge -> R-FB is selected and reinforced (> 1.0), while unused R-AB relaxes slightly toward 1.0
        ep3 = res.learning_episodes[2]
        assert ep3.evaluation.plan.status is PlanStatus.FEASIBLE
        ep3_routes = {dp.route_id for dp in ep3.evaluation.plan.direct_putaways}
        assert "R-FB" in ep3_routes
        assert ep3.conductance_after.conductance("R-FB") > Decimal("1.0")  # type: ignore[union-attr]
        assert Decimal("1.0") < ep3.conductance_after.conductance("R-AB") < ep2.conductance_after.conductance("R-AB")  # type: ignore[union-attr]

        # Episode 4: Route R-AB is BLOCKED despite holding higher conductance than R-AF!
        ep4 = res.learning_episodes[3]
        assert specs[3].planning_input.blocked_route_ids == frozenset({"R-AB"})
        assert ep4.conductance_before.conductance("R-AB") > ep4.conductance_before.conductance("R-AF")  # type: ignore[union-attr]
        ep4_routes = {dp.route_id for dp in ep4.evaluation.plan.direct_putaways} | {
            r.route_id for r in ep4.evaluation.plan.relocations
        }
        assert "R-AB" not in ep4_routes
        assert ep4_routes == {"R-AF"}
        assert "R-AB" not in ep4.route_feedback

        # Episode 5: Route R-AB becomes available again!
        # Learning arm immediately re-selects R-AB using preserved conductance, cutting pressure vs Ctrl and CostAware!
        ep5_learn = res.learning_episodes[4]
        ep5_ctrl = res.no_learning_episodes[4]
        ep5_cost = res.cost_aware_episodes[4]
        assert specs[4].planning_input.blocked_route_ids == frozenset()
        ep5_learn_routes = [dp.route_id for dp in ep5_learn.evaluation.plan.direct_putaways]
        ep5_ctrl_routes = [dp.route_id for dp in ep5_ctrl.evaluation.plan.direct_putaways]
        assert all(rid == "R-AB" for rid in ep5_learn_routes)
        assert "R-AF" in ep5_ctrl_routes
        assert ep5_learn.pressure.total_pressure_m3_hours < ep5_ctrl.pressure.total_pressure_m3_hours  # type: ignore[union-attr]
        assert ep5_learn.pressure.total_pressure_m3_hours < ep5_cost.pressure.total_pressure_m3_hours  # type: ignore[union-attr]

    def test_sequence_determinism_validation_and_cli_changing_mode(self, capsys):
        r1 = run_scenario_sequence_experiment(changing_conditions_5ep_scenarios(11))
        r2 = run_scenario_sequence_experiment(changing_conditions_5ep_scenarios(11))
        assert r1 == r2

        with pytest.raises(ValidationError):
            run_scenario_sequence_experiment([])

        # Mismatched route graph across sequence is rejected cleanly
        s_valid = changing_conditions_5ep_scenarios(11)[0]
        other_inv = Inventory(_learning_test_layout(), [InventoryRecord("BOX", "A", 10)])
        s_mismatch = EpisodeScenarioSpec(
            "bad_layout",
            PlanningInput.from_inventory(other_inv, []),
            s_valid.window,
        )
        with pytest.raises(ValidationError):
            run_scenario_sequence_experiment([s_valid, s_mismatch])

        assert main(["experiment", "--mode", "changing", "--seed", "11"]) == 0
        out1 = capsys.readouterr().out
        assert "mode=changing" in out1
        assert "ep4_route_r_ab_blocked" in out1
        assert "ep5_route_r_ab_restored" in out1

        assert main(["experiment", "--mode", "changing", "--seed", "11"]) == 0
        out2 = capsys.readouterr().out
        assert _strip_runtime_col(out1) == _strip_runtime_col(out2)
