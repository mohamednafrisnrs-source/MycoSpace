"""Phase 4 tests: thin UI adapter consistency and Streamlit AppTest behavioral verification."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from mycospace import (
    PlanStatus,
    ValidationError,
    run_learning_experiment,
    run_scenario_sequence_experiment,
)
from mycospace.scenarios import (
    LEARNING_DEFAULT_SEED,
    adaptive_learning_48h_scenario,
    changing_conditions_5ep_scenarios,
)
from mycospace.shelf_identification import (
    SYNTHETIC_CATALOG_LABEL,
    WarehouseShelfCatalog,
    build_synthetic_shelf_catalog,
)
from mycospace.synthetic import build_synthetic_inventory
from mycospace.ui_adapter import (
    ExperimentRequest,
    available_route_choices,
    build_zone_overview,
    execute_dashboard_experiment,
    extract_comparison_rows,
    extract_conductance_history,
    extract_decision_details,
    extract_episode_routes,
    extract_shelf_identification,
)

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class TestUIAdapterBackendConsistency:
    def test_six_zone_overview_matches_synthetic_inventory(self):
        inv = build_synthetic_inventory(LEARNING_DEFAULT_SEED)
        rows = build_zone_overview(LEARNING_DEFAULT_SEED, Decimal("95"))
        assert [r.zone_id for r in rows] == ["A", "B", "C", "D", "E", "F"]
        for r in rows:
            occ = inv.occupancy(r.zone_id)
            assert r.occupied_m3 == occ.occupied_m3
            assert r.capacity_m3 == occ.capacity_m3
            assert r.free_m3 == occ.free_m3
            assert r.planning_ceiling_m3 == occ.capacity_m3 * Decimal("0.95")
            assert r.status == "NORMAL"

        # Lowering planning threshold to 55% flags zones above 55% utilization as WARNING
        low_rows = build_zone_overview(LEARNING_DEFAULT_SEED, Decimal("55"))
        assert any(r.status == "WARNING" for r in low_rows)

    def test_invalid_experiment_requests_rejected(self):
        with pytest.raises(ValidationError):
            ExperimentRequest(mode="unknown")
        with pytest.raises(ValidationError):
            ExperimentRequest(seed=-1)
        with pytest.raises(ValidationError):
            ExperimentRequest(num_episodes=0)
        with pytest.raises(ValidationError):
            ExperimentRequest(threshold_pct=Decimal("40"))
        with pytest.raises(ValidationError):
            ExperimentRequest(min_conductance=Decimal("2.0"), max_conductance=Decimal("1.0"))
        with pytest.raises(ValidationError):
            ExperimentRequest(vd_reference_m4=Decimal("0"))

    def test_changing_mode_matches_backend_sequence_experiment_exactly(self):
        req = ExperimentRequest(mode="changing", seed=11)
        bundle = execute_dashboard_experiment(req)
        direct_backend = run_scenario_sequence_experiment(changing_conditions_5ep_scenarios(11))

        assert bundle.experiment == direct_backend
        comp_rows = extract_comparison_rows(bundle)
        assert len(comp_rows) == 15  # 5 episodes x 3 arms

        # Episode 5 learning arm pressure (543.12) < Cost-Aware & Control (1939.20)
        ep5_by_arm = {r.arm_key: r for r in comp_rows if r.episode_number == 5}
        assert ep5_by_arm["mycospace_learn"].pressure_m3_hours == Decimal("543.120000")
        assert ep5_by_arm["mycospace_ctrl"].pressure_m3_hours == Decimal("1939.200000")
        assert ep5_by_arm["cost_aware"].pressure_m3_hours == Decimal("1939.200000")
        assert all(r.safety_violations == 0 for r in comp_rows)

    def test_stationary_mode_matches_backend_learning_experiment_exactly(self):
        req = ExperimentRequest(mode="stationary", seed=11, num_episodes=4)
        bundle = execute_dashboard_experiment(req)
        pi, win = adaptive_learning_48h_scenario(11)
        direct_backend = run_learning_experiment(pi, num_episodes=4, window=win)

        assert bundle.experiment == direct_backend

    def test_physical_and_effective_distances_never_confused_and_blocked_routes_marked(self):
        req = ExperimentRequest(mode="changing", seed=11)
        bundle = execute_dashboard_experiment(req)

        # Episode 4 (index 3) blocks R-AB
        ep4_routes = {r.route_id: r for r in extract_episode_routes(bundle, 3)}
        r_ab_ep4 = ep4_routes["R-AB"]
        assert r_ab_ep4.is_blocked
        assert r_ab_ep4.physical_distance_m == Decimal("44")
        assert r_ab_ep4.effective_distance_before_m is None
        assert r_ab_ep4.effective_distance_after_m is None

        # Episode 5 (index 4) restores R-AB (C > 1.0 -> effective < physical, while physical stays 44 m)
        ep5_routes = {r.route_id: r for r in extract_episode_routes(bundle, 4)}
        r_ab_ep5 = ep5_routes["R-AB"]
        assert not r_ab_ep5.is_blocked
        assert r_ab_ep5.physical_distance_m == Decimal("44")
        assert r_ab_ep5.conductance_after > Decimal("1.0")
        assert r_ab_ep5.effective_distance_after_m is not None
        assert r_ab_ep5.effective_distance_after_m < r_ab_ep5.physical_distance_m

        # Decision details in Ep 5 strictly report unscaled physical route distance (44 m)
        status, _, violations, actions = extract_decision_details(bundle, "mycospace_learn", 4)
        assert status is PlanStatus.FEASIBLE
        assert not violations
        assert len(actions) >= 1
        assert all(a.route_id == "R-AB" for a in actions)
        assert all(a.physical_route_distance_m == Decimal("44") for a in actions)
        assert all(a.physical_volume_distance_m4 == a.volume_m3 * Decimal("44") for a in actions)

    def test_no_move_and_infeasible_outcomes_and_conductance_history(self):
        # Ep 1 of changing mode is NO_MOVE
        bundle = execute_dashboard_experiment(ExperimentRequest(mode="changing", seed=11))
        st_ep1, _, _, acts_ep1 = extract_decision_details(bundle, "mycospace_learn", 0)
        assert st_ep1 is PlanStatus.NO_MOVE
        assert acts_ep1 == ()

        # Blocking both R-AB and R-AF in stationary mode makes Zone A surge INFEASIBLE
        infeas_bundle = execute_dashboard_experiment(
            ExperimentRequest(
                mode="stationary",
                seed=11,
                num_episodes=1,
                extra_blocked_route_ids=frozenset({"R-AB", "R-AF"}),
            )
        )
        st_inf, notes_inf, viol_inf, _ = extract_decision_details(
            infeas_bundle, "mycospace_learn", 0
        )
        assert st_inf is PlanStatus.INFEASIBLE
        assert len(notes_inf) >= 1
        assert viol_inf == ()

        # History contains Step 0 + Steps 1..5 for changed routes
        hist = extract_conductance_history(bundle, only_changed_routes=True)
        steps_for_rab = [p for p in hist if p.route_id == "R-AB"]
        assert [p.episode_step for p in steps_for_rab] == [0, 1, 2, 3, 4, 5]
        assert len(available_route_choices(11)) == 12

    def test_shelf_identification_adapter_covers_assigned_no_shelf_unverified_and_skipped(self):
        bundle = execute_dashboard_experiment(ExperimentRequest(mode="changing", seed=11))

        # 1. Episode 5 (index 4): FEASIBLE -> 3 ASSIGNED actions into distinct Zone B shelves
        ep5_view = extract_shelf_identification(bundle, "mycospace_learn", 4)
        assert ep5_view.plan_status is PlanStatus.FEASIBLE
        assert ep5_view.identification_executed
        assert ep5_view.overall_status == "ASSIGNED"
        assert ep5_view.assigned_count == 3
        assert ep5_view.is_synthetic_shelf_data
        assert ep5_view.catalog_label == SYNTHETIC_CATALOG_LABEL
        assert len({r.shelf_id for r in ep5_view.rows}) == 3
        assert all(r.location_path.startswith("Zone B → ZB-R") for r in ep5_view.rows)

        # 2. Episode 3 (index 2): Zone plan is FEASIBLE, yet shelf fit is NO_SUITABLE_SHELF
        ep3_view = extract_shelf_identification(bundle, "mycospace_learn", 2)
        assert ep3_view.plan_status is PlanStatus.FEASIBLE
        assert ep3_view.identification_executed
        assert ep3_view.overall_status == "NO_SUITABLE_SHELF"
        assert ep3_view.no_suitable_shelf_count == 1
        assert ep3_view.rows[0].status == "NO_SUITABLE_SHELF"
        assert ep3_view.rows[0].shelf_id == "—"

        # 3. Episode 1 (index 0): NO_MOVE -> SKIPPED_NON_FEASIBLE
        ep1_view = extract_shelf_identification(bundle, "mycospace_learn", 0)
        assert ep1_view.plan_status is PlanStatus.NO_MOVE
        assert not ep1_view.identification_executed
        assert ep1_view.overall_status == "SKIPPED_NON_FEASIBLE"
        assert ep1_view.rows == ()

        # 4. INFEASIBLE plan -> SKIPPED_NON_FEASIBLE
        infeas_bundle = execute_dashboard_experiment(
            ExperimentRequest(
                mode="stationary",
                seed=11,
                num_episodes=1,
                extra_blocked_route_ids=frozenset({"R-AB", "R-AF"}),
            )
        )
        inf_view = extract_shelf_identification(infeas_bundle, "mycospace_learn", 0)
        assert inf_view.plan_status is PlanStatus.INFEASIBLE
        assert not inf_view.identification_executed
        assert inf_view.overall_status == "SKIPPED_NON_FEASIBLE"

        # 5. Missing physical item specs -> explicit UNVERIFIED (never invents placement)
        ep5_snap = bundle.scenarios[4].planning_input.snapshot
        full_cat = build_synthetic_shelf_catalog(ep5_snap, seed=11)
        cat_missing_specs = WarehouseShelfCatalog.build(
            full_cat.racks.values(),
            item_specs=(),
            layout=ep5_snap.layout,
        )
        unv_view = extract_shelf_identification(
            bundle, "mycospace_learn", 4, catalog=cat_missing_specs
        )
        assert unv_view.overall_status == "UNVERIFIED"
        assert unv_view.unverified_count == 3
        assert all(r.status == "UNVERIFIED" and r.shelf_id == "—" for r in unv_view.rows)


class TestStreamlitAppExecution:
    def test_initial_render_run_rerender_isolation_and_reset(self):
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        assert not at.exception
        assert at.session_state["run_bundle"] is None
        assert at.session_state["run_counter"] == 0

        # Click "Run Simulation" button -> executes once and populates session_state["run_bundle"]
        run_btns = [b for b in at.sidebar.button if "Run Simulation" in b.label]
        assert len(run_btns) == 1
        run_btns[0].click().run()
        assert not at.exception
        assert at.session_state["run_counter"] == 1
        bundle_after_run = at.session_state["run_bundle"]
        assert bundle_after_run is not None
        assert bundle_after_run.experiment.num_episodes == 5

        # Interact with view widgets (episode selector, arm selector, history checkbox):
        # MUST NOT re-run simulation or increment run_counter or mutate learned conductances!
        at.selectbox(key="view_network_ep").set_value(3).run()
        assert not at.exception
        assert at.session_state["run_counter"] == 1
        assert at.session_state["run_bundle"] == bundle_after_run

        at.selectbox(key="view_decision_arm").set_value("cost_aware").run()
        at.checkbox(key="view_history_only_changed").set_value(False).run()
        assert not at.exception
        assert at.session_state["run_counter"] == 1
        assert at.session_state["run_bundle"] == bundle_after_run

        # Click "Reset" -> clears run_bundle and restores defaults cleanly
        reset_btns = [b for b in at.sidebar.button if b.label == "Reset"]
        assert len(reset_btns) == 1
        reset_btns[0].click().run()
        assert not at.exception
        assert at.session_state["run_bundle"] is None
        assert at.session_state["ctrl_seed"] == LEARNING_DEFAULT_SEED
        assert at.session_state["ctrl_threshold_pct"] == "95"

    def test_stationary_mode_and_invalid_input_error_reporting(self):
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        assert not at.exception

        # Switch to stationary mode with 3 episodes and run
        at.sidebar.selectbox(key="ctrl_mode").set_value("stationary").run()
        at.sidebar.number_input(key="ctrl_episodes").set_value(3).run()
        run_btn = [b for b in at.sidebar.button if "Run Simulation" in b.label][0]
        run_btn.click().run()
        assert not at.exception
        assert at.session_state["run_bundle"].experiment.num_episodes == 3

        # Enter invalid threshold ("150") and click Run -> clear error displayed, no unhandled exception
        at.sidebar.text_input(key="ctrl_threshold_pct").set_value("150").run()
        run_btn = [b for b in at.sidebar.button if "Run Simulation" in b.label][0]
        run_btn.click().run()
        assert not at.exception
        assert at.session_state["last_error"] is not None
        assert len(at.error) >= 1

    def test_shelf_identification_tab_widgets_caching_rerun_isolation_and_reset(self):
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        assert not at.exception
        assert at.session_state["shelf_view_cache"] == {}

        # Run 5-episode Changing Conditions benchmark
        run_btn = [b for b in at.sidebar.button if "Run Simulation" in b.label][0]
        run_btn.click().run()
        assert not at.exception
        assert at.session_state["run_counter"] == 1
        assert (1, "mycospace_learn", 4) in at.session_state["shelf_view_cache"]
        cached_ep5 = at.session_state["shelf_view_cache"][(1, "mycospace_learn", 4)]
        assert cached_ep5.overall_status == "ASSIGNED"
        assert cached_ep5.assigned_count == 3

        # Unrelated UI rerun reuses exact cached ShelfIdentificationView (no duplicate reservation)
        at.checkbox(key="view_history_only_changed").set_value(False).run()
        assert not at.exception
        assert at.session_state["run_counter"] == 1
        assert at.session_state["shelf_view_cache"][(1, "mycospace_learn", 4)] is cached_ep5

        # Switch Shelf Identification tab to Episode 1 (NO_MOVE -> SKIPPED_NON_FEASIBLE)
        at.selectbox(key="view_shelf_ep").set_value(0).run()
        assert not at.exception
        assert at.session_state["shelf_view_cache"][(1, "mycospace_learn", 0)].overall_status == (
            "SKIPPED_NON_FEASIBLE"
        )

        # Switch Shelf Identification tab to Episode 3 (Zone FEASIBLE -> NO_SUITABLE_SHELF)
        at.selectbox(key="view_shelf_ep").set_value(2).run()
        assert not at.exception
        assert at.session_state["shelf_view_cache"][(1, "mycospace_learn", 2)].overall_status == (
            "NO_SUITABLE_SHELF"
        )

        # Switch strategy arm in Shelf Identification tab
        at.selectbox(key="view_shelf_arm").set_value("cost_aware").run()
        assert not at.exception
        assert at.session_state["run_counter"] == 1
        assert (1, "cost_aware", 2) in at.session_state["shelf_view_cache"]

        # Re-running with fewer episodes (1 episode stationary) clamps view_shelf_ep safely and clears old cache
        at.sidebar.selectbox(key="ctrl_mode").set_value("stationary").run()
        at.sidebar.number_input(key="ctrl_episodes").set_value(1).run()
        run_btn = [b for b in at.sidebar.button if "Run Simulation" in b.label][0]
        run_btn.click().run()
        assert not at.exception
        assert at.session_state["run_counter"] == 2
        assert (1, "mycospace_learn", 4) not in at.session_state["shelf_view_cache"]
        assert (2, "cost_aware", 0) in at.session_state["shelf_view_cache"]

        # Reset clears shelf_view_cache cleanly
        reset_btn = [b for b in at.sidebar.button if b.label == "Reset"][0]
        reset_btn.click().run()
        assert not at.exception
        assert at.session_state["run_bundle"] is None
        assert at.session_state["shelf_view_cache"] == {}
