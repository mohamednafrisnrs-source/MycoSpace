"""Workflow tests for the three distinct read-only dashboard operations."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from streamlit.testing.v1 import AppTest

from mycospace.custom_warehouse import (
    ProductDraft,
    ZoneDraft,
    build_sample_custom_draft,
    validate_and_compile_custom_warehouse,
)
from mycospace.operations import AvailabilityStatus, check_availability, run_optimization
from mycospace.planning import PlanStatus


APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _compiled_sample():
    report = validate_and_compile_custom_warehouse(build_sample_custom_draft())
    assert report.compiled is not None
    return report.compiled


class TestAvailabilityWorkflow:
    def test_capacity_change_changes_result_and_inventory_is_never_mutated(self):
        roomy = _compiled_sample()
        before = roomy.inventory.records()
        available = check_availability(
            roomy.inventory,
            roomy.shelf_catalog,
            sku_id="SKU-AMB-01",
            quantity=10,
            target_zone_id="Z-AMB",
        )
        assert available.status is AvailabilityStatus.AVAILABLE
        assert available.zone_results[0].available_volume_m3 == Decimal("124.00")
        assert available.zone_results[0].required_volume_m3 == Decimal("12.00")
        assert available.zone_results[0].remaining_capacity_m3 == Decimal("112.00")
        assert available.zone_results[0].eligible_locations
        assert available.inventory_unchanged
        assert roomy.inventory.records() == before

        draft = build_sample_custom_draft()
        constrained = replace(
            draft,
            zones=tuple(
                ZoneDraft(z.zone_id, z.name, "280", z.storage_classes, z.warning_threshold_pct)
                if z.zone_id == "Z-AMB"
                else z
                for z in draft.zones
            ),
        )
        constrained_report = validate_and_compile_custom_warehouse(constrained)
        assert constrained_report.compiled is not None
        tight = constrained_report.compiled
        tight_before = tight.inventory.records()
        insufficient = check_availability(
            tight.inventory,
            tight.shelf_catalog,
            sku_id="SKU-AMB-01",
            quantity=10,
            target_zone_id="Z-AMB",
        )
        assert insufficient.status is AvailabilityStatus.INSUFFICIENT_CAPACITY
        assert insufficient.zone_results[0].available_volume_m3 == Decimal("4.00")
        assert insufficient.zone_results[0].remaining_capacity_m3 == Decimal("-8.00")
        assert insufficient.zone_results[0].shelf_status == "NOT_CHECKED"
        assert insufficient.inventory_unchanged
        assert tight.inventory.records() == tight_before

    def test_missing_dimensions_returns_unverified_not_a_guess(self):
        draft = build_sample_custom_draft()
        draft = replace(
            draft,
            products=(
                *draft.products,
                ProductDraft("SKU-UNKNOWN", "Unmeasured", "ambient", "0.5", "", "", "", ""),
            ),
        )
        report = validate_and_compile_custom_warehouse(draft)
        assert report.compiled is not None
        result = check_availability(
            report.compiled.inventory,
            report.compiled.shelf_catalog,
            sku_id="SKU-UNKNOWN",
            quantity=1,
            target_zone_id="Z-AMB",
        )
        assert result.status is AvailabilityStatus.UNVERIFIED
        assert result.zone_results[0].zone_capacity_sufficient
        assert result.zone_results[0].shelf_status == "UNVERIFIED"
        assert "physical item data" in result.zone_results[0].explanation

    def test_arrival_time_applies_configured_events_in_chronological_order(self):
        compiled = _compiled_sample()
        events = compiled.episode_scenarios[0].planning_input.events
        before = check_availability(
            compiled.inventory,
            compiled.shelf_catalog,
            sku_id="SKU-AMB-01",
            quantity=1,
            target_zone_id="Z-AMB",
            arrival_time=datetime(2027, 3, 1, 8, tzinfo=timezone.utc),
            scheduled_events=events,
        )
        after_surge = check_availability(
            compiled.inventory,
            compiled.shelf_catalog,
            sku_id="SKU-AMB-01",
            quantity=1,
            target_zone_id="Z-AMB",
            arrival_time=datetime(2027, 3, 1, 13, tzinfo=timezone.utc),
            scheduled_events=reversed(events),
        )
        assert before.status is AvailabilityStatus.AVAILABLE
        assert after_surge.status is AvailabilityStatus.INSUFFICIENT_CAPACITY
        assert after_surge.zone_results[0].occupied_volume_m3 > Decimal("400")
        assert compiled.inventory.occupancy("Z-AMB").occupied_m3 == Decimal("276.00")


class TestOptimizationWorkflow:
    def test_existing_strategies_no_move_and_recommendations_are_read_only(self):
        compiled = _compiled_sample()
        before = compiled.inventory.records()
        result = run_optimization(
            compiled.inventory,
            compiled.shelf_catalog,
            sku_id="SKU-AMB-01",
            quantity=1,
            target_zone_id="Z-AMB",
            arrival_time=datetime(2027, 3, 2, tzinfo=timezone.utc),
        )
        assert result.recommended_strategy is not None
        assert all(row.evaluation.plan.status is PlanStatus.NO_MOVE for row in result.strategies)
        assert all(row.evaluation.kpis.action_count == 0 for row in result.strategies)
        assert result.inventory_unchanged
        assert compiled.inventory.records() == before

        pressured = run_optimization(
            compiled.inventory,
            compiled.shelf_catalog,
            sku_id="SKU-AMB-01",
            quantity=100,
            target_zone_id="Z-AMB",
            arrival_time=datetime(2027, 3, 2, tzinfo=timezone.utc),
        )
        assert pressured.recommended_strategy is not None
        recommended = next(
            row for row in pressured.strategies if row.strategy_name == pressured.recommended_strategy
        )
        assert recommended.evaluation.plan.status is PlanStatus.FEASIBLE
        assert recommended.evaluation.kpis.action_count > 0
        assert recommended.evaluation.kpis.constraint_violation_count == 0
        assert pressured.inventory_unchanged
        assert compiled.inventory.records() == before


class TestThreeDashboardActions:
    def test_startup_and_actions_have_isolated_counters_and_results(self):
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        assert not at.exception

        availability_button = at.button(key="btn_check_availability")
        optimization_button = at.button(key="btn_run_optimization")
        simulation_button = [b for b in at.sidebar.button if b.label == "Run Simulation"][0]
        assert not availability_button.disabled
        assert optimization_button.disabled
        assert not simulation_button.disabled

        availability_button.click().run()
        assert not at.exception
        assert at.session_state["availability_counter"] == 1
        assert at.session_state["availability_result"] is not None
        assert at.session_state["availability_result"].inventory_unchanged
        assert at.session_state["optimization_counter"] == 0
        assert at.session_state["run_counter"] == 0

        at.selectbox(key="ops_target_zone").set_value("A").run()
        at.number_input(key="ops_quantity").set_value(1000).run()
        at.button(key="btn_run_optimization").click().run()
        assert not at.exception
        assert at.session_state["optimization_counter"] == 1
        assert at.session_state["optimization_result"] is not None
        assert at.session_state["optimization_result"].inventory_unchanged
        assert at.session_state["availability_counter"] == 1
        assert at.session_state["run_counter"] == 0

        [b for b in at.sidebar.button if b.label == "Run Simulation"][0].click().run()
        assert not at.exception
        assert at.session_state["run_counter"] == 1
        assert at.session_state["availability_counter"] == 1
        assert at.session_state["optimization_counter"] == 1
