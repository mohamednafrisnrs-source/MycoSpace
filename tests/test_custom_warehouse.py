"""Phase 5 tests: Custom Warehouse Configuration, Product Catalog, CSV Import/Export, and UI Isolation."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
import io
import json
from pathlib import Path
import zipfile

from streamlit.testing.v1 import AppTest

from mycospace.custom_warehouse import (
    CustomWarehouseConfigDraft,
    EventDraft,
    InventoryDraft,
    ProductDraft,
    RouteDraft,
    ShelfDraft,
    WarehouseEnvelopeDraft,
    ZoneDraft,
    build_csv_templates,
    build_sample_custom_draft,
    export_custom_warehouse_csvs,
    export_custom_warehouse_zip,
    parse_and_validate_csv_uploads,
    validate_and_compile_custom_warehouse,
)
from mycospace.ui_adapter import (
    ExperimentRequest,
    execute_custom_dashboard_experiment,
    execute_dashboard_experiment,
    extract_comparison_rows,
    extract_shelf_identification,
)

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class TestCustomWarehouseValidationAndPhysicalRules:
    def test_gross_volume_vs_usable_capacity_and_parent_child_checks(self):
        sample = build_sample_custom_draft()
        report = validate_and_compile_custom_warehouse(sample)
        assert report.is_valid
        assert report.is_simulation_ready
        assert report.gross_volume_m3 == Decimal("15000.000")  # 50 * 30 * 10
        assert report.usable_zone_capacity_m3 == Decimal("1500")  # 400 + 600 + 300 + 200
        assert report.non_storage_volume_m3 == Decimal("13500.000")
        assert report.usable_shelf_capacity_m3 == Decimal("720")

        # 1. Zone usable capacity exceeding gross building volume is rejected
        tiny_building = replace(
            sample,
            envelope=WarehouseEnvelopeDraft("Tiny Box", "10.0", "10.0", "10.0"),  # 1000 m³ < 1500 m³
        )
        rep_tiny = validate_and_compile_custom_warehouse(tiny_building)
        assert not rep_tiny.is_valid
        assert not rep_tiny.is_simulation_ready
        assert any(i.table == "envelope" and "exceeds gross" in i.message for i in rep_tiny.issues)

        # 2. Shelf capacities exceeding parent zone usable capacity rejected
        over_shelves = replace(
            sample,
            shelves=(
                *sample.shelves,
                ShelfDraft(
                    "ZCLD-R1-S2",
                    "ZCLD-R1",
                    "Z-CLD",
                    "2",
                    "6.0",
                    "2.0",
                    "2.0",
                    "150",  # 80 + 150 = 230 > Z-CLD 200 m³
                    "16000",
                    "chilled",
                ),
            ),
        )
        rep_sh_cap = validate_and_compile_custom_warehouse(over_shelves)
        assert not rep_sh_cap.is_valid
        assert any("exceeding zone usable capacity" in i.message for i in rep_sh_cap.issues)

        # 3. Rack spanning two different zones & shelf allowing unsupported storage class rejected
        bad_hierarchy = replace(
            sample,
            shelves=(
                *sample.shelves,
                ShelfDraft(
                    "BAD-SH-1",
                    "ZAMB-R1",  # ZAMB-R1 already belongs to Z-AMB!
                    "Z-BLK",
                    "3",
                    "5.0",
                    "2.0",
                    "2.0",
                    "50",
                    "5000",
                    "hazmat",  # Z-BLK only supports ambient|bulk!
                ),
            ),
        )
        rep_hier = validate_and_compile_custom_warehouse(bad_hierarchy)
        assert not rep_hier.is_valid
        fields = {(i.table, i.field) for i in rep_hier.issues}
        assert ("shelves", "rack_id") in fields
        assert ("shelves", "allowed_storage_classes") in fields

    def test_invalid_measurements_duplicates_and_bad_references_rejected(self):
        bad_draft = CustomWarehouseConfigDraft(
            envelope=WarehouseEnvelopeDraft("", "-10", "0", "abc"),
            zones=(
                ZoneDraft("Z1", "Zone 1", "100", "ambient", "95"),
                ZoneDraft("Z1", "Duplicate Zone", "-50", "unknown_class", "120"),
            ),
            routes=(
                RouteDraft("R1", "Z1", "Z1", "15"),  # self-loop
                RouteDraft("R2", "Z1", "Z-MISSING", "0"),
            ),
            products=(
                ProductDraft("P1", "Prod 1", "ambient", "1.0", "1.0", "", "1.0", "-5", "P1"),
            ),
            inventory=(
                InventoryDraft("P-MISSING", "Z1", "-3", "SH-MISSING"),
            ),
            events=(
                EventDraft("E1", "not-a-timestamp", "teleport", "P1", "Z1", "0", "", "1"),
            ),
        )
        rep = validate_and_compile_custom_warehouse(bad_draft)
        assert not rep.is_valid
        assert rep.compiled is None
        tables_flagged = {i.table for i in rep.issues}
        assert {"envelope", "zones", "routes", "products", "inventory", "events"}.issubset(
            tables_flagged
        )

    def test_product_catalog_shelf_fit_and_incompatible_initial_stock_checks(self):
        sample = build_sample_custom_draft()
        # Add an oversized SKU (height 3.5m > all shelves) and an unverified SKU (no dims/weight)
        extended = replace(
            sample,
            products=(
                *sample.products,
                ProductDraft(
                    "SKU-TALL", "Tall Machinery", "ambient", "2.0", "1.0", "1.0", "3.50", "300"
                ),
                ProductDraft("SKU-UNVER", "Unmeasured Box", "ambient", "0.50", "", "", "", ""),
            ),
        )
        rep = validate_and_compile_custom_warehouse(extended)
        assert rep.is_valid
        assert rep.sku_shelf_fit["SKU-AMB-01"].status_label == "FITS"
        assert len(rep.sku_shelf_fit["SKU-AMB-01"].fitting_shelf_ids) >= 2
        assert rep.sku_shelf_fit["SKU-TALL"].status_label == "NO_SHELF_FIT"
        assert rep.sku_shelf_fit["SKU-UNVER"].status_label == "UNVERIFIED_SPECS"

        # Assigning SKU-TALL or CHILLED SKU onto ambient shelf ZAMB-R1-S1 in opening inventory must fail
        bad_stock = replace(
            extended,
            inventory=(
                *extended.inventory,
                InventoryDraft("SKU-TALL", "Z-AMB", "2", "ZAMB-R1-S1"),
                InventoryDraft("SKU-CLD-01", "Z-CLD", "5", "ZAMB-R1-S1"),  # wrong zone's shelf
            ),
        )
        rep_bad_stock = validate_and_compile_custom_warehouse(bad_stock)
        assert not rep_bad_stock.is_valid
        assert any("unit dimensions exceed clear opening" in i.message for i in rep_bad_stock.issues)
        assert any("belongs to zone 'Z-AMB'" in i.message for i in rep_bad_stock.issues)

    def test_outbound_negative_stock_event_caught_before_simulation(self):
        sample = build_sample_custom_draft()
        bad_events = replace(
            sample,
            events=(
                EventDraft(
                    "EV-OVERDRAW",
                    "2027-03-01T08:00:00Z",
                    "outbound",
                    "SKU-CLD-01",
                    "Z-CLD",
                    "9999",  # Z-CLD only has 80 units on ZCLD-R1-S1 (and 0 unshelved)!
                ),
            ),
        )
        rep = validate_and_compile_custom_warehouse(bad_events)
        assert not rep.is_valid
        assert rep.compiled is None


class TestCsvImportExportAndAtomicRejection:
    def test_templates_roundtrip_and_zip_export(self):
        templates = build_csv_templates()
        assert set(templates.keys()) == {
            "zones.csv",
            "routes.csv",
            "shelves.csv",
            "products.csv",
            "inventory.csv",
            "events.csv",
        }
        base = CustomWarehouseConfigDraft(
            envelope=WarehouseEnvelopeDraft("North Regional Hub", "50.0", "30.0", "10.0")
        )
        res = parse_and_validate_csv_uploads(
            templates, base, replace_unspecified_tables=True
        )
        assert res.is_valid
        assert res.issues == ()
        assert res.accepted_draft is not None
        assert res.validation_report is not None
        assert res.validation_report.is_simulation_ready

        # Export ZIP archive and verify contents in-memory (no disk files written)
        zip_bytes = export_custom_warehouse_zip(res.accepted_draft)
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            names = set(zf.namelist())
            assert "warehouse_envelope.json" in names
            assert set(templates.keys()).issubset(names)
            env_json = json.loads(zf.read("warehouse_envelope.json").decode("utf-8"))
            assert env_json["warehouse_name"] == "North Regional Hub"

        # Re-exporting CSVs matches imported draft cleanly
        exported = export_custom_warehouse_csvs(res.accepted_draft)
        res_reimport = parse_and_validate_csv_uploads(
            exported, res.accepted_draft, replace_unspecified_tables=True
        )
        assert res_reimport.is_valid

    def test_invalid_multi_csv_upload_never_partially_applies(self):
        original_draft = build_sample_custom_draft()
        valid_zones_csv = (
            "zone_id,name,capacity_m3,storage_classes,warning_threshold_pct\n"
            "Z-NEW-1,New Ambient,500,ambient,95\n"
            "Z-NEW-2,New Bulk,500,ambient|bulk,95\n"
        )
        # Invalid inventory CSV: negative quantity on row 1 and unknown zone on row 2
        invalid_inventory_csv = (
            "sku_id,zone_id,quantity,shelf_id\n"
            "SKU-AMB-01,Z-NEW-1,-10,\n"
            "SKU-AMB-01,Z-DOES-NOT-EXIST,20,\n"
        )
        res = parse_and_validate_csv_uploads(
            {"zones.csv": valid_zones_csv, "inventory.csv": invalid_inventory_csv},
            original_draft,
            replace_unspecified_tables=False,
        )
        assert not res.is_valid
        assert res.accepted_draft is None  # Atomic rejection: zero partial application!
        assert len(res.previews) == 2
        row_nums = {(i.table, i.row_number, i.field) for i in res.issues}
        assert ("inventory", 1, "quantity") in row_nums
        assert ("inventory", 2, "zone_id") in row_nums
        # Original draft remains completely unmutated
        assert [z.zone_id for z in original_draft.zones] == ["Z-AMB", "Z-BLK", "Z-STG", "Z-CLD"]

    def test_unrecognized_and_missing_column_csvs_rejected(self):
        res_unknown = parse_and_validate_csv_uploads({"mystery.csv": "foo,bar\n1,2\n"})
        assert not res_unknown.is_valid
        assert res_unknown.accepted_draft is None

        res_missing = parse_and_validate_csv_uploads(
            {"zones.csv": "zone_id,name\nZ1,Missing Capacity And Classes\n"}
        )
        assert not res_missing.is_valid
        assert any(i.field == "header" for i in res_missing.issues)


class TestCustomEngineIntegrationAndStreamlitSessionIsolation:
    def test_custom_engine_execution_and_multi_episode_sequence_without_synthetic_fallback(self):
        sample = build_sample_custom_draft()
        rep = validate_and_compile_custom_warehouse(sample)
        assert rep.compiled is not None

        req = ExperimentRequest(mode="stationary", seed=0, num_episodes=3)
        bundle = execute_custom_dashboard_experiment(rep.compiled, req)
        assert bundle.is_custom_mode
        assert bundle.custom_warehouse_name == "North Regional Hub"
        assert [z.zone_id for z in bundle.initial_zone_rows] == [
            "Z-AMB",
            "Z-BLK",
            "Z-CLD",
            "Z-STG",
        ]

        # Adaptive learning improves pressure over static control on the custom warehouse
        ep1_learn = bundle.experiment.learning_episodes[0].pressure.total_pressure_m3_hours
        ep3_learn = bundle.experiment.learning_episodes[2].pressure.total_pressure_m3_hours
        ep3_cost = bundle.experiment.cost_aware_episodes[2].pressure.total_pressure_m3_hours
        assert ep3_learn < ep1_learn
        assert ep3_learn < ep3_cost

        # Custom shelf identification uses CONFIGURED shelves (not synthetic!)
        shelf_view = extract_shelf_identification(bundle, "mycospace_learn", 2)
        assert not shelf_view.is_synthetic_shelf_data
        assert shelf_view.catalog_label == "CUSTOM_WAREHOUSE:North Regional Hub"
        assert shelf_view.overall_status == "ASSIGNED"
        assert all(r.location_path.startswith("Zone Z-") for r in shelf_view.rows)

        # Multi-episode custom events (Episode 1 and Episode 2 defined explicitly in events)
        multi_ep_draft = replace(
            sample,
            events=(
                *sample.events,
                EventDraft(
                    "CEV-201",
                    "2027-03-04T10:00:00Z",
                    "inbound",
                    "SKU-CLD-01",
                    "Z-CLD",
                    "10",
                    "",
                    "2",
                    "Episode 2 quiet chilled arrival",
                ),
            ),
        )
        rep_multi = validate_and_compile_custom_warehouse(multi_ep_draft)
        assert rep_multi.compiled is not None
        assert len(rep_multi.compiled.episode_scenarios) == 2
        bundle_multi = execute_custom_dashboard_experiment(rep_multi.compiled, req)
        assert bundle_multi.experiment.num_episodes == 2

    def test_streamlit_demo_custom_switching_session_isolation_and_benchmark_preservation(self):
        # Launch two independent browser sessions (at_a and at_b) to verify strict session isolation
        at_a = AppTest.from_file(APP_PATH, default_timeout=30)
        at_b = AppTest.from_file(APP_PATH, default_timeout=30)
        at_a.run()
        at_b.run()
        assert not at_a.exception
        assert not at_b.exception

        # Switch Session A to Custom Warehouse Mode -> empty configuration, Run Simulation disabled!
        at_a.sidebar.selectbox(key="ctrl_app_mode").set_value("custom").run()
        assert not at_a.exception
        run_btn_a = [b for b in at_a.sidebar.button if "Run Simulation" in b.label][0]
        assert run_btn_a.disabled

        # Load Sample Custom Warehouse in Session A -> Run Simulation becomes enabled immediately
        # and setup expander automatically collapses!
        assert at_a.session_state["custom_setup_expanded"] is True
        at_a.button(key="btn_load_sample_custom").click().run()
        assert not at_a.exception
        assert len(at_a.session_state["custom_draft"].zones) == 4
        assert at_a.session_state["custom_setup_expanded"] is False
        # Session B remains completely isolated in Demo Mode with 0 custom zones!
        assert at_b.session_state["ctrl_app_mode"] == "demo"
        assert len(at_b.session_state["custom_draft"].zones) == 0

        # Run Custom Simulation in Session A
        run_btn_a = [b for b in at_a.sidebar.button if "Run Simulation" in b.label][0]
        assert not run_btn_a.disabled
        run_btn_a.click().run()
        assert not at_a.exception
        assert at_a.session_state["custom_run_bundle"] is not None
        assert at_a.session_state["custom_run_bundle"].is_custom_mode
        assert at_a.session_state["run_bundle"] is None  # Demo bundle untouched!

        # Switch Session A back to Demo Mode and run Changing Conditions Seed 11 benchmark
        at_a.sidebar.selectbox(key="ctrl_app_mode").set_value("demo").run()
        assert not at_a.exception
        run_btn_demo = [b for b in at_a.sidebar.button if "Run Simulation" in b.label][0]
        run_btn_demo.click().run()
        assert not at_a.exception
        demo_bundle = at_a.session_state["run_bundle"]
        assert demo_bundle is not None
        assert not demo_bundle.is_custom_mode

        ep5_by_arm = {
            r.arm_key: r for r in extract_comparison_rows(demo_bundle) if r.episode_number == 5
        }
        assert ep5_by_arm["mycospace_learn"].pressure_m3_hours == Decimal("543.120000")
        assert ep5_by_arm["mycospace_ctrl"].pressure_m3_hours == Decimal("1939.200000")
        assert ep5_by_arm["cost_aware"].pressure_m3_hours == Decimal("1939.200000")
        assert all(r.safety_violations == 0 for r in ep5_by_arm.values())

        # Reset clears both Demo and Custom bundles and restores Demo Mode
        reset_btn = [b for b in at_a.sidebar.button if b.label == "Reset"][0]
        reset_btn.click().run()
        assert not at_a.exception
        assert at_a.session_state["ctrl_app_mode"] == "demo"
        assert at_a.session_state["run_bundle"] is None
        assert at_a.session_state["custom_run_bundle"] is None
        assert len(at_a.session_state["custom_draft"].zones) == 0

    def test_streamlit_interactive_custom_crud_and_invalid_measurement_gate(self):
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        at.sidebar.selectbox(key="ctrl_app_mode").set_value("custom").run()
        at.button(key="btn_load_sample_custom").click().run()
        assert not at.exception

        # Add a new SKU via Product Catalog UI form
        at.text_input(key="cw_sku_id").set_value("SKU-NEW-99")
        at.text_input(key="cw_sku_name").set_value("Custom Test Crate")
        at.selectbox(key="cw_sku_class").set_value("ambient")
        at.text_input(key="cw_sku_vol").set_value("0.80")
        at.text_input(key="cw_sku_wt").set_value("50")
        at.text_input(key="cw_sku_len").set_value("1.00")
        at.text_input(key="cw_sku_wid").set_value("0.80")
        at.text_input(key="cw_sku_hei").set_value("1.00")
        at.button(key="btn_save_product").click().run()
        assert not at.exception
        assert any(p.sku_id == "SKU-NEW-99" for p in at.session_state["custom_draft"].products)

        # Delete that SKU via Product Catalog Delete control
        at.selectbox(key="cw_del_sku_id").set_value("SKU-NEW-99")
        at.button(key="btn_del_product").click().run()
        assert not at.exception
        assert all(p.sku_id != "SKU-NEW-99" for p in at.session_state["custom_draft"].products)

        # Enter an invalid negative building length -> Run Simulation immediately becomes disabled!
        at.text_input(key="cw_wh_len").set_value("-20").run()
        at.button(key="btn_save_envelope").click().run()
        assert not at.exception
        run_btn = [b for b in at.sidebar.button if "Run Simulation" in b.label][0]
        assert run_btn.disabled
