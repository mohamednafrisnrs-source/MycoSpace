"""Phase 4.5 tests: Smart Shelf Identification post-planning module."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from mycospace.errors import UnknownReferenceError, ValidationError
from mycospace.inventory import Inventory
from mycospace.layout import WarehouseLayout
from mycospace.learning import run_scenario_sequence_experiment
from mycospace.models import (
    SKU,
    EventType,
    InventoryEvent,
    InventoryRecord,
    Route,
    StorageClass,
    Zone,
)
from mycospace.planning import (
    CandidatePlan,
    DirectPutawayAction,
    PlanningInput,
    PlanStatus,
    RelocationAction,
    evaluate_plan,
)
from mycospace.scenarios import changing_conditions_5ep_scenarios
from mycospace.shelf_identification import (
    SYNTHETIC_CATALOG_LABEL,
    VERIFICATION_CHECKS,
    Dimensions3D,
    ItemPhysicalSpec,
    Rack,
    Shelf,
    ShelfIdentificationStatus,
    ShelfRejectionCode,
    ShelfReservationTracker,
    WarehouseShelfCatalog,
    build_synthetic_shelf_catalog,
    identify_shelves_for_evaluation,
    identify_shelves_for_plan,
)

T0 = datetime(2027, 2, 1, 8, 0, tzinfo=timezone.utc)


def _sample_layout() -> WarehouseLayout:
    zones = [
        Zone("A", "Ambient Racking", Decimal("100"), frozenset({StorageClass.AMBIENT})),
        Zone(
            "B",
            "Mixed Ambient & Bulk",
            Decimal("100"),
            frozenset({StorageClass.AMBIENT, StorageClass.BULK}),
        ),
        Zone("C", "Chilled Room", Decimal("50"), frozenset({StorageClass.CHILLED})),
    ]
    skus = [
        SKU("AMB-1", "Standard Carton", Decimal("0.50"), StorageClass.AMBIENT),
        SKU("AMB-2", "Secondary Carton", Decimal("0.50"), StorageClass.AMBIENT),
        SKU("BUL-1", "Bulk Pallet", Decimal("1.00"), StorageClass.BULK),
        SKU("CHL-1", "Chilled Crate", Decimal("0.40"), StorageClass.CHILLED),
    ]
    routes = [
        Route("R-AB", "A", "B", Decimal("30")),
        Route("R-BA", "B", "A", Decimal("30")),
    ]
    return WarehouseLayout.build(zones, skus, routes)


def _make_shelf(
    shelf_id: str = "ZB-R01-S01",
    rack_id: str = "ZB-R01",
    zone_id: str = "B",
    level: int = 1,
    dims: tuple[str, str, str] = ("2.40", "1.20", "1.60"),
    capacity_m3: str = "10.00",
    max_weight_kg: str = "1000.00",
    classes: frozenset[StorageClass] = frozenset({StorageClass.AMBIENT, StorageClass.BULK}),
    allowed_sku_ids: frozenset[str] | None = None,
    allow_mixed_skus: bool = True,
    occupied_volume_m3: str = "0",
    occupied_weight_kg: str = "0",
    existing_sku_ids: frozenset[str] = frozenset(),
) -> Shelf:
    return Shelf(
        shelf_id=shelf_id,
        rack_id=rack_id,
        zone_id=zone_id,
        level=level,
        dimensions_m=Dimensions3D(*dims),
        capacity_m3=Decimal(capacity_m3),
        max_weight_kg=Decimal(max_weight_kg),
        allowed_storage_classes=classes,
        allowed_sku_ids=allowed_sku_ids,
        allow_mixed_skus=allow_mixed_skus,
        occupied_volume_m3=Decimal(occupied_volume_m3),
        occupied_weight_kg=Decimal(occupied_weight_kg),
        existing_sku_ids=existing_sku_ids,
        is_synthetic=True,
    )


class TestShelfDomainModelsValidation:
    def test_dimensions_reject_floats_bools_and_non_positive(self):
        with pytest.raises(TypeError):
            Dimensions3D(1.2, Decimal("1.0"), Decimal("1.0"))  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            Dimensions3D(True, Decimal("1.0"), Decimal("1.0"))  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            Dimensions3D(Decimal("0"), Decimal("1.0"), Decimal("1.0"))
        with pytest.raises(ValidationError):
            Dimensions3D(Decimal("1.0"), Decimal("-0.5"), Decimal("1.0"))

    def test_planar_rotation_allows_horizontal_turn_but_never_tips_upright_height(self):
        envelope = Dimensions3D("1.20", "1.00", "1.50")
        # Rotated 90 deg horizontally (0.95 x 1.15 <= 1.20 x 1.00 when rotated)
        rotated_item = Dimensions3D("0.95", "1.15", "1.40")
        assert rotated_item.fits_within(envelope, allow_planar_rotation=True)
        assert not rotated_item.fits_within(envelope, allow_planar_rotation=False)

        # Item with height 1.60 > 1.50 CANNOT be tipped sideways even though 1.60 wouldn't help or 1.10x0.80x1.60 has smaller dimensions on other axes
        tall_item = Dimensions3D("0.80", "0.80", "1.60")
        assert not tall_item.fits_within(envelope, allow_planar_rotation=True)

    def test_shelf_rack_and_catalog_invariants(self):
        layout = _sample_layout()

        # Occupied > capacity or max_weight rejected
        with pytest.raises(ValidationError):
            _make_shelf(capacity_m3="5.0", occupied_volume_m3="5.1")
        with pytest.raises(ValidationError):
            _make_shelf(max_weight_kg="500", occupied_weight_kg="501")

        # allow_mixed_skus=False with multiple existing SKUs rejected
        with pytest.raises(ValidationError):
            _make_shelf(
                allow_mixed_skus=False,
                existing_sku_ids=frozenset({"AMB-1", "AMB-2"}),
            )

        # Rack rejects mismatched shelf rack_id or zone_id
        bad_shelf = _make_shelf(rack_id="OTHER-RACK")
        with pytest.raises(ValidationError):
            Rack("ZB-R01", "B", "Rack 1", (bad_shelf,))

        # Catalog rejects shelf allowing CHILLED inside ambient/bulk Zone B
        chilled_shelf_in_b = _make_shelf(classes=frozenset({StorageClass.CHILLED}))
        rack_b = Rack("ZB-R01", "B", "Rack 1", (chilled_shelf_in_b,))
        with pytest.raises(ValidationError):
            WarehouseShelfCatalog.build([rack_b], layout=layout)

        # Catalog rejects unknown zone or unknown SKU spec
        rack_unknown = Rack(
            "ZZ-R01",
            "Z",
            "Unknown Zone Rack",
            (_make_shelf(shelf_id="ZZ-S1", rack_id="ZZ-R01", zone_id="Z"),),
        )
        with pytest.raises(UnknownReferenceError):
            WarehouseShelfCatalog.build([rack_unknown], layout=layout)

        with pytest.raises(UnknownReferenceError):
            WarehouseShelfCatalog.build(
                [],
                [ItemPhysicalSpec("NON-EXISTENT", Dimensions3D("1", "1", "1"), Decimal("10"))],
                layout=layout,
            )

        # Self-incompatibility rejected
        with pytest.raises(ValidationError):
            ItemPhysicalSpec(
                "AMB-1",
                Dimensions3D("0.5", "0.5", "0.5"),
                Decimal("10"),
                incompatible_sku_ids=frozenset({"AMB-1"}),
            )


class TestValidPlacementAndConstraintChecks:
    def test_valid_direct_putaway_and_relocation_placement_with_planar_rotation(self):
        layout = _sample_layout()
        # Shelf opening is 1.00m (L) x 1.40m (W) x 1.50m (H); item is 1.25m (L) x 0.90m (W) x 1.20m (H) -> fits rotated 90 deg
        s1 = _make_shelf(
            shelf_id="ZB-R01-S01",
            dims=("1.00", "1.40", "1.50"),
            capacity_m3="5.00",
            max_weight_kg="500.00",
        )
        s2 = _make_shelf(
            shelf_id="ZB-R01-S02",
            level=2,
            dims=("1.00", "1.40", "1.50"),
            capacity_m3="5.00",
            max_weight_kg="500.00",
        )
        catalog = WarehouseShelfCatalog.build(
            [Rack("ZB-R01", "B", "Zone B Rack 1", (s2, s1))],
            [
                ItemPhysicalSpec(
                    "AMB-1",
                    dimensions_m=Dimensions3D("1.25", "0.90", "1.20"),
                    unit_weight_kg=Decimal("40.00"),
                )
            ],
            layout=layout,
        )

        dp = DirectPutawayAction("DP-1", "EVT-1", "AMB-1", "A", "B", 6, "R-AB", T0)
        rel = RelocationAction("REL-1", T0, "AMB-1", "A", "B", 4, "R-AB")
        plan = CandidatePlan("test_strategy", PlanStatus.FEASIBLE, (dp,), (rel,))

        result = identify_shelves_for_plan(plan, layout, catalog)
        assert result.identification_executed
        assert result.assigned_count == 2
        assert result.is_synthetic_shelf_data
        assert result.catalog_label == SYNTHETIC_CATALOG_LABEL

        # Relocation executes first at equal timestamp T0: 4 units = 2.00 m³, 160 kg -> level 1 shelf S01
        rec_rel = result.by_action_id["REL-1"]
        assert rec_rel.status is ShelfIdentificationStatus.ASSIGNED
        assert rec_rel.rack_id == "ZB-R01"
        assert rec_rel.shelf_id == "ZB-R01-S01"
        assert rec_rel.required_volume_m3 == Decimal("2.00")
        assert rec_rel.required_weight_kg == Decimal("160.00")
        assert rec_rel.verified_checks == VERIFICATION_CHECKS
        assert rec_rel.allocation is not None
        assert rec_rel.allocation.remaining_shelf_volume_m3 == Decimal("3.00")
        assert rec_rel.allocation.remaining_shelf_weight_kg == Decimal("340.00")

        # Direct putaway next: 6 units = 3.00 m³, 240 kg -> fits exact remaining 3.00 m³ / 340 kg on S01!
        rec_dp = result.by_action_id["DP-1"]
        assert rec_dp.status is ShelfIdentificationStatus.ASSIGNED
        assert rec_dp.shelf_id == "ZB-R01-S01"
        assert rec_dp.allocation is not None
        assert rec_dp.allocation.remaining_shelf_volume_m3 == Decimal("0.00")
        assert rec_dp.allocation.remaining_shelf_weight_kg == Decimal("100.00")

    def test_insufficient_volume_capacity_from_shelf_and_snapshot_stock(self):
        layout = _sample_layout()
        # Shelf has 3.00 m³ capacity; snapshot places 4 units of AMB-1 (2.00 m³) on ZB-R01-S01 -> 1.00 m³ left
        shelf = _make_shelf(shelf_id="ZB-R01-S01", capacity_m3="3.00", max_weight_kg="1000.00")
        catalog = WarehouseShelfCatalog.build(
            [Rack("ZB-R01", "B", "Rack 1", (shelf,))],
            [ItemPhysicalSpec("AMB-1", Dimensions3D("0.8", "0.8", "0.8"), Decimal("20"))],
            layout=layout,
        )
        inv = Inventory(
            layout,
            [
                InventoryRecord("AMB-1", "A", 10),
                InventoryRecord("AMB-1", "B", 4, shelf_id="ZB-R01-S01"),
            ],
        )
        # Moving 3 units requires 1.50 m³ > 1.00 m³ free
        rel = RelocationAction("REL-OVER-VOL", T0, "AMB-1", "A", "B", 3, "R-AB")
        plan = CandidatePlan("test", PlanStatus.FEASIBLE, relocations=(rel,))

        res = identify_shelves_for_plan(plan, layout, catalog, snapshot=inv.snapshot())
        rec = res.by_action_id["REL-OVER-VOL"]
        assert rec.status is ShelfIdentificationStatus.NO_SUITABLE_SHELF
        assert rec.shelf_id is None
        assert rec.allocation is None
        assert rec.shelf_rejections["ZB-R01-S01"] == (
            ShelfRejectionCode.INSUFFICIENT_VOLUME_CAPACITY,
        )

    def test_dimension_mismatch_rejects_even_when_volume_and_weight_fit(self):
        layout = _sample_layout()
        # Shelf opening height is 1.10m, capacity is generous (20 m³)
        low_ceiling_shelf = _make_shelf(
            shelf_id="ZB-R01-S01",
            dims=("3.00", "2.00", "1.10"),
            capacity_m3="20.00",
            max_weight_kg="2000.00",
        )
        catalog = WarehouseShelfCatalog.build(
            [Rack("ZB-R01", "B", "Rack 1", (low_ceiling_shelf,))],
            [
                # Tall item: 0.50 x 0.50 x 1.35 m (volume 0.50 m³ easily fits 20 m³, but 1.35m > 1.10m height)
                ItemPhysicalSpec("AMB-1", Dimensions3D("0.50", "0.50", "1.35"), Decimal("15"))
            ],
            layout=layout,
        )
        dp = DirectPutawayAction("DP-TALL", "EVT-1", "AMB-1", "A", "B", 1, "R-AB", T0)
        plan = CandidatePlan("test", PlanStatus.FEASIBLE, direct_putaways=(dp,))

        res = identify_shelves_for_plan(plan, layout, catalog)
        rec = res.by_action_id["DP-TALL"]
        assert rec.status is ShelfIdentificationStatus.NO_SUITABLE_SHELF
        assert rec.shelf_id is None
        assert rec.shelf_rejections["ZB-R01-S01"] == (ShelfRejectionCode.DIMENSIONS_EXCEED_SHELF,)

    def test_overweight_item_rejects_even_when_volume_and_dimensions_fit(self):
        layout = _sample_layout()
        shelf = _make_shelf(
            shelf_id="ZB-R01-S01",
            dims=("3.00", "2.00", "2.00"),
            capacity_m3="20.00",
            max_weight_kg="500.00",
            occupied_weight_kg="350.00",
        )
        catalog = WarehouseShelfCatalog.build(
            [Rack("ZB-R01", "B", "Rack 1", (shelf,))],
            # 2 units * 90 kg = 180 kg > 150 kg remaining weight headroom
            [ItemPhysicalSpec("AMB-1", Dimensions3D("0.80", "0.80", "0.80"), Decimal("90.00"))],
            layout=layout,
        )
        dp = DirectPutawayAction("DP-HEAVY", "EVT-1", "AMB-1", "A", "B", 2, "R-AB", T0)
        plan = CandidatePlan("test", PlanStatus.FEASIBLE, direct_putaways=(dp,))

        res = identify_shelves_for_plan(plan, layout, catalog)
        rec = res.by_action_id["DP-HEAVY"]
        assert rec.status is ShelfIdentificationStatus.NO_SUITABLE_SHELF
        assert rec.shelf_id is None
        assert rec.shelf_rejections["ZB-R01-S01"] == (ShelfRejectionCode.WEIGHT_LIMIT_EXCEEDED,)

    def test_product_compatibility_storage_class_dedicated_sku_mixed_and_costorage(self):
        layout = _sample_layout()
        # S01: only BULK allowed (rejects AMB-1)
        s_bulk_only = _make_shelf(
            shelf_id="ZB-R01-S01",
            level=1,
            classes=frozenset({StorageClass.BULK}),
        )
        # S02: dedicated to AMB-2 only (rejects AMB-1)
        s_dedicated = _make_shelf(
            shelf_id="ZB-R01-S02",
            level=2,
            allowed_sku_ids=frozenset({"AMB-2"}),
        )
        # S03: single-SKU shelf already holding AMB-2 (rejects AMB-1 via MIXED_SKU_NOT_ALLOWED)
        s_single_sku = _make_shelf(
            shelf_id="ZB-R01-S03",
            level=3,
            allow_mixed_skus=False,
            occupied_volume_m3="0.50",
            occupied_weight_kg="10.00",
            existing_sku_ids=frozenset({"AMB-2"}),
        )
        # S04: mixed SKUs allowed, holds AMB-2, which declares incompatibility with AMB-1
        s_incompatible = _make_shelf(
            shelf_id="ZB-R01-S04",
            level=4,
            allow_mixed_skus=True,
            occupied_volume_m3="0.50",
            occupied_weight_kg="10.00",
            existing_sku_ids=frozenset({"AMB-2"}),
        )

        catalog = WarehouseShelfCatalog.build(
            [
                Rack(
                    "ZB-R01",
                    "B",
                    "Rack 1",
                    (s_bulk_only, s_dedicated, s_single_sku, s_incompatible),
                )
            ],
            [
                ItemPhysicalSpec("AMB-1", Dimensions3D("0.6", "0.6", "0.6"), Decimal("12")),
                ItemPhysicalSpec(
                    "AMB-2",
                    Dimensions3D("0.6", "0.6", "0.6"),
                    Decimal("12"),
                    incompatible_sku_ids=frozenset({"AMB-1"}),
                ),
            ],
            layout=layout,
        )

        dp = DirectPutawayAction("DP-COMP", "EVT-1", "AMB-1", "A", "B", 1, "R-AB", T0)
        plan = CandidatePlan("test", PlanStatus.FEASIBLE, direct_putaways=(dp,))
        res = identify_shelves_for_plan(plan, layout, catalog)
        rec = res.by_action_id["DP-COMP"]

        assert rec.status is ShelfIdentificationStatus.NO_SUITABLE_SHELF
        assert rec.shelf_rejections["ZB-R01-S01"] == (
            ShelfRejectionCode.STORAGE_CLASS_INCOMPATIBLE,
        )
        assert rec.shelf_rejections["ZB-R01-S02"] == (ShelfRejectionCode.SKU_NOT_ALLOWED,)
        assert ShelfRejectionCode.MIXED_SKU_NOT_ALLOWED in rec.shelf_rejections["ZB-R01-S03"]
        assert rec.shelf_rejections["ZB-R01-S04"] == (ShelfRejectionCode.INCOMPATIBLE_CO_STORAGE,)


class TestMissingDataReturnsExplicitUnverified:
    def test_missing_item_spec_dimensions_weight_or_zone_shelves_returns_unverified(self):
        layout = _sample_layout()
        shelf_b = _make_shelf(shelf_id="ZB-R01-S01")

        # 1. Missing ItemPhysicalSpec entirely
        cat_no_spec = WarehouseShelfCatalog.build(
            [Rack("ZB-R01", "B", "Rack 1", (shelf_b,))], [], layout=layout
        )
        dp = DirectPutawayAction("DP-1", "EVT-1", "AMB-1", "A", "B", 2, "R-AB", T0)
        plan = CandidatePlan("test", PlanStatus.FEASIBLE, direct_putaways=(dp,))
        res1 = identify_shelves_for_plan(plan, layout, cat_no_spec)
        assert res1.unverified_count == 1
        assert res1.by_action_id["DP-1"].status is ShelfIdentificationStatus.UNVERIFIED
        assert res1.by_action_id["DP-1"].shelf_id is None

        # 2. Missing dimensions_m (None)
        cat_no_dims = WarehouseShelfCatalog.build(
            [Rack("ZB-R01", "B", "Rack 1", (shelf_b,))],
            [ItemPhysicalSpec("AMB-1", dimensions_m=None, unit_weight_kg=Decimal("15"))],
            layout=layout,
        )
        res2 = identify_shelves_for_plan(plan, layout, cat_no_dims)
        assert res2.by_action_id["DP-1"].status is ShelfIdentificationStatus.UNVERIFIED
        assert "dimensions_m" in res2.by_action_id["DP-1"].reason

        # 3. Missing unit_weight_kg (None)
        cat_no_wt = WarehouseShelfCatalog.build(
            [Rack("ZB-R01", "B", "Rack 1", (shelf_b,))],
            [
                ItemPhysicalSpec(
                    "AMB-1",
                    dimensions_m=Dimensions3D("0.5", "0.5", "0.5"),
                    unit_weight_kg=None,
                )
            ],
            layout=layout,
        )
        res3 = identify_shelves_for_plan(plan, layout, cat_no_wt)
        assert res3.by_action_id["DP-1"].status is ShelfIdentificationStatus.UNVERIFIED
        assert "unit_weight_kg" in res3.by_action_id["DP-1"].reason

        # 4. Target zone B missing from shelf catalog
        shelf_a = _make_shelf(
            shelf_id="ZA-R01-S01",
            rack_id="ZA-R01",
            zone_id="A",
            classes=frozenset({StorageClass.AMBIENT}),
        )
        cat_no_zone_b = WarehouseShelfCatalog.build(
            [Rack("ZA-R01", "A", "Zone A Rack", (shelf_a,))],
            [ItemPhysicalSpec("AMB-1", Dimensions3D("0.5", "0.5", "0.5"), Decimal("15"))],
            layout=layout,
        )
        res4 = identify_shelves_for_plan(plan, layout, cat_no_zone_b)
        assert res4.by_action_id["DP-1"].status is ShelfIdentificationStatus.UNVERIFIED

    def test_existing_snapshot_stock_with_unknown_weight_marks_shelf_unverified(self):
        layout = _sample_layout()
        shelf_b = _make_shelf(shelf_id="ZB-R01-S01", capacity_m3="10.00", max_weight_kg="500.00")
        # AMB-1 has complete spec, but AMB-2 already sitting on ZB-R01-S01 in snapshot lacks weight!
        catalog = WarehouseShelfCatalog.build(
            [Rack("ZB-R01", "B", "Rack 1", (shelf_b,))],
            [ItemPhysicalSpec("AMB-1", Dimensions3D("0.5", "0.5", "0.5"), Decimal("15"))],
            layout=layout,
        )
        inv = Inventory(
            layout,
            [
                InventoryRecord("AMB-1", "A", 5),
                InventoryRecord("AMB-2", "B", 2, shelf_id="ZB-R01-S01"),
            ],
        )
        dp = DirectPutawayAction("DP-1", "EVT-1", "AMB-1", "A", "B", 2, "R-AB", T0)
        plan = CandidatePlan("test", PlanStatus.FEASIBLE, direct_putaways=(dp,))

        res = identify_shelves_for_plan(plan, layout, catalog, snapshot=inv.snapshot())
        rec = res.by_action_id["DP-1"]
        assert rec.status is ShelfIdentificationStatus.UNVERIFIED
        assert rec.shelf_id is None
        assert rec.shelf_rejections["ZB-R01-S01"] == (
            ShelfRejectionCode.UNVERIFIED_EXISTING_WEIGHT,
        )


class TestDoubleAllocationAndDeterministicSelection:
    def test_sequential_reservations_prevent_double_booking_and_stay_deterministic(self):
        layout = _sample_layout()
        # Two shelves in Zone B, each with 2.00 m³ capacity (= 4 units of AMB-1 @ 0.50 m³)
        s1 = _make_shelf(shelf_id="ZB-R01-S01", rack_id="ZB-R01", level=1, capacity_m3="2.00")
        s2 = _make_shelf(shelf_id="ZB-R02-S01", rack_id="ZB-R02", level=1, capacity_m3="2.00")
        catalog = WarehouseShelfCatalog.build(
            [
                Rack("ZB-R02", "B", "Rack 2", (s2,)),
                Rack("ZB-R01", "B", "Rack 1", (s1,)),
            ],
            [ItemPhysicalSpec("AMB-1", Dimensions3D("0.5", "0.5", "0.5"), Decimal("10"))],
            layout=layout,
        )

        # Three sequential actions of 3 units (1.50 m³) each:
        # Action 1 -> ZB-R01-S01 (leaves 0.50 m³)
        # Action 2 -> cannot double-book ZB-R01-S01, takes ZB-R02-S01 (leaves 0.50 m³)
        # Action 3 -> neither shelf has 1.50 m³ left -> NO_SUITABLE_SHELF
        a1 = DirectPutawayAction("DP-01", "E1", "AMB-1", "A", "B", 3, "R-AB", T0)
        a2 = DirectPutawayAction(
            "DP-02", "E2", "AMB-1", "A", "B", 3, "R-AB", T0 + timedelta(hours=1)
        )
        a3 = DirectPutawayAction(
            "DP-03", "E3", "AMB-1", "A", "B", 3, "R-AB", T0 + timedelta(hours=2)
        )
        plan = CandidatePlan("test", PlanStatus.FEASIBLE, direct_putaways=(a3, a1, a2))

        run_a = identify_shelves_for_plan(plan, layout, catalog)
        run_b = identify_shelves_for_plan(plan, layout, catalog)
        assert run_a == run_b  # Strict determinism; catalog never mutated across runs

        assert run_a.by_action_id["DP-01"].status is ShelfIdentificationStatus.ASSIGNED
        assert run_a.by_action_id["DP-01"].shelf_id == "ZB-R01-S01"

        assert run_a.by_action_id["DP-02"].status is ShelfIdentificationStatus.ASSIGNED
        assert run_a.by_action_id["DP-02"].shelf_id == "ZB-R02-S01"

        assert run_a.by_action_id["DP-03"].status is ShelfIdentificationStatus.NO_SUITABLE_SHELF
        assert run_a.by_action_id["DP-03"].shelf_id is None


class TestNoMoveRejectedAndInfeasibleProtection:
    def test_no_move_infeasible_and_violation_rejected_plans_never_overridden(self):
        layout = _sample_layout()
        shelf_b = _make_shelf(shelf_id="ZB-R01-S01", capacity_m3="20.00")
        catalog = WarehouseShelfCatalog.build(
            [Rack("ZB-R01", "B", "Rack 1", (shelf_b,))],
            [ItemPhysicalSpec("AMB-1", Dimensions3D("0.5", "0.5", "0.5"), Decimal("10"))],
            layout=layout,
        )

        hypothetical_dp = DirectPutawayAction("DP-1", "EVT-1", "AMB-1", "A", "B", 2, "R-AB", T0)

        # 1. NO_MOVE status (even if actions were erroneously present) -> never overridden
        no_move_plan = CandidatePlan("test", PlanStatus.NO_MOVE, direct_putaways=(hypothetical_dp,))
        res_nm = identify_shelves_for_plan(no_move_plan, layout, catalog)
        assert res_nm.plan_status is PlanStatus.NO_MOVE
        assert not res_nm.identification_executed
        assert res_nm.recommendations == ()
        assert res_nm.skipped_reason is not None

        # 2. INFEASIBLE status -> never overridden
        infeas_plan = CandidatePlan(
            "test", PlanStatus.INFEASIBLE, direct_putaways=(hypothetical_dp,)
        )
        res_inf = identify_shelves_for_plan(infeas_plan, layout, catalog)
        assert res_inf.plan_status is PlanStatus.INFEASIBLE
        assert not res_inf.identification_executed
        assert res_inf.recommendations == ()

        # 3. Rejected PlanEvaluation (plan claims FEASIBLE, but evaluation detects violation:
        # DP-1 references non-existent inbound EVT-1!)
        inv = Inventory(layout, [InventoryRecord("AMB-1", "A", 10)])
        pi = PlanningInput.from_inventory(
            inv,
            [InventoryEvent("REAL-EVT", T0, EventType.INBOUND, "AMB-1", "A", 4)],
        )
        bad_feasible_plan = CandidatePlan(
            "test", PlanStatus.FEASIBLE, direct_putaways=(hypothetical_dp,)
        )
        bad_eval = evaluate_plan(pi, bad_feasible_plan)
        assert not bad_eval.is_valid
        assert bad_eval.kpis.constraint_violation_count > 0

        res_rej = identify_shelves_for_evaluation(bad_eval, layout, catalog)
        assert not res_rej.identification_executed
        assert res_rej.recommendations == ()
        assert "violation" in (res_rej.skipped_reason or "").lower()

        # 4. Direct action tracker guard
        tracker = ShelfReservationTracker(layout, catalog)
        skipped_act = tracker.identify_for_action(
            hypothetical_dp, parent_plan_status=PlanStatus.NO_MOVE
        )
        assert skipped_act.status is ShelfIdentificationStatus.SKIPPED_NON_FEASIBLE
        assert skipped_act.shelf_id is None


class TestSyntheticCatalogAndSeed11BenchmarkIntegration:
    def test_seed_11_benchmark_preserved_and_post_planning_shelves_identified(self):
        scenarios = changing_conditions_5ep_scenarios(11)
        exp = run_scenario_sequence_experiment(scenarios)

        # Verify mandatory Seed-11 Episode 5 regression benchmark invariants
        ep5_learn = exp.learning_episodes[4]
        ep5_ctrl = exp.no_learning_episodes[4]
        ep5_cost = exp.cost_aware_episodes[4]
        assert ep5_learn.pressure is not None
        assert ep5_ctrl.pressure is not None
        assert ep5_cost.pressure is not None
        assert ep5_learn.pressure.total_pressure_m3_hours == Decimal("543.120000")
        assert ep5_ctrl.pressure.total_pressure_m3_hours == Decimal("1939.200000")
        assert ep5_cost.pressure.total_pressure_m3_hours == Decimal("1939.200000")
        assert all(
            ep.evaluation.kpis.constraint_violation_count == 0
            for arm in (exp.learning_episodes, exp.no_learning_episodes, exp.cost_aware_episodes)
            for ep in arm
        )

        # Episode 1 (NO_MOVE) protected
        sc1 = scenarios[0]
        cat1 = build_synthetic_shelf_catalog(sc1.planning_input.snapshot, seed=11)
        assert cat1.is_synthetic
        assert cat1.catalog_label == SYNTHETIC_CATALOG_LABEL
        for zid, zone in sc1.planning_input.layout.zones.items():
            zone_shelf_cap = sum(s.capacity_m3 for s in cat1.shelves_in_zone(zid))
            assert zone_shelf_cap == zone.capacity_m3

        res_ep1 = identify_shelves_for_evaluation(
            exp.learning_episodes[0].evaluation,
            sc1.planning_input.layout,
            cat1,
            snapshot=sc1.planning_input.snapshot,
        )
        assert res_ep1.plan_status is PlanStatus.NO_MOVE
        assert not res_ep1.identification_executed
        assert res_ep1.recommendations == ()

        # Episode 5 (FEASIBLE): 3 actions into Zone B assigned to 3 distinct shelves without double-booking
        sc5 = scenarios[4]
        cat5 = build_synthetic_shelf_catalog(sc5.planning_input.snapshot, seed=11)
        plan_before = ep5_learn.evaluation.plan
        res_ep5 = identify_shelves_for_evaluation(
            ep5_learn.evaluation,
            sc5.planning_input.layout,
            cat5,
            snapshot=sc5.planning_input.snapshot,
        )
        assert res_ep5.identification_executed
        assert res_ep5.assigned_count == 3
        assigned_shelves = [r.shelf_id for r in res_ep5.recommendations]
        assert len(set(assigned_shelves)) == 3  # No shelf capacity double-booked
        assert ep5_learn.evaluation.plan == plan_before  # Plan untouched
