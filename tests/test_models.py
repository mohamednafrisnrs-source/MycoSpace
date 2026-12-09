from __future__ import annotations

from datetime import datetime
from decimal import Decimal

import pytest

from mycospace import (
    SKU,
    EventType,
    InventoryEvent,
    InventoryRecord,
    Route,
    StorageClass,
    StorageIncompatibilityError,
    UnknownReferenceError,
    ValidationError,
    WarehouseLayout,
    Zone,
    is_storage_compatible,
)
from mycospace.numeric import to_decimal

from conftest import T0


class TestDecimal:
    def test_rejects_float(self):
        with pytest.raises(TypeError):
            to_decimal(0.1)

    def test_rejects_bool_and_nan(self):
        with pytest.raises(TypeError):
            to_decimal(True)
        with pytest.raises(ValueError):
            to_decimal("NaN")

    def test_str_is_exact(self):
        assert to_decimal("0.1") + to_decimal("0.2") == Decimal("0.3")


class TestZone:
    def test_valid(self):
        z = Zone("A", "Zone A", "100", frozenset({StorageClass.AMBIENT}))
        assert z.capacity_m3 == Decimal("100")
        assert z.warning_level_m3 == Decimal("95.00")

    @pytest.mark.parametrize("cap", ["0", "-1"])
    def test_capacity_positive(self, cap):
        with pytest.raises(ValidationError):
            Zone("A", "Zone A", cap, frozenset({StorageClass.AMBIENT}))

    def test_float_capacity_rejected(self):
        with pytest.raises(TypeError):
            Zone("A", "Zone A", 100.0, frozenset({StorageClass.AMBIENT}))

    @pytest.mark.parametrize("thr", ["0", "1.01"])
    def test_threshold_range(self, thr):
        with pytest.raises(ValidationError):
            Zone("A", "Zone A", "100", frozenset({StorageClass.AMBIENT}), warning_threshold=thr)

    def test_needs_storage_class(self):
        with pytest.raises(ValidationError):
            Zone("A", "Zone A", "100", frozenset())

    def test_immutable(self):
        z = Zone("A", "Zone A", "100", frozenset({StorageClass.AMBIENT}))
        with pytest.raises(AttributeError):
            z.capacity_m3 = Decimal("1")  # type: ignore[misc]


class TestSkuRecordRouteEvent:
    def test_sku_volume(self):
        sku = SKU("S", "S", "0.25", StorageClass.AMBIENT)
        assert sku.volume_for(4) == Decimal("1.00")
        with pytest.raises(ValidationError):
            SKU("S", "S", "0", StorageClass.AMBIENT)

    @pytest.mark.parametrize("qty", [0, -5, True, 1.5])
    def test_record_quantity(self, qty):
        with pytest.raises(ValidationError):
            InventoryRecord("S", "A", qty)

    def test_record_shelf_optional(self):
        assert InventoryRecord("S", "A", 1).shelf_id is None
        assert InventoryRecord("S", "A", 1, shelf_id="A-01-03").shelf_id == "A-01-03"
        with pytest.raises(ValidationError):
            InventoryRecord("S", "A", 1, shelf_id="  ")

    def test_route(self):
        r = Route("R1", "A", "B", "12.5")
        assert r.distance_m == Decimal("12.5")
        with pytest.raises(ValidationError):
            Route("R1", "A", "A", "10")
        with pytest.raises(ValidationError):
            Route("R1", "A", "B", "0")

    def test_event_requires_aware_timestamp(self):
        with pytest.raises(ValidationError):
            InventoryEvent("E", datetime(2027, 1, 1), EventType.INBOUND, "S", "A", 1)

    def test_event_signed_quantity(self):
        e_in = InventoryEvent("E1", T0, EventType.INBOUND, "S", "A", 5)
        e_out = InventoryEvent("E2", T0, "outbound", "S", "A", 5)
        assert e_in.signed_quantity == 5
        assert e_out.signed_quantity == -5
        assert e_out.event_type is EventType.OUTBOUND


class TestLayoutValidation:
    def test_compatibility(self, layout):
        assert is_storage_compatible(layout.sku("BOX"), layout.zone("A"))
        assert not is_storage_compatible(layout.sku("MILK"), layout.zone("A"))

    def test_validate_record(self, layout):
        layout.validate_record(InventoryRecord("BOX", "A", 1))
        with pytest.raises(StorageIncompatibilityError):
            layout.validate_record(InventoryRecord("MILK", "A", 1))
        with pytest.raises(UnknownReferenceError):
            layout.validate_record(InventoryRecord("NOPE", "A", 1))
        with pytest.raises(UnknownReferenceError):
            layout.validate_record(InventoryRecord("BOX", "Z", 1))

    def test_duplicate_ids(self):
        z = Zone("A", "A", "1", frozenset({StorageClass.AMBIENT}))
        with pytest.raises(ValidationError):
            WarehouseLayout.build([z, z], [])

    def test_route_unknown_zone(self):
        z = Zone("A", "A", "1", frozenset({StorageClass.AMBIENT}))
        with pytest.raises(UnknownReferenceError):
            WarehouseLayout.build([z], [], [Route("R", "A", "B", "5")])

    def test_layout_is_read_only(self, layout):
        with pytest.raises(TypeError):
            layout.zones["X"] = layout.zone("A")  # type: ignore[index]
