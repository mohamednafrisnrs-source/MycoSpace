"""Phase 4.5: Optional post-planning Smart Shelf Identification module.

Resolves Zone -> Rack -> Shelf placement recommendations for feasible zone-level
actions (:class:`~mycospace.planning.DirectPutawayAction` and
:class:`~mycospace.planning.RelocationAction`) without modifying existing zone
optimization, adaptive conductance learning, simulation projections, or actual
inventory state.

Verification scope & honesty rules:
- All demonstration catalogs built by :func:`build_synthetic_shelf_catalog` are
  explicitly tagged ``is_synthetic=True``.
- Placement checks strictly verify:
  1. Available shelf volumetric capacity (``capacity_m3`` minus existing and
     prior proposed allocations).
  2. Per-unit 3D clear-opening dimensional fit (upright ``height_m`` plus
     horizontal footprint with optional 90-degree planar rotation). Does *not*
     claim 3D multi-item bin-packing geometry, center-of-gravity, or beam
     deflection verification.
  3. Structural shelf weight limit (``max_weight_kg`` minus existing and prior
     proposed allocations).
  4. Product compatibility (zone/shelf ``StorageClass``, optional dedicated
     ``allowed_sku_ids``, ``allow_mixed_skus``, and pairwise SKU co-storage
     incompatibilities).
  5. Sequential reservation across multiple actions in a plan so shelf capacity
     and weight headroom are never double-booked.
- Existing ``NO_MOVE``, ``INFEASIBLE``, or violation-rejected plans are never
  overridden.
- Missing physical item metadata or unverified shelf state returns an explicit
  ``UNVERIFIED`` status; lack of any fitting shelf returns ``NO_SUITABLE_SHELF``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from enum import Enum
from types import MappingProxyType

from .errors import UnknownReferenceError, ValidationError
from .inventory import Inventory, InventorySnapshot
from .layout import WarehouseLayout, is_storage_compatible
from .models import (
    SKU,
    StorageClass,
    _require_id,
    _require_positive_int,
)
from .numeric import DecimalLike, to_decimal
from .planning import (
    CandidatePlan,
    DirectPutawayAction,
    PlanEvaluation,
    PlanStatus,
    RelocationAction,
)
from .synthetic import DEFAULT_SEED

SYNTHETIC_CATALOG_LABEL = "SYNTHETIC_DEMO_SHELF_CATALOG"

VERIFICATION_CHECKS: tuple[str, ...] = (
    "available_shelf_volume_capacity_m3",
    "unit_clear_opening_dimensions_m",
    "shelf_weight_limit_kg",
    "storage_class_and_sku_compatibility",
    "existing_and_proposed_allocation_reservation",
)


class ShelfIdentificationStatus(str, Enum):
    """Explicit outcome for a post-planning shelf identification check."""

    ASSIGNED = "ASSIGNED"
    NO_SUITABLE_SHELF = "NO_SUITABLE_SHELF"
    UNVERIFIED = "UNVERIFIED"
    SKIPPED_NON_FEASIBLE = "SKIPPED_NON_FEASIBLE"


class ShelfRejectionCode(str, Enum):
    """Structured reason why a specific candidate shelf could not accept an action."""

    STORAGE_CLASS_INCOMPATIBLE = "storage_class_incompatible"
    SKU_NOT_ALLOWED = "sku_not_allowed"
    MIXED_SKU_NOT_ALLOWED = "mixed_sku_not_allowed"
    INCOMPATIBLE_CO_STORAGE = "incompatible_co_storage"
    DIMENSIONS_EXCEED_SHELF = "dimensions_exceed_shelf"
    INSUFFICIENT_VOLUME_CAPACITY = "insufficient_volume_capacity"
    WEIGHT_LIMIT_EXCEEDED = "weight_limit_exceeded"
    UNVERIFIED_EXISTING_WEIGHT = "unverified_existing_weight"


def _require_non_negative_decimal(value: DecimalLike, field_name: str) -> Decimal:
    dec = to_decimal(value, field_name)
    if dec < 0:
        raise ValidationError(f"{field_name} must be >= 0, got {dec}")
    return dec


def _require_positive_decimal(value: DecimalLike, field_name: str) -> Decimal:
    dec = to_decimal(value, field_name)
    if dec <= 0:
        raise ValidationError(f"{field_name} must be > 0, got {dec}")
    return dec


@dataclass(frozen=True, slots=True)
class Dimensions3D:
    """Orthogonal 3D bounding dimensions in exact meters (upright ``height_m``)."""

    length_m: Decimal
    width_m: Decimal
    height_m: Decimal

    def __post_init__(self) -> None:
        object.__setattr__(self, "length_m", _require_positive_decimal(self.length_m, "length_m"))
        object.__setattr__(self, "width_m", _require_positive_decimal(self.width_m, "width_m"))
        object.__setattr__(self, "height_m", _require_positive_decimal(self.height_m, "height_m"))

    @property
    def bounding_volume_m3(self) -> Decimal:
        return self.length_m * self.width_m * self.height_m

    def fits_within(self, envelope: Dimensions3D, *, allow_planar_rotation: bool = True) -> bool:
        """True if this upright 3D box fits inside ``envelope``'s clear opening."""
        if self.height_m > envelope.height_m:
            return False
        aligned = self.length_m <= envelope.length_m and self.width_m <= envelope.width_m
        if aligned:
            return True
        if allow_planar_rotation:
            return self.width_m <= envelope.length_m and self.length_m <= envelope.width_m
        return False


@dataclass(frozen=True, slots=True)
class ItemPhysicalSpec:
    """Optional physical item metadata required for shelf-level verification.

    ``SKU`` in Phase 1 intentionally stores only ``unit_volume_m3`` and
    ``storage_class``. If ``dimensions_m`` or ``unit_weight_kg`` is ``None``,
    shelf identification returns ``UNVERIFIED`` rather than inventing values.
    """

    sku_id: str
    dimensions_m: Dimensions3D | None = None
    unit_weight_kg: Decimal | None = None
    incompatible_sku_ids: frozenset[str] = frozenset()
    is_synthetic: bool = True

    def __post_init__(self) -> None:
        _require_id(self.sku_id, "sku_id")
        if self.dimensions_m is not None and not isinstance(self.dimensions_m, Dimensions3D):
            raise ValidationError("dimensions_m must be a Dimensions3D instance or None")
        if self.unit_weight_kg is not None:
            weight = _require_positive_decimal(self.unit_weight_kg, "unit_weight_kg")
            object.__setattr__(self, "unit_weight_kg", weight)
        incomp = frozenset(self.incompatible_sku_ids)
        for other_id in incomp:
            _require_id(other_id, "incompatible_sku_id")
        if self.sku_id in incomp:
            raise ValidationError(f"SKU {self.sku_id} cannot declare itself in incompatible_sku_ids")
        object.__setattr__(self, "incompatible_sku_ids", incomp)
        if not isinstance(self.is_synthetic, bool):
            raise ValidationError("is_synthetic must be a bool")


@dataclass(frozen=True, slots=True)
class Shelf:
    """A single addressable shelf bay within a :class:`Rack` inside a :class:`Zone`."""

    shelf_id: str
    rack_id: str
    zone_id: str
    level: int
    dimensions_m: Dimensions3D
    capacity_m3: Decimal
    max_weight_kg: Decimal
    allowed_storage_classes: frozenset[StorageClass]
    allowed_sku_ids: frozenset[str] | None = None
    allow_mixed_skus: bool = True
    occupied_volume_m3: Decimal = Decimal("0")
    occupied_weight_kg: Decimal = Decimal("0")
    existing_sku_ids: frozenset[str] = frozenset()
    is_synthetic: bool = True

    def __post_init__(self) -> None:
        _require_id(self.shelf_id, "shelf_id")
        _require_id(self.rack_id, "rack_id")
        _require_id(self.zone_id, "zone_id")
        _require_positive_int(self.level, "level")
        if not isinstance(self.dimensions_m, Dimensions3D):
            raise ValidationError(f"Shelf {self.shelf_id}: dimensions_m must be a Dimensions3D")
        cap = _require_positive_decimal(self.capacity_m3, "capacity_m3")
        max_w = _require_positive_decimal(self.max_weight_kg, "max_weight_kg")
        occ_v = _require_non_negative_decimal(self.occupied_volume_m3, "occupied_volume_m3")
        occ_w = _require_non_negative_decimal(self.occupied_weight_kg, "occupied_weight_kg")
        if occ_v > cap:
            raise ValidationError(
                f"Shelf {self.shelf_id}: occupied_volume_m3 ({occ_v}) exceeds capacity_m3 ({cap})"
            )
        if occ_w > max_w:
            raise ValidationError(
                f"Shelf {self.shelf_id}: occupied_weight_kg ({occ_w}) exceeds max_weight_kg ({max_w})"
            )
        classes = frozenset(StorageClass(c) for c in self.allowed_storage_classes)
        if not classes:
            raise ValidationError(f"Shelf {self.shelf_id}: at least one StorageClass is required")
        if self.allowed_sku_ids is not None:
            allowed_skus = frozenset(self.allowed_sku_ids)
            if not allowed_skus:
                raise ValidationError(
                    f"Shelf {self.shelf_id}: allowed_sku_ids cannot be empty when specified (use None for any)"
                )
            for sid in allowed_skus:
                _require_id(sid, "allowed_sku_id")
            object.__setattr__(self, "allowed_sku_ids", allowed_skus)
        if not isinstance(self.allow_mixed_skus, bool):
            raise ValidationError("allow_mixed_skus must be a bool")
        existing = frozenset(self.existing_sku_ids)
        for sid in existing:
            _require_id(sid, "existing_sku_id")
        if not self.allow_mixed_skus and len(existing) > 1:
            raise ValidationError(
                f"Shelf {self.shelf_id}: allow_mixed_skus=False but existing_sku_ids has {len(existing)} SKUs"
            )
        if not isinstance(self.is_synthetic, bool):
            raise ValidationError("is_synthetic must be a bool")

        object.__setattr__(self, "capacity_m3", cap)
        object.__setattr__(self, "max_weight_kg", max_w)
        object.__setattr__(self, "occupied_volume_m3", occ_v)
        object.__setattr__(self, "occupied_weight_kg", occ_w)
        object.__setattr__(self, "allowed_storage_classes", classes)
        object.__setattr__(self, "existing_sku_ids", existing)

    @property
    def free_volume_m3(self) -> Decimal:
        return self.capacity_m3 - self.occupied_volume_m3

    @property
    def free_weight_kg(self) -> Decimal:
        return self.max_weight_kg - self.occupied_weight_kg


@dataclass(frozen=True, slots=True)
class Rack:
    """A physical or logical storage rack inside a :class:`Zone` containing ordered shelves."""

    rack_id: str
    zone_id: str
    name: str
    shelves: tuple[Shelf, ...]
    is_synthetic: bool = True

    def __post_init__(self) -> None:
        _require_id(self.rack_id, "rack_id")
        _require_id(self.zone_id, "zone_id")
        _require_id(self.name, "name")
        if not isinstance(self.is_synthetic, bool):
            raise ValidationError("is_synthetic must be a bool")
        shelf_tuple = tuple(self.shelves)
        if not shelf_tuple:
            raise ValidationError(f"Rack {self.rack_id}: must contain at least one Shelf")
        seen_ids: set[str] = set()
        for shelf in shelf_tuple:
            if not isinstance(shelf, Shelf):
                raise ValidationError(f"Rack {self.rack_id}: shelves must be Shelf instances")
            if shelf.rack_id != self.rack_id:
                raise ValidationError(
                    f"Shelf {shelf.shelf_id} has rack_id {shelf.rack_id!r}, expected {self.rack_id!r}"
                )
            if shelf.zone_id != self.zone_id:
                raise ValidationError(
                    f"Shelf {shelf.shelf_id} has zone_id {shelf.zone_id!r}, expected {self.zone_id!r}"
                )
            if shelf.shelf_id in seen_ids:
                raise ValidationError(f"Rack {self.rack_id}: duplicate shelf_id {shelf.shelf_id!r}")
            seen_ids.add(shelf.shelf_id)
        ordered = tuple(sorted(shelf_tuple, key=lambda s: (s.level, s.shelf_id)))
        object.__setattr__(self, "shelves", ordered)


@dataclass(frozen=True)
class WarehouseShelfCatalog:
    """Immutable Zone -> Rack -> Shelf directory and optional SKU physical specs."""

    racks_by_zone: Mapping[str, tuple[Rack, ...]]
    shelves: Mapping[str, Shelf] = field(init=False)
    racks: Mapping[str, Rack] = field(init=False)
    item_specs: Mapping[str, ItemPhysicalSpec] = field(default_factory=dict)
    is_synthetic: bool = True
    catalog_label: str = SYNTHETIC_CATALOG_LABEL

    @classmethod
    def build(
        cls,
        racks: Iterable[Rack],
        item_specs: Iterable[ItemPhysicalSpec] = (),
        *,
        layout: WarehouseLayout | None = None,
        registered_empty_zones: Iterable[str] = (),
        is_synthetic: bool = True,
        catalog_label: str = SYNTHETIC_CATALOG_LABEL,
    ) -> WarehouseShelfCatalog:
        by_zone: dict[str, list[Rack]] = {}
        for zid in registered_empty_zones:
            _require_id(zid, "zone_id")
            by_zone.setdefault(zid, [])
        for rack in racks:
            by_zone.setdefault(rack.zone_id, []).append(rack)

        if layout is not None:
            for zid, zone_racks in by_zone.items():
                if zid not in layout.zones:
                    raise UnknownReferenceError(f"Shelf catalog references unknown zone {zid!r}")
                zone = layout.zone(zid)
                for rack in zone_racks:
                    for shelf in rack.shelves:
                        if not shelf.allowed_storage_classes.issubset(zone.storage_classes):
                            extra = sorted(
                                c.value for c in (shelf.allowed_storage_classes - zone.storage_classes)
                            )
                            raise ValidationError(
                                f"Shelf {shelf.shelf_id} allows storage classes {extra} "
                                f"not supported by parent zone {zid}"
                            )

        spec_map: dict[str, ItemPhysicalSpec] = {}
        for spec in item_specs:
            if spec.sku_id in spec_map:
                raise ValidationError(f"Duplicate ItemPhysicalSpec for SKU {spec.sku_id!r}")
            if layout is not None and spec.sku_id not in layout.skus:
                raise UnknownReferenceError(
                    f"ItemPhysicalSpec references unknown SKU {spec.sku_id!r}"
                )
            spec_map[spec.sku_id] = spec

        normalized_zones = {
            zid: tuple(sorted(zracks, key=lambda r: r.rack_id))
            for zid, zracks in sorted(by_zone.items())
        }
        return cls(
            racks_by_zone=normalized_zones,
            item_specs=spec_map,
            is_synthetic=is_synthetic,
            catalog_label=catalog_label,
        )

    def __post_init__(self) -> None:
        _require_id(self.catalog_label, "catalog_label")
        if not isinstance(self.is_synthetic, bool):
            raise ValidationError("is_synthetic must be a bool")

        rack_map: dict[str, Rack] = {}
        shelf_map: dict[str, Shelf] = {}
        zone_map: dict[str, tuple[Rack, ...]] = {}

        for zid, racks in sorted(self.racks_by_zone.items()):
            _require_id(zid, "zone_id")
            ordered_racks = tuple(sorted(racks, key=lambda r: r.rack_id))
            for rack in ordered_racks:
                if rack.zone_id != zid:
                    raise ValidationError(
                        f"Rack {rack.rack_id} has zone_id {rack.zone_id!r}, filed under {zid!r}"
                    )
                if rack.rack_id in rack_map:
                    raise ValidationError(f"Duplicate rack_id {rack.rack_id!r} in catalog")
                rack_map[rack.rack_id] = rack
                for shelf in rack.shelves:
                    if shelf.shelf_id in shelf_map:
                        raise ValidationError(f"Duplicate shelf_id {shelf.shelf_id!r} in catalog")
                    shelf_map[shelf.shelf_id] = shelf
            zone_map[zid] = ordered_racks

        specs_copy = dict(self.item_specs)
        for sid, spec in specs_copy.items():
            if spec.sku_id != sid:
                raise ValidationError(
                    f"ItemPhysicalSpec key {sid!r} does not match spec.sku_id {spec.sku_id!r}"
                )

        object.__setattr__(self, "racks_by_zone", MappingProxyType(zone_map))
        object.__setattr__(self, "racks", MappingProxyType(rack_map))
        object.__setattr__(self, "shelves", MappingProxyType(shelf_map))
        object.__setattr__(self, "item_specs", MappingProxyType(specs_copy))

    def shelves_in_zone(self, zone_id: str) -> tuple[Shelf, ...]:
        """All shelves in ``zone_id`` ordered deterministically by ``(level, rack_id, shelf_id)``."""
        racks = self.racks_by_zone.get(zone_id, ())
        all_shelves = [shelf for rack in racks for shelf in rack.shelves]
        all_shelves.sort(key=lambda s: (s.level, s.rack_id, s.shelf_id))
        return tuple(all_shelves)


@dataclass(frozen=True, slots=True)
class ShelfAllocation:
    """Verified shelf reservation for an action."""

    zone_id: str
    rack_id: str
    shelf_id: str
    sku_id: str
    quantity: int
    allocated_volume_m3: Decimal
    allocated_weight_kg: Decimal
    remaining_shelf_volume_m3: Decimal
    remaining_shelf_weight_kg: Decimal


@dataclass(frozen=True)
class ActionShelfRecommendation:
    """Post-planning shelf identification result for one zone-level action."""

    action_id: str
    action_type: str  # "direct_putaway" | "relocation"
    sku_id: str
    target_zone_id: str
    quantity: int
    status: ShelfIdentificationStatus
    rack_id: str | None = None
    shelf_id: str | None = None
    required_volume_m3: Decimal | None = None
    required_weight_kg: Decimal | None = None
    allocation: ShelfAllocation | None = None
    reason: str = ""
    shelf_rejections: Mapping[str, tuple[ShelfRejectionCode, ...]] = field(default_factory=dict)
    is_synthetic_shelf_data: bool = True
    verified_checks: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        frozen_rej = {
            sid: tuple(codes) for sid, codes in sorted(self.shelf_rejections.items())
        }
        object.__setattr__(self, "shelf_rejections", MappingProxyType(frozen_rej))
        object.__setattr__(self, "verified_checks", tuple(self.verified_checks))


@dataclass(frozen=True)
class PlanShelfIdentificationResult:
    """Aggregate post-planning shelf recommendations for a :class:`CandidatePlan`.

    Never mutates or overrides the input ``CandidatePlan`` or ``PlanEvaluation``.
    """

    strategy_name: str
    plan_status: PlanStatus
    identification_executed: bool
    recommendations: tuple[ActionShelfRecommendation, ...] = ()
    skipped_reason: str | None = None
    is_synthetic_shelf_data: bool = True
    catalog_label: str = SYNTHETIC_CATALOG_LABEL
    verified_checks: tuple[str, ...] = VERIFICATION_CHECKS

    def __post_init__(self) -> None:
        object.__setattr__(self, "recommendations", tuple(self.recommendations))
        object.__setattr__(self, "verified_checks", tuple(self.verified_checks))

    @property
    def by_action_id(self) -> Mapping[str, ActionShelfRecommendation]:
        return MappingProxyType({r.action_id: r for r in self.recommendations})

    @property
    def assigned_count(self) -> int:
        return sum(1 for r in self.recommendations if r.status is ShelfIdentificationStatus.ASSIGNED)

    @property
    def no_suitable_shelf_count(self) -> int:
        return sum(
            1
            for r in self.recommendations
            if r.status is ShelfIdentificationStatus.NO_SUITABLE_SHELF
        )

    @property
    def unverified_count(self) -> int:
        return sum(
            1 for r in self.recommendations if r.status is ShelfIdentificationStatus.UNVERIFIED
        )


@dataclass
class _WorkingShelfState:
    shelf: Shelf
    occupied_volume_m3: Decimal
    occupied_weight_kg: Decimal
    present_sku_ids: set[str]
    has_unverified_weight: bool = False

    @property
    def free_volume_m3(self) -> Decimal:
        return max(Decimal("0"), self.shelf.capacity_m3 - self.occupied_volume_m3)

    @property
    def free_weight_kg(self) -> Decimal:
        return max(Decimal("0"), self.shelf.max_weight_kg - self.occupied_weight_kg)


class ShelfReservationTracker:
    """Isolated working state tracking existing + proposed shelf allocations across actions.

    Prevents double-booking shelf volume, shelf weight, or single-SKU / co-storage
    exclusivity across multiple sequential recommendations without mutating
    :class:`WarehouseShelfCatalog` or :class:`Inventory`.
    """

    def __init__(
        self,
        layout: WarehouseLayout,
        catalog: WarehouseShelfCatalog,
        snapshot: InventorySnapshot | None = None,
    ) -> None:
        self._layout = layout
        self._catalog = catalog
        self._states: dict[str, _WorkingShelfState] = {
            sid: _WorkingShelfState(
                shelf=shelf,
                occupied_volume_m3=shelf.occupied_volume_m3,
                occupied_weight_kg=shelf.occupied_weight_kg,
                present_sku_ids=set(shelf.existing_sku_ids),
            )
            for sid, shelf in catalog.shelves.items()
        }

        if snapshot is not None:
            for stock_key, qty in sorted(
                snapshot.quantities.items(), key=lambda kv: kv[0].sort_tuple()
            ):
                if qty <= 0 or stock_key.shelf_id is None:
                    continue
                state = self._states.get(stock_key.shelf_id)
                if state is None or state.shelf.zone_id != stock_key.zone_id:
                    continue
                if stock_key.sku_id in layout.skus:
                    vol = layout.sku(stock_key.sku_id).volume_for(qty)
                    state.occupied_volume_m3 += vol
                spec = catalog.item_specs.get(stock_key.sku_id)
                if spec is not None and spec.unit_weight_kg is not None:
                    state.occupied_weight_kg += spec.unit_weight_kg * qty
                else:
                    state.has_unverified_weight = True
                state.present_sku_ids.add(stock_key.sku_id)

    def identify_for_action(
        self,
        action: DirectPutawayAction | RelocationAction,
        *,
        parent_plan_status: PlanStatus = PlanStatus.FEASIBLE,
        is_plan_rejected: bool = False,
    ) -> ActionShelfRecommendation:
        """Identify a deterministic shelf in ``action.target_zone_id`` and reserve capacity."""
        action_type = (
            "direct_putaway" if isinstance(action, DirectPutawayAction) else "relocation"
        )

        if is_plan_rejected or parent_plan_status is not PlanStatus.FEASIBLE:
            reason = (
                "Parent plan evaluation has constraint violations (rejected)."
                if is_plan_rejected
                else f"Parent plan status is {parent_plan_status.value}; shelf identification skipped."
            )
            return ActionShelfRecommendation(
                action_id=action.action_id,
                action_type=action_type,
                sku_id=action.sku_id,
                target_zone_id=action.target_zone_id,
                quantity=action.quantity,
                status=ShelfIdentificationStatus.SKIPPED_NON_FEASIBLE,
                reason=reason,
                is_synthetic_shelf_data=self._catalog.is_synthetic,
            )

        if action.sku_id not in self._layout.skus:
            return ActionShelfRecommendation(
                action_id=action.action_id,
                action_type=action_type,
                sku_id=action.sku_id,
                target_zone_id=action.target_zone_id,
                quantity=action.quantity,
                status=ShelfIdentificationStatus.UNVERIFIED,
                reason=f"SKU {action.sku_id!r} is not defined in WarehouseLayout.",
                is_synthetic_shelf_data=self._catalog.is_synthetic,
            )

        if action.target_zone_id not in self._layout.zones:
            return ActionShelfRecommendation(
                action_id=action.action_id,
                action_type=action_type,
                sku_id=action.sku_id,
                target_zone_id=action.target_zone_id,
                quantity=action.quantity,
                status=ShelfIdentificationStatus.UNVERIFIED,
                reason=f"Target zone {action.target_zone_id!r} is not defined in WarehouseLayout.",
                is_synthetic_shelf_data=self._catalog.is_synthetic,
            )

        sku = self._layout.sku(action.sku_id)
        target_zone = self._layout.zone(action.target_zone_id)
        required_vol = sku.volume_for(action.quantity)

        if not is_storage_compatible(sku, target_zone):
            return ActionShelfRecommendation(
                action_id=action.action_id,
                action_type=action_type,
                sku_id=action.sku_id,
                target_zone_id=action.target_zone_id,
                quantity=action.quantity,
                status=ShelfIdentificationStatus.NO_SUITABLE_SHELF,
                required_volume_m3=required_vol,
                reason=(
                    f"SKU {sku.sku_id} ({sku.storage_class.value}) is incompatible with "
                    f"target zone {target_zone.zone_id}."
                ),
                is_synthetic_shelf_data=self._catalog.is_synthetic,
            )

        spec = self._catalog.item_specs.get(sku.sku_id)
        if spec is None:
            return ActionShelfRecommendation(
                action_id=action.action_id,
                action_type=action_type,
                sku_id=action.sku_id,
                target_zone_id=action.target_zone_id,
                quantity=action.quantity,
                status=ShelfIdentificationStatus.UNVERIFIED,
                required_volume_m3=required_vol,
                reason=f"Missing ItemPhysicalSpec (dimensions and weight) for SKU {sku.sku_id!r}.",
                is_synthetic_shelf_data=self._catalog.is_synthetic,
            )

        missing_fields: list[str] = []
        if spec.dimensions_m is None:
            missing_fields.append("dimensions_m")
        if spec.unit_weight_kg is None:
            missing_fields.append("unit_weight_kg")
        if missing_fields:
            return ActionShelfRecommendation(
                action_id=action.action_id,
                action_type=action_type,
                sku_id=action.sku_id,
                target_zone_id=action.target_zone_id,
                quantity=action.quantity,
                status=ShelfIdentificationStatus.UNVERIFIED,
                required_volume_m3=required_vol,
                reason=(
                    f"Missing required physical item data ({', '.join(missing_fields)}) "
                    f"for SKU {sku.sku_id!r}."
                ),
                is_synthetic_shelf_data=self._catalog.is_synthetic,
            )

        assert spec.dimensions_m is not None
        assert spec.unit_weight_kg is not None
        required_weight = spec.unit_weight_kg * action.quantity

        if action.target_zone_id not in self._catalog.racks_by_zone:
            return ActionShelfRecommendation(
                action_id=action.action_id,
                action_type=action_type,
                sku_id=action.sku_id,
                target_zone_id=action.target_zone_id,
                quantity=action.quantity,
                status=ShelfIdentificationStatus.UNVERIFIED,
                required_volume_m3=required_vol,
                required_weight_kg=required_weight,
                reason=(
                    f"No shelf catalog entries registered for target zone {action.target_zone_id!r}."
                ),
                is_synthetic_shelf_data=self._catalog.is_synthetic,
            )

        zone_shelves = self._catalog.shelves_in_zone(action.target_zone_id)
        if not zone_shelves:
            return ActionShelfRecommendation(
                action_id=action.action_id,
                action_type=action_type,
                sku_id=action.sku_id,
                target_zone_id=action.target_zone_id,
                quantity=action.quantity,
                status=ShelfIdentificationStatus.NO_SUITABLE_SHELF,
                required_volume_m3=required_vol,
                required_weight_kg=required_weight,
                reason=f"Target zone {action.target_zone_id!r} has zero configured shelves.",
                is_synthetic_shelf_data=self._catalog.is_synthetic,
            )

        rejections: dict[str, list[ShelfRejectionCode]] = {}
        eligible_states: list[_WorkingShelfState] = []
        blocked_only_by_unverified_weight = False

        for shelf in zone_shelves:
            state = self._states[shelf.shelf_id]
            codes = self._evaluate_shelf(
                sku=sku,
                spec=spec,
                required_vol=required_vol,
                required_weight=required_weight,
                state=state,
            )
            if not codes:
                eligible_states.append(state)
            else:
                rejections[shelf.shelf_id] = codes
                if codes == [ShelfRejectionCode.UNVERIFIED_EXISTING_WEIGHT]:
                    blocked_only_by_unverified_weight = True

        if not eligible_states:
            if blocked_only_by_unverified_weight:
                return ActionShelfRecommendation(
                    action_id=action.action_id,
                    action_type=action_type,
                    sku_id=action.sku_id,
                    target_zone_id=action.target_zone_id,
                    quantity=action.quantity,
                    status=ShelfIdentificationStatus.UNVERIFIED,
                    required_volume_m3=required_vol,
                    required_weight_kg=required_weight,
                    reason=(
                        f"Candidate shelf(s) in zone {action.target_zone_id} hold existing stock "
                        f"with unverified weight; cannot verify weight safety."
                    ),
                    shelf_rejections=rejections,
                    is_synthetic_shelf_data=self._catalog.is_synthetic,
                )
            return ActionShelfRecommendation(
                action_id=action.action_id,
                action_type=action_type,
                sku_id=action.sku_id,
                target_zone_id=action.target_zone_id,
                quantity=action.quantity,
                status=ShelfIdentificationStatus.NO_SUITABLE_SHELF,
                required_volume_m3=required_vol,
                required_weight_kg=required_weight,
                reason=(
                    f"No shelf in zone {action.target_zone_id} satisfied capacity, dimensions, "
                    f"weight, and compatibility checks for {action.quantity} units of {sku.sku_id}."
                ),
                shelf_rejections=rejections,
                is_synthetic_shelf_data=self._catalog.is_synthetic,
            )

        # Deterministic selection:
        # 1. Lowest shelf level (ground-up ergonomic preference)
        # 2. Same-SKU affinity (consolidate onto shelves already holding this SKU)
        # 3. Lexical rack_id, then lexical shelf_id
        eligible_states.sort(
            key=lambda st: (
                st.shelf.level,
                0 if sku.sku_id in st.present_sku_ids else 1,
                st.shelf.rack_id,
                st.shelf.shelf_id,
            )
        )
        chosen = eligible_states[0]
        chosen.occupied_volume_m3 += required_vol
        chosen.occupied_weight_kg += required_weight
        chosen.present_sku_ids.add(sku.sku_id)

        allocation = ShelfAllocation(
            zone_id=chosen.shelf.zone_id,
            rack_id=chosen.shelf.rack_id,
            shelf_id=chosen.shelf.shelf_id,
            sku_id=sku.sku_id,
            quantity=action.quantity,
            allocated_volume_m3=required_vol,
            allocated_weight_kg=required_weight,
            remaining_shelf_volume_m3=chosen.free_volume_m3,
            remaining_shelf_weight_kg=chosen.free_weight_kg,
        )
        return ActionShelfRecommendation(
            action_id=action.action_id,
            action_type=action_type,
            sku_id=action.sku_id,
            target_zone_id=action.target_zone_id,
            quantity=action.quantity,
            status=ShelfIdentificationStatus.ASSIGNED,
            rack_id=chosen.shelf.rack_id,
            shelf_id=chosen.shelf.shelf_id,
            required_volume_m3=required_vol,
            required_weight_kg=required_weight,
            allocation=allocation,
            reason=(
                f"Assigned to {chosen.shelf.rack_id} / {chosen.shelf.shelf_id} "
                f"(level {chosen.shelf.level})."
            ),
            shelf_rejections=rejections,
            is_synthetic_shelf_data=self._catalog.is_synthetic,
            verified_checks=VERIFICATION_CHECKS,
        )

    def _evaluate_shelf(
        self,
        *,
        sku: SKU,
        spec: ItemPhysicalSpec,
        required_vol: Decimal,
        required_weight: Decimal,
        state: _WorkingShelfState,
    ) -> list[ShelfRejectionCode]:
        shelf = state.shelf
        codes: list[ShelfRejectionCode] = []

        if sku.storage_class not in shelf.allowed_storage_classes:
            codes.append(ShelfRejectionCode.STORAGE_CLASS_INCOMPATIBLE)

        if shelf.allowed_sku_ids is not None and sku.sku_id not in shelf.allowed_sku_ids:
            codes.append(ShelfRejectionCode.SKU_NOT_ALLOWED)

        other_skus = state.present_sku_ids - {sku.sku_id}
        if not shelf.allow_mixed_skus and other_skus:
            codes.append(ShelfRejectionCode.MIXED_SKU_NOT_ALLOWED)

        if other_skus:
            co_storage_conflict = bool(spec.incompatible_sku_ids & other_skus)
            if not co_storage_conflict:
                for existing_id in other_skus:
                    existing_spec = self._catalog.item_specs.get(existing_id)
                    if existing_spec is not None and sku.sku_id in existing_spec.incompatible_sku_ids:
                        co_storage_conflict = True
                        break
            if co_storage_conflict:
                codes.append(ShelfRejectionCode.INCOMPATIBLE_CO_STORAGE)

        assert spec.dimensions_m is not None
        if not spec.dimensions_m.fits_within(shelf.dimensions_m, allow_planar_rotation=True):
            codes.append(ShelfRejectionCode.DIMENSIONS_EXCEED_SHELF)

        if required_vol > state.free_volume_m3:
            codes.append(ShelfRejectionCode.INSUFFICIENT_VOLUME_CAPACITY)

        if state.has_unverified_weight:
            codes.append(ShelfRejectionCode.UNVERIFIED_EXISTING_WEIGHT)
        elif required_weight > state.free_weight_kg:
            codes.append(ShelfRejectionCode.WEIGHT_LIMIT_EXCEEDED)

        return codes


def _action_execution_sort_key(
    action: DirectPutawayAction | RelocationAction,
) -> tuple[datetime, int, str]:
    kind_rank = 0 if isinstance(action, RelocationAction) else 1
    return (action.timestamp, kind_rank, action.action_id)


def identify_shelves_for_plan(
    plan: CandidatePlan,
    layout: WarehouseLayout,
    catalog: WarehouseShelfCatalog,
    *,
    snapshot: InventorySnapshot | None = None,
    evaluation: PlanEvaluation | None = None,
) -> PlanShelfIdentificationResult:
    """Identify Rack/Shelf locations for all actions in an existing feasible plan.

    Protects existing decisions:
    - If ``plan.status`` is ``NO_MOVE`` or ``INFEASIBLE``, returns immediately
      with ``identification_executed=False`` and zero shelf assignments.
    - If ``evaluation`` is provided and has constraint violations
      (``not evaluation.is_valid``), treats the plan as rejected and skips shelf
      assignment.
    """
    if evaluation is not None and evaluation.plan != plan:
        raise ValidationError("evaluation.plan does not match the provided CandidatePlan")

    if plan.status is PlanStatus.NO_MOVE:
        return PlanShelfIdentificationResult(
            strategy_name=plan.strategy_name,
            plan_status=PlanStatus.NO_MOVE,
            identification_executed=False,
            recommendations=(),
            skipped_reason="Plan status is NO_MOVE; no-move decisions are never overridden.",
            is_synthetic_shelf_data=catalog.is_synthetic,
            catalog_label=catalog.catalog_label,
        )

    if plan.status is PlanStatus.INFEASIBLE:
        return PlanShelfIdentificationResult(
            strategy_name=plan.strategy_name,
            plan_status=PlanStatus.INFEASIBLE,
            identification_executed=False,
            recommendations=(),
            skipped_reason=(
                "Plan status is INFEASIBLE; infeasible decisions are never overridden."
            ),
            is_synthetic_shelf_data=catalog.is_synthetic,
            catalog_label=catalog.catalog_label,
        )

    if evaluation is not None and not evaluation.is_valid:
        return PlanShelfIdentificationResult(
            strategy_name=plan.strategy_name,
            plan_status=plan.status,
            identification_executed=False,
            recommendations=(),
            skipped_reason=(
                f"Plan evaluation reported {evaluation.kpis.constraint_violation_count} "
                f"constraint violation(s); rejected plans are never overridden."
            ),
            is_synthetic_shelf_data=catalog.is_synthetic,
            catalog_label=catalog.catalog_label,
        )

    if plan.is_no_move:
        return PlanShelfIdentificationResult(
            strategy_name=plan.strategy_name,
            plan_status=plan.status,
            identification_executed=False,
            recommendations=(),
            skipped_reason="Plan contains zero move actions; no-move plans are never overridden.",
            is_synthetic_shelf_data=catalog.is_synthetic,
            catalog_label=catalog.catalog_label,
        )

    all_actions: list[DirectPutawayAction | RelocationAction] = [
        *plan.relocations,
        *plan.direct_putaways,
    ]
    all_actions.sort(key=_action_execution_sort_key)

    tracker = ShelfReservationTracker(layout=layout, catalog=catalog, snapshot=snapshot)
    recommendations = [
        tracker.identify_for_action(action, parent_plan_status=plan.status)
        for action in all_actions
    ]
    return PlanShelfIdentificationResult(
        strategy_name=plan.strategy_name,
        plan_status=plan.status,
        identification_executed=True,
        recommendations=tuple(recommendations),
        skipped_reason=None,
        is_synthetic_shelf_data=catalog.is_synthetic,
        catalog_label=catalog.catalog_label,
    )


def identify_shelves_for_evaluation(
    evaluation: PlanEvaluation,
    layout: WarehouseLayout,
    catalog: WarehouseShelfCatalog,
    *,
    snapshot: InventorySnapshot | None = None,
) -> PlanShelfIdentificationResult:
    """Convenience wrapper running post-planning shelf identification on a :class:`PlanEvaluation`."""
    return identify_shelves_for_plan(
        evaluation.plan,
        layout,
        catalog,
        snapshot=snapshot,
        evaluation=evaluation,
    )


# ---------------------------------------------------------------------------
# Clearly labelled synthetic shelf & physical-item generator for demonstrations
# ---------------------------------------------------------------------------
_SYNTHETIC_CLASS_DENSITY_KG_PER_M3: Mapping[StorageClass, Decimal] = MappingProxyType(
    {
        StorageClass.AMBIENT: Decimal("180"),
        StorageClass.BULK: Decimal("220"),
        StorageClass.CHILLED: Decimal("240"),
        StorageClass.FROZEN: Decimal("260"),
        StorageClass.HAZMAT: Decimal("200"),
    }
)


def _synthetic_item_dimensions(unit_volume_m3: Decimal) -> Dimensions3D:
    """Derive deterministic carton/pallet 3D dimensions consistent with ``unit_volume_m3``."""
    if unit_volume_m3 <= Decimal("0.25"):
        width = Decimal("0.50")
        height = Decimal("0.50")
    elif unit_volume_m3 <= Decimal("1.00"):
        width = Decimal("0.80")
        height = Decimal("1.00")
    else:
        width = Decimal("1.00")
        height = Decimal("1.25")
    length = (unit_volume_m3 / (width * height)).quantize(Decimal("0.01"))
    if length * width * height < unit_volume_m3:
        length += Decimal("0.01")
    return Dimensions3D(length_m=max(Decimal("0.20"), length), width_m=width, height_m=height)


def build_synthetic_shelf_catalog(
    source: WarehouseLayout | Inventory | InventorySnapshot,
    *,
    racks_per_zone: int = 5,
    levels_per_rack: int = 3,
    seed: int = DEFAULT_SEED,
) -> WarehouseShelfCatalog:
    """Build a deterministic, explicitly labelled ``SYNTHETIC_DEMO_SHELF_CATALOG``.

    - Partitions each zone's ``capacity_m3`` evenly across ``racks_per_zone * levels_per_rack``
      synthetic shelf bays so aggregate shelf capacity matches zone capacity.
    - When ``source`` is an :class:`Inventory` or :class:`InventorySnapshot`,
      deterministically distributes *unshelved* (``shelf_id is None``) opening stock
      across shelves in each zone so demonstrations reflect realistic opening shelf
      occupancy without double-counting any shelf-tagged ``StockKey`` records.
    - ``seed`` is accepted for API symmetry with :mod:`mycospace.synthetic`; the
      mapping is purely deterministic.
    """
    _ = seed  # Reserved for deterministic API symmetry; generation uses exact arithmetic.
    _require_positive_int(racks_per_zone, "racks_per_zone")
    _require_positive_int(levels_per_rack, "levels_per_rack")

    if isinstance(source, Inventory):
        snapshot: InventorySnapshot | None = source.snapshot()
        layout = source.layout
    elif isinstance(source, InventorySnapshot):
        snapshot = source
        layout = source.layout
    elif isinstance(source, WarehouseLayout):
        snapshot = None
        layout = source
    else:
        raise ValidationError(
            "source must be a WarehouseLayout, Inventory, or InventorySnapshot"
        )

    item_specs: list[ItemPhysicalSpec] = []
    for sku_id in sorted(layout.skus):
        sku = layout.sku(sku_id)
        dims = _synthetic_item_dimensions(sku.unit_volume_m3)
        density = _SYNTHETIC_CLASS_DENSITY_KG_PER_M3[sku.storage_class]
        unit_weight = max(
            Decimal("1.00"),
            (sku.unit_volume_m3 * density).quantize(Decimal("0.01")),
        )
        item_specs.append(
            ItemPhysicalSpec(
                sku_id=sku.sku_id,
                dimensions_m=dims,
                unit_weight_kg=unit_weight,
                is_synthetic=True,
            )
        )
    spec_by_sku = {s.sku_id: s for s in item_specs}

    total_shelves_per_zone = racks_per_zone * levels_per_rack
    all_racks: list[Rack] = []

    for zone_id in sorted(layout.zones):
        zone = layout.zone(zone_id)
        base_shelf_cap = (zone.capacity_m3 / Decimal(total_shelves_per_zone)).quantize(
            Decimal("0.01")
        )
        # Ensure exact sum of shelf capacities equals zone.capacity_m3
        shelf_caps = [base_shelf_cap] * total_shelves_per_zone
        remainder = zone.capacity_m3 - (base_shelf_cap * total_shelves_per_zone)
        if remainder > 0:
            shelf_caps[-1] += remainder
        elif remainder < 0:
            # Adjust downward slightly on base if rounding overshot
            base_floor = (
                (zone.capacity_m3 * Decimal("100")) // Decimal(total_shelves_per_zone)
            ) / Decimal("100")
            shelf_caps = [base_floor] * total_shelves_per_zone
            shelf_caps[-1] += zone.capacity_m3 - (base_floor * total_shelves_per_zone)

        # Distribute unshelved (shelf_id is None) opening stock evenly/sequentially across shelves
        occ_vol_per_shelf = [Decimal("0")] * total_shelves_per_zone
        occ_wt_per_shelf = [Decimal("0")] * total_shelves_per_zone
        skus_per_shelf: list[set[str]] = [set() for _ in range(total_shelves_per_zone)]

        if snapshot is not None:
            unshelved_items = [
                (k.sku_id, qty)
                for k, qty in sorted(
                    snapshot.quantities.items(), key=lambda kv: kv[0].sort_tuple()
                )
                if k.zone_id == zone_id and k.shelf_id is None and qty > 0
            ]
            cursor = 0
            for sku_id, qty in unshelved_items:
                sku = layout.sku(sku_id)
                unit_w = spec_by_sku[sku_id].unit_weight_kg or Decimal("0")
                # Spread units round-robin across shelves in the zone so every bay has realistic
                # balanced headroom while preserving exact zone opening volume & weight.
                base_units, extra_units = divmod(qty, total_shelves_per_zone)
                for idx in range(total_shelves_per_zone):
                    slot = (cursor + idx) % total_shelves_per_zone
                    u = base_units + (1 if idx < extra_units else 0)
                    if u <= 0:
                        continue
                    add_vol = sku.volume_for(u)
                    if occ_vol_per_shelf[slot] + add_vol <= shelf_caps[slot]:
                        occ_vol_per_shelf[slot] += add_vol
                        occ_wt_per_shelf[slot] += unit_w * u
                        skus_per_shelf[slot].add(sku_id)
                    else:
                        # Fallback to first shelf with sufficient free volume
                        for alt in range(total_shelves_per_zone):
                            if occ_vol_per_shelf[alt] + add_vol <= shelf_caps[alt]:
                                occ_vol_per_shelf[alt] += add_vol
                                occ_wt_per_shelf[alt] += unit_w * u
                                skus_per_shelf[alt].add(sku_id)
                                break
                cursor = (cursor + 1) % total_shelves_per_zone

        shelf_idx = 0
        for r_num in range(1, racks_per_zone + 1):
            rack_id = f"Z{zone_id}-R{r_num:02d}"
            rack_shelves: list[Shelf] = []
            for lvl in range(1, levels_per_rack + 1):
                shelf_id = f"{rack_id}-S{lvl:02d}"
                cap_m3 = shelf_caps[shelf_idx]
                # Synthetic clear-opening envelope sized comfortably above unit dimensions
                bay_width = Decimal("2.40")
                bay_height = Decimal("2.20")
                bay_length = max(
                    Decimal("3.00"),
                    (cap_m3 / (bay_width * Decimal("1.80"))).quantize(Decimal("0.01")),
                )
                # Structural load rating: 350 kg per m³ of shelf capacity (min 1500 kg)
                max_weight = max(
                    Decimal("1500.00"),
                    (cap_m3 * Decimal("350")).quantize(Decimal("0.01")),
                )
                # Guarantee occupied weight never exceeds synthetic rating
                max_weight = max(max_weight, occ_wt_per_shelf[shelf_idx] + Decimal("500.00"))

                rack_shelves.append(
                    Shelf(
                        shelf_id=shelf_id,
                        rack_id=rack_id,
                        zone_id=zone_id,
                        level=lvl,
                        dimensions_m=Dimensions3D(bay_length, bay_width, bay_height),
                        capacity_m3=cap_m3,
                        max_weight_kg=max_weight,
                        allowed_storage_classes=zone.storage_classes,
                        occupied_volume_m3=occ_vol_per_shelf[shelf_idx],
                        occupied_weight_kg=occ_wt_per_shelf[shelf_idx],
                        existing_sku_ids=frozenset(skus_per_shelf[shelf_idx]),
                        is_synthetic=True,
                    )
                )
                shelf_idx += 1

            all_racks.append(
                Rack(
                    rack_id=rack_id,
                    zone_id=zone_id,
                    name=f"Synthetic Zone {zone_id} Rack {r_num:02d}",
                    shelves=tuple(rack_shelves),
                    is_synthetic=True,
                )
            )

    return WarehouseShelfCatalog.build(
        all_racks,
        item_specs,
        layout=layout,
        is_synthetic=True,
        catalog_label=SYNTHETIC_CATALOG_LABEL,
    )
