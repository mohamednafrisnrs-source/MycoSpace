"""Phase 5: Custom Warehouse Configuration, Product Catalog, and CSV Import/Export.

Maps user-entered or CSV-imported warehouse definitions into MycoSpace's tested
Phase 1–4.5 domain models (:class:`~mycospace.layout.WarehouseLayout`,
:class:`~mycospace.inventory.Inventory`,
:class:`~mycospace.planning.PlanningInput`,
:class:`~mycospace.learning.EpisodeScenarioSpec`, and
:class:`~mycospace.shelf_identification.WarehouseShelfCatalog`) without modifying
any optimization, conductance learning, simulation, or baseline strategy logic.

Key guarantees:
- Distinguishes gross building volume (``length_m * width_m * height_m``) from
  usable zone storage capacity and usable shelf bay capacity.
- Performs atomic (all-or-nothing) multi-CSV validation with row-level errors;
  invalid uploads never partially mutate session state.
- Keeps all draft and compiled state purely in-memory values so each Streamlit
  browser session remains strictly isolated with zero server-side persistence.
- Never silently falls back to synthetic warehouse values in Custom Mode.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import csv
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import io
import json
from types import MappingProxyType
import zipfile

from .errors import MycoSpaceError
from .inventory import Inventory
from .layout import WarehouseLayout, is_storage_compatible
from .ledger import apply_event_to, order_events
from .learning import DEFAULT_EPISODE_DURATION_HOURS, EpisodeScenarioSpec, EpisodeWindow
from .models import (
    SKU,
    EventType,
    InventoryEvent,
    InventoryRecord,
    Route,
    StockKey,
    StorageClass,
    Zone,
)
from .planning import PlanningInput
from .shelf_identification import (
    Dimensions3D,
    ItemPhysicalSpec,
    Rack,
    Shelf,
    WarehouseShelfCatalog,
)

VALID_STORAGE_CLASSES: frozenset[str] = frozenset(c.value for c in StorageClass)
VALID_EVENT_TYPES: frozenset[str] = frozenset(e.value for e in EventType)

CSV_TABLE_NAMES: tuple[str, ...] = (
    "zones",
    "routes",
    "shelves",
    "products",
    "inventory",
    "events",
)

CSV_SCHEMAS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "zones": (
            "zone_id",
            "name",
            "capacity_m3",
            "storage_classes",
            "warning_threshold_pct",
        ),
        "routes": (
            "route_id",
            "origin_zone_id",
            "destination_zone_id",
            "distance_m",
        ),
        "shelves": (
            "shelf_id",
            "rack_id",
            "zone_id",
            "level",
            "length_m",
            "width_m",
            "height_m",
            "capacity_m3",
            "max_weight_kg",
            "allowed_storage_classes",
            "allow_mixed_skus",
            "allowed_sku_ids",
        ),
        "products": (
            "sku_id",
            "name",
            "storage_class",
            "unit_volume_m3",
            "length_m",
            "width_m",
            "height_m",
            "unit_weight_kg",
            "incompatible_sku_ids",
        ),
        "inventory": (
            "sku_id",
            "zone_id",
            "quantity",
            "shelf_id",
        ),
        "events": (
            "event_id",
            "timestamp",
            "event_type",
            "sku_id",
            "zone_id",
            "quantity",
            "shelf_id",
            "episode",
            "note",
        ),
    }
)

CSV_REQUIRED_COLUMNS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "zones": frozenset({"zone_id", "name", "capacity_m3", "storage_classes"}),
        "routes": frozenset({"route_id", "origin_zone_id", "destination_zone_id", "distance_m"}),
        "shelves": frozenset(
            {
                "shelf_id",
                "rack_id",
                "zone_id",
                "level",
                "length_m",
                "width_m",
                "height_m",
                "capacity_m3",
                "max_weight_kg",
                "allowed_storage_classes",
            }
        ),
        "products": frozenset({"sku_id", "name", "storage_class", "unit_volume_m3"}),
        "inventory": frozenset({"sku_id", "zone_id", "quantity"}),
        "events": frozenset(
            {"event_id", "timestamp", "event_type", "sku_id", "zone_id", "quantity"}
        ),
    }
)


# ---------------------------------------------------------------------------
# Serializable Draft Dataclasses (Session-Isolated Configuration State)
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class WarehouseEnvelopeDraft:
    warehouse_name: str = "Custom Facility"
    length_m: str = "60.0"
    width_m: str = "40.0"
    height_m: str = "10.0"


@dataclass(frozen=True, slots=True)
class ZoneDraft:
    zone_id: str
    name: str
    capacity_m3: str
    storage_classes: str  # Pipe or comma separated, e.g. "ambient|bulk"
    warning_threshold_pct: str = "95"


@dataclass(frozen=True, slots=True)
class RouteDraft:
    route_id: str
    origin_zone_id: str
    destination_zone_id: str
    distance_m: str


@dataclass(frozen=True, slots=True)
class ShelfDraft:
    shelf_id: str
    rack_id: str
    zone_id: str
    level: str
    length_m: str
    width_m: str
    height_m: str
    capacity_m3: str
    max_weight_kg: str
    allowed_storage_classes: str
    allow_mixed_skus: str = "true"
    allowed_sku_ids: str = ""


@dataclass(frozen=True, slots=True)
class ProductDraft:
    sku_id: str
    name: str
    storage_class: str
    unit_volume_m3: str
    length_m: str = ""
    width_m: str = ""
    height_m: str = ""
    unit_weight_kg: str = ""
    incompatible_sku_ids: str = ""


@dataclass(frozen=True, slots=True)
class InventoryDraft:
    sku_id: str
    zone_id: str
    quantity: str
    shelf_id: str = ""


@dataclass(frozen=True, slots=True)
class EventDraft:
    event_id: str
    timestamp: str
    event_type: str
    sku_id: str
    zone_id: str
    quantity: str
    shelf_id: str = ""
    episode: str = "1"
    note: str = ""


@dataclass(frozen=True)
class CustomWarehouseConfigDraft:
    """Complete user-editable custom warehouse state stored per browser session."""

    envelope: WarehouseEnvelopeDraft = field(default_factory=WarehouseEnvelopeDraft)
    zones: tuple[ZoneDraft, ...] = ()
    routes: tuple[RouteDraft, ...] = ()
    shelves: tuple[ShelfDraft, ...] = ()
    products: tuple[ProductDraft, ...] = ()
    inventory: tuple[InventoryDraft, ...] = ()
    events: tuple[EventDraft, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "zones", tuple(self.zones))
        object.__setattr__(self, "routes", tuple(self.routes))
        object.__setattr__(self, "shelves", tuple(self.shelves))
        object.__setattr__(self, "products", tuple(self.products))
        object.__setattr__(self, "inventory", tuple(self.inventory))
        object.__setattr__(self, "events", tuple(self.events))


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    """Structured row-level or cross-table validation failure."""

    table: str
    row_number: int | None
    field: str
    message: str


@dataclass(frozen=True, slots=True)
class SkuShelfFitSummary:
    """Phase 4.5 shelf compatibility and single-unit physical fit summary for one SKU."""

    sku_id: str
    compatible_zone_ids: tuple[str, ...]
    fitting_shelf_ids: tuple[str, ...]
    has_physical_specs: bool
    status_label: str  # "FITS", "NO_SHELF_FIT", "UNVERIFIED_SPECS", or "NO_SHELVES_CONFIGURED"
    note: str


@dataclass(frozen=True)
class CompiledCustomWarehouse:
    """Validated custom warehouse mapped directly to MycoSpace engine objects."""

    warehouse_name: str
    building_dimensions_m: Dimensions3D
    gross_volume_m3: Decimal
    usable_zone_capacity_m3: Decimal
    non_storage_volume_m3: Decimal
    usable_shelf_capacity_m3: Decimal
    layout: WarehouseLayout
    inventory: Inventory
    shelf_catalog: WarehouseShelfCatalog
    episode_scenarios: tuple[EpisodeScenarioSpec, ...]
    sku_shelf_fit: Mapping[str, SkuShelfFitSummary]

    def __post_init__(self) -> None:
        object.__setattr__(self, "episode_scenarios", tuple(self.episode_scenarios))
        object.__setattr__(self, "sku_shelf_fit", MappingProxyType(dict(self.sku_shelf_fit)))


@dataclass(frozen=True)
class CustomWarehouseValidationReport:
    """Complete validation + compilation report for a :class:`CustomWarehouseConfigDraft`."""

    issues: tuple[ValidationIssue, ...]
    readiness_blockers: tuple[str, ...]
    gross_volume_m3: Decimal | None
    usable_zone_capacity_m3: Decimal
    non_storage_volume_m3: Decimal | None
    usable_shelf_capacity_m3: Decimal
    sku_shelf_fit: Mapping[str, SkuShelfFitSummary]
    compiled: CompiledCustomWarehouse | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "issues", tuple(self.issues))
        object.__setattr__(self, "readiness_blockers", tuple(self.readiness_blockers))
        object.__setattr__(self, "sku_shelf_fit", MappingProxyType(dict(self.sku_shelf_fit)))

    @property
    def is_valid(self) -> bool:
        return len(self.issues) == 0

    @property
    def is_simulation_ready(self) -> bool:
        return self.is_valid and len(self.readiness_blockers) == 0 and self.compiled is not None


@dataclass(frozen=True)
class CsvTablePreview:
    """Parsed preview rows for one uploaded CSV file."""

    filename: str
    table_name: str | None
    columns: tuple[str, ...]
    rows: tuple[Mapping[str, str], ...]


@dataclass(frozen=True)
class CsvUploadValidationResult:
    """Atomic multi-CSV upload result. ``accepted_draft`` is ``None`` if any error exists."""

    is_valid: bool
    issues: tuple[ValidationIssue, ...]
    previews: tuple[CsvTablePreview, ...]
    updated_tables: tuple[str, ...]
    accepted_draft: CustomWarehouseConfigDraft | None
    validation_report: CustomWarehouseValidationReport | None


# ---------------------------------------------------------------------------
# Parsing & Validation Helpers
# ---------------------------------------------------------------------------
def _split_tokens(raw: str) -> list[str]:
    cleaned = str(raw).strip()
    if not cleaned:
        return []
    normalized = cleaned.replace("|", ",").replace(";", ",")
    return [tok.strip() for tok in normalized.split(",") if tok.strip()]


def _parse_pos_decimal(
    raw: str,
    *,
    table: str,
    row_number: int | None,
    field_name: str,
    issues: list[ValidationIssue],
) -> Decimal | None:
    cleaned = str(raw).strip()
    if not cleaned:
        issues.append(ValidationIssue(table, row_number, field_name, f"{field_name} is required."))
        return None
    try:
        val = Decimal(cleaned)
    except InvalidOperation:
        issues.append(
            ValidationIssue(
                table, row_number, field_name, f"Invalid decimal number {raw!r} for {field_name}."
            )
        )
        return None
    if not val.is_finite():
        issues.append(
            ValidationIssue(table, row_number, field_name, f"{field_name} must be finite.")
        )
        return None
    if val <= Decimal("0"):
        issues.append(
            ValidationIssue(
                table, row_number, field_name, f"{field_name} must be > 0 (got {val})."
            )
        )
        return None
    return val


def _parse_pos_int(
    raw: str,
    *,
    table: str,
    row_number: int | None,
    field_name: str,
    issues: list[ValidationIssue],
) -> int | None:
    cleaned = str(raw).strip()
    if not cleaned:
        issues.append(ValidationIssue(table, row_number, field_name, f"{field_name} is required."))
        return None
    try:
        # Reject floats like "3.5" or "3.0"
        val = int(cleaned)
    except ValueError:
        issues.append(
            ValidationIssue(
                table, row_number, field_name, f"{field_name} must be a whole integer (got {raw!r})."
            )
        )
        return None
    if val <= 0:
        issues.append(
            ValidationIssue(
                table, row_number, field_name, f"{field_name} must be > 0 (got {val})."
            )
        )
        return None
    return val


def _parse_bool(
    raw: str,
    *,
    table: str,
    row_number: int | None,
    field_name: str,
    issues: list[ValidationIssue],
) -> bool | None:
    cleaned = str(raw).strip().lower()
    if cleaned in ("true", "1", "yes", "y", ""):
        return True
    if cleaned in ("false", "0", "no", "n"):
        return False
    issues.append(
        ValidationIssue(
            table,
            row_number,
            field_name,
            f"Invalid boolean {raw!r} for {field_name}; expected true/false.",
        )
    )
    return None


def _parse_storage_classes(
    raw: str,
    *,
    table: str,
    row_number: int | None,
    field_name: str,
    issues: list[ValidationIssue],
) -> frozenset[StorageClass] | None:
    tokens = [t.lower() for t in _split_tokens(raw)]
    if not tokens:
        issues.append(
            ValidationIssue(
                table,
                row_number,
                field_name,
                f"At least one storage class is required ({', '.join(sorted(VALID_STORAGE_CLASSES))}).",
            )
        )
        return None
    invalid = [t for t in tokens if t not in VALID_STORAGE_CLASSES]
    if invalid:
        issues.append(
            ValidationIssue(
                table,
                row_number,
                field_name,
                f"Unknown storage class(es) {invalid}; valid options: {sorted(VALID_STORAGE_CLASSES)}.",
            )
        )
        return None
    return frozenset(StorageClass(t) for t in tokens)


def _parse_iso_timestamp(
    raw: str,
    *,
    table: str,
    row_number: int | None,
    field_name: str,
    issues: list[ValidationIssue],
) -> datetime | None:
    cleaned = str(raw).strip()
    if not cleaned:
        issues.append(ValidationIssue(table, row_number, field_name, "timestamp is required."))
        return None
    iso_str = cleaned[:-1] + "+00:00" if cleaned.endswith(("Z", "z")) else cleaned
    try:
        dt = datetime.fromisoformat(iso_str)
    except ValueError:
        issues.append(
            ValidationIssue(
                table,
                row_number,
                field_name,
                f"Invalid ISO-8601 timestamp {raw!r} (example: 2027-03-01T08:00:00Z).",
            )
        )
        return None
    if dt.tzinfo is None or dt.utcoffset() is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


# ---------------------------------------------------------------------------
# Full Cross-Table Validation & Engine Compilation
# ---------------------------------------------------------------------------
def validate_and_compile_custom_warehouse(
    draft: CustomWarehouseConfigDraft,
) -> CustomWarehouseValidationReport:
    """Validate every table and cross-reference in ``draft`` and compile engine models if valid."""
    issues: list[ValidationIssue] = []

    # 1. Warehouse physical envelope
    wh_name = str(draft.envelope.warehouse_name).strip()
    if not wh_name:
        issues.append(
            ValidationIssue("envelope", None, "warehouse_name", "Warehouse name cannot be empty.")
        )
    wh_l = _parse_pos_decimal(
        draft.envelope.length_m,
        table="envelope",
        row_number=None,
        field_name="length_m",
        issues=issues,
    )
    wh_w = _parse_pos_decimal(
        draft.envelope.width_m,
        table="envelope",
        row_number=None,
        field_name="width_m",
        issues=issues,
    )
    wh_h = _parse_pos_decimal(
        draft.envelope.height_m,
        table="envelope",
        row_number=None,
        field_name="height_m",
        issues=issues,
    )
    building_dims: Dimensions3D | None = None
    gross_volume: Decimal | None = None
    if wh_l is not None and wh_w is not None and wh_h is not None:
        building_dims = Dimensions3D(wh_l, wh_w, wh_h)
        gross_volume = building_dims.bounding_volume_m3

    # 2. Zones
    zones_by_id: dict[str, Zone] = {}
    usable_zone_cap = Decimal("0")
    for idx, zd in enumerate(draft.zones, start=1):
        zid = str(zd.zone_id).strip()
        zname = str(zd.name).strip()
        if not zid:
            issues.append(ValidationIssue("zones", idx, "zone_id", "zone_id cannot be empty."))
        elif zid in zones_by_id:
            issues.append(ValidationIssue("zones", idx, "zone_id", f"Duplicate zone_id {zid!r}."))
        if not zname:
            issues.append(ValidationIssue("zones", idx, "name", "Zone name cannot be empty."))
        cap = _parse_pos_decimal(
            zd.capacity_m3, table="zones", row_number=idx, field_name="capacity_m3", issues=issues
        )
        classes = _parse_storage_classes(
            zd.storage_classes,
            table="zones",
            row_number=idx,
            field_name="storage_classes",
            issues=issues,
        )
        thresh_raw = str(zd.warning_threshold_pct).strip() or "95"
        thresh_pct = _parse_pos_decimal(
            thresh_raw,
            table="zones",
            row_number=idx,
            field_name="warning_threshold_pct",
            issues=issues,
        )
        thresh_frac: Decimal | None = None
        if thresh_pct is not None:
            if thresh_pct > Decimal("100"):
                issues.append(
                    ValidationIssue(
                        "zones",
                        idx,
                        "warning_threshold_pct",
                        f"warning_threshold_pct must be <= 100 (got {thresh_pct}).",
                    )
                )
            else:
                thresh_frac = (thresh_pct / Decimal("100")).quantize(Decimal("0.0001"))

        if cap is not None:
            usable_zone_cap += cap

        if (
            zid
            and zid not in zones_by_id
            and zname
            and cap is not None
            and classes is not None
            and thresh_frac is not None
            and thresh_frac > Decimal("0")
        ):
            zones_by_id[zid] = Zone(
                zone_id=zid,
                name=zname,
                capacity_m3=cap,
                storage_classes=classes,
                warning_threshold=thresh_frac,
            )

    non_storage_vol: Decimal | None = None
    if gross_volume is not None:
        non_storage_vol = gross_volume - usable_zone_cap
        if usable_zone_cap > gross_volume:
            issues.append(
                ValidationIssue(
                    "envelope",
                    None,
                    "capacity_m3",
                    f"Total usable zone capacity ({usable_zone_cap:.2f} m³) exceeds gross warehouse "
                    f"building volume ({gross_volume:.2f} m³).",
                )
            )

    # 3. Directed Routes
    routes_by_id: dict[str, Route] = {}
    for idx, rd in enumerate(draft.routes, start=1):
        rid = str(rd.route_id).strip()
        orig = str(rd.origin_zone_id).strip()
        dest = str(rd.destination_zone_id).strip()
        if not rid:
            issues.append(ValidationIssue("routes", idx, "route_id", "route_id cannot be empty."))
        elif rid in routes_by_id:
            issues.append(
                ValidationIssue("routes", idx, "route_id", f"Duplicate route_id {rid!r}.")
            )
        if not orig:
            issues.append(
                ValidationIssue("routes", idx, "origin_zone_id", "origin_zone_id is required.")
            )
        elif orig not in zones_by_id:
            issues.append(
                ValidationIssue(
                    "routes", idx, "origin_zone_id", f"Unknown origin_zone_id {orig!r}."
                )
            )
        if not dest:
            issues.append(
                ValidationIssue(
                    "routes", idx, "destination_zone_id", "destination_zone_id is required."
                )
            )
        elif dest not in zones_by_id:
            issues.append(
                ValidationIssue(
                    "routes", idx, "destination_zone_id", f"Unknown destination_zone_id {dest!r}."
                )
            )
        if orig and dest and orig == dest:
            issues.append(
                ValidationIssue(
                    "routes",
                    idx,
                    "destination_zone_id",
                    f"Route {rid or idx}: origin and destination must differ ({orig!r}).",
                )
            )
        dist = _parse_pos_decimal(
            rd.distance_m, table="routes", row_number=idx, field_name="distance_m", issues=issues
        )
        if (
            rid
            and rid not in routes_by_id
            and orig in zones_by_id
            and dest in zones_by_id
            and orig != dest
            and dist is not None
        ):
            routes_by_id[rid] = Route(rid, orig, dest, dist)

    # 4. Products (SKUs + Optional Physical Specs)
    skus_by_id: dict[str, SKU] = {}
    raw_product_rows: list[
        tuple[int, str, Dimensions3D | None, Decimal | None, list[str]]
    ] = []
    for idx, pd_row in enumerate(draft.products, start=1):
        sid = str(pd_row.sku_id).strip()
        sname = str(pd_row.name).strip()
        if not sid:
            issues.append(ValidationIssue("products", idx, "sku_id", "sku_id cannot be empty."))
        elif sid in skus_by_id:
            issues.append(ValidationIssue("products", idx, "sku_id", f"Duplicate sku_id {sid!r}."))
        if not sname:
            issues.append(ValidationIssue("products", idx, "name", "Product name cannot be empty."))
        sc_raw = str(pd_row.storage_class).strip().lower()
        sc_enum: StorageClass | None = None
        if sc_raw not in VALID_STORAGE_CLASSES:
            issues.append(
                ValidationIssue(
                    "products",
                    idx,
                    "storage_class",
                    f"Invalid storage_class {pd_row.storage_class!r}; expected one of {sorted(VALID_STORAGE_CLASSES)}.",
                )
            )
        else:
            sc_enum = StorageClass(sc_raw)

        uvol = _parse_pos_decimal(
            pd_row.unit_volume_m3,
            table="products",
            row_number=idx,
            field_name="unit_volume_m3",
            issues=issues,
        )

        # Optional dimensions: if any of length/width/height is provided, all 3 are required
        dim_strs = (
            str(pd_row.length_m).strip(),
            str(pd_row.width_m).strip(),
            str(pd_row.height_m).strip(),
        )
        item_dims: Dimensions3D | None = None
        if any(dim_strs):
            if not all(dim_strs):
                issues.append(
                    ValidationIssue(
                        "products",
                        idx,
                        "dimensions",
                        "Provide all three dimensions (length_m, width_m, height_m) or leave all blank.",
                    )
                )
            else:
                il = _parse_pos_decimal(
                    dim_strs[0], table="products", row_number=idx, field_name="length_m", issues=issues
                )
                iw = _parse_pos_decimal(
                    dim_strs[1], table="products", row_number=idx, field_name="width_m", issues=issues
                )
                ih = _parse_pos_decimal(
                    dim_strs[2], table="products", row_number=idx, field_name="height_m", issues=issues
                )
                if il is not None and iw is not None and ih is not None:
                    item_dims = Dimensions3D(il, iw, ih)

        uweight: Decimal | None = None
        if str(pd_row.unit_weight_kg).strip():
            uweight = _parse_pos_decimal(
                pd_row.unit_weight_kg,
                table="products",
                row_number=idx,
                field_name="unit_weight_kg",
                issues=issues,
            )

        incomp_tokens = _split_tokens(pd_row.incompatible_sku_ids)

        if sid and sid not in skus_by_id and sname and sc_enum is not None and uvol is not None:
            skus_by_id[sid] = SKU(
                sku_id=sid,
                name=sname,
                unit_volume_m3=uvol,
                storage_class=sc_enum,
            )
            raw_product_rows.append((idx, sid, item_dims, uweight, incomp_tokens))

    item_specs_by_id: dict[str, ItemPhysicalSpec] = {}
    for idx, sid, item_dims, uweight, incomp_tokens in raw_product_rows:
        bad_refs = [other for other in incomp_tokens if other not in skus_by_id]
        if bad_refs:
            issues.append(
                ValidationIssue(
                    "products",
                    idx,
                    "incompatible_sku_ids",
                    f"Unknown incompatible_sku_ids {bad_refs} on SKU {sid!r}.",
                )
            )
            continue
        if sid in incomp_tokens:
            issues.append(
                ValidationIssue(
                    "products",
                    idx,
                    "incompatible_sku_ids",
                    f"SKU {sid!r} cannot be marked incompatible with itself.",
                )
            )
            continue
        item_specs_by_id[sid] = ItemPhysicalSpec(
            sku_id=sid,
            dimensions_m=item_dims,
            unit_weight_kg=uweight,
            incompatible_sku_ids=frozenset(incomp_tokens),
            is_synthetic=False,
        )

    # 5. Racks & Shelves
    shelves_by_id: dict[str, Shelf] = {}
    rack_zone_owner: dict[str, str] = {}
    shelves_by_rack: dict[str, list[Shelf]] = {}
    shelf_cap_by_zone: dict[str, Decimal] = {}
    usable_shelf_cap = Decimal("0")

    for idx, sd in enumerate(draft.shelves, start=1):
        sh_id = str(sd.shelf_id).strip()
        rk_id = str(sd.rack_id).strip()
        z_id = str(sd.zone_id).strip()
        if not sh_id:
            issues.append(ValidationIssue("shelves", idx, "shelf_id", "shelf_id cannot be empty."))
        elif sh_id in shelves_by_id:
            issues.append(
                ValidationIssue("shelves", idx, "shelf_id", f"Duplicate shelf_id {sh_id!r}.")
            )
        if not rk_id:
            issues.append(ValidationIssue("shelves", idx, "rack_id", "rack_id cannot be empty."))
        if not z_id:
            issues.append(ValidationIssue("shelves", idx, "zone_id", "zone_id is required."))
        elif z_id not in zones_by_id:
            issues.append(
                ValidationIssue("shelves", idx, "zone_id", f"Unknown zone_id {z_id!r}.")
            )
        if rk_id and z_id:
            prev_z = rack_zone_owner.get(rk_id)
            if prev_z is not None and prev_z != z_id:
                issues.append(
                    ValidationIssue(
                        "shelves",
                        idx,
                        "rack_id",
                        f"rack_id {rk_id!r} cannot span multiple zones ({prev_z!r} and {z_id!r}).",
                    )
                )
            else:
                rack_zone_owner[rk_id] = z_id

        lvl = _parse_pos_int(
            sd.level, table="shelves", row_number=idx, field_name="level", issues=issues
        )
        sl = _parse_pos_decimal(
            sd.length_m, table="shelves", row_number=idx, field_name="length_m", issues=issues
        )
        sw = _parse_pos_decimal(
            sd.width_m, table="shelves", row_number=idx, field_name="width_m", issues=issues
        )
        sh = _parse_pos_decimal(
            sd.height_m, table="shelves", row_number=idx, field_name="height_m", issues=issues
        )
        scap = _parse_pos_decimal(
            sd.capacity_m3, table="shelves", row_number=idx, field_name="capacity_m3", issues=issues
        )
        swmax = _parse_pos_decimal(
            sd.max_weight_kg,
            table="shelves",
            row_number=idx,
            field_name="max_weight_kg",
            issues=issues,
        )
        sclasses = _parse_storage_classes(
            sd.allowed_storage_classes,
            table="shelves",
            row_number=idx,
            field_name="allowed_storage_classes",
            issues=issues,
        )
        mixed_ok = _parse_bool(
            sd.allow_mixed_skus,
            table="shelves",
            row_number=idx,
            field_name="allow_mixed_skus",
            issues=issues,
        )
        allowed_sku_tokens = _split_tokens(sd.allowed_sku_ids)
        unknown_allowed = [tok for tok in allowed_sku_tokens if tok not in skus_by_id]
        if unknown_allowed:
            issues.append(
                ValidationIssue(
                    "shelves",
                    idx,
                    "allowed_sku_ids",
                    f"Unknown allowed_sku_ids {unknown_allowed} on shelf {sh_id or idx}.",
                )
            )

        shelf_dims: Dimensions3D | None = None
        if sl is not None and sw is not None and sh is not None:
            shelf_dims = Dimensions3D(sl, sw, sh)
            if building_dims is not None and not shelf_dims.fits_within(
                building_dims, allow_planar_rotation=True
            ):
                issues.append(
                    ValidationIssue(
                        "shelves",
                        idx,
                        "dimensions",
                        f"Shelf {sh_id or idx} dimensions ({sl}×{sw}×{sh} m) exceed warehouse "
                        f"building dimensions ({building_dims.length_m}×{building_dims.width_m}×{building_dims.height_m} m).",
                    )
                )

        if z_id in zones_by_id and sclasses is not None:
            parent_zone = zones_by_id[z_id]
            if not sclasses.issubset(parent_zone.storage_classes):
                extra = sorted(c.value for c in (sclasses - parent_zone.storage_classes))
                issues.append(
                    ValidationIssue(
                        "shelves",
                        idx,
                        "allowed_storage_classes",
                        f"Shelf {sh_id or idx} allows {extra}, which parent zone {z_id!r} does not support.",
                    )
                )

        if scap is not None:
            usable_shelf_cap += scap
            if z_id:
                shelf_cap_by_zone[z_id] = shelf_cap_by_zone.get(z_id, Decimal("0")) + scap

        if (
            sh_id
            and sh_id not in shelves_by_id
            and rk_id
            and z_id in zones_by_id
            and rack_zone_owner.get(rk_id) == z_id
            and lvl is not None
            and shelf_dims is not None
            and scap is not None
            and swmax is not None
            and sclasses is not None
            and sclasses.issubset(zones_by_id[z_id].storage_classes)
            and mixed_ok is not None
            and not unknown_allowed
        ):
            shelf_obj = Shelf(
                shelf_id=sh_id,
                rack_id=rk_id,
                zone_id=z_id,
                level=lvl,
                dimensions_m=shelf_dims,
                capacity_m3=scap,
                max_weight_kg=swmax,
                allowed_storage_classes=sclasses,
                allowed_sku_ids=frozenset(allowed_sku_tokens) if allowed_sku_tokens else None,
                allow_mixed_skus=mixed_ok,
                is_synthetic=False,
            )
            shelves_by_id[sh_id] = shelf_obj
            shelves_by_rack.setdefault(rk_id, []).append(shelf_obj)

    for z_id, total_sh_cap in sorted(shelf_cap_by_zone.items()):
        if z_id in zones_by_id and total_sh_cap > zones_by_id[z_id].capacity_m3:
            issues.append(
                ValidationIssue(
                    "shelves",
                    None,
                    "capacity_m3",
                    f"Zone {z_id!r} shelf capacities sum to {total_sh_cap:.2f} m³, exceeding zone "
                    f"usable capacity ({zones_by_id[z_id].capacity_m3:.2f} m³).",
                )
            )

    # Compute SKU -> Shelf physical fit summary using Phase 4.5 rules
    sku_shelf_fit: dict[str, SkuShelfFitSummary] = {}
    for sid in sorted(skus_by_id):
        sku = skus_by_id[sid]
        spec = item_specs_by_id.get(sid)
        compat_zones = tuple(
            zid for zid in sorted(zones_by_id) if is_storage_compatible(sku, zones_by_id[zid])
        )
        has_specs = (
            spec is not None and spec.dimensions_m is not None and spec.unit_weight_kg is not None
        )
        if not shelves_by_id:
            sku_shelf_fit[sid] = SkuShelfFitSummary(
                sku_id=sid,
                compatible_zone_ids=compat_zones,
                fitting_shelf_ids=(),
                has_physical_specs=has_specs,
                status_label="NO_SHELVES_CONFIGURED",
                note="No shelves configured yet; shelf fit will report NO_SUITABLE_SHELF/UNVERIFIED.",
            )
        elif not has_specs:
            sku_shelf_fit[sid] = SkuShelfFitSummary(
                sku_id=sid,
                compatible_zone_ids=compat_zones,
                fitting_shelf_ids=(),
                has_physical_specs=False,
                status_label="UNVERIFIED_SPECS",
                note="Dimensions or unit weight missing; Phase 4.5 returns UNVERIFIED.",
            )
        else:
            assert spec is not None and spec.dimensions_m is not None and spec.unit_weight_kg is not None
            fitting: list[str] = []
            for sh_id in sorted(shelves_by_id):
                sh_obj = shelves_by_id[sh_id]
                if sku.storage_class not in sh_obj.allowed_storage_classes:
                    continue
                if sh_obj.allowed_sku_ids is not None and sid not in sh_obj.allowed_sku_ids:
                    continue
                if not spec.dimensions_m.fits_within(
                    sh_obj.dimensions_m, allow_planar_rotation=True
                ):
                    continue
                if sku.unit_volume_m3 > sh_obj.capacity_m3:
                    continue
                if spec.unit_weight_kg > sh_obj.max_weight_kg:
                    continue
                fitting.append(sh_id)
            sku_shelf_fit[sid] = SkuShelfFitSummary(
                sku_id=sid,
                compatible_zone_ids=compat_zones,
                fitting_shelf_ids=tuple(fitting),
                has_physical_specs=True,
                status_label="FITS" if fitting else "NO_SHELF_FIT",
                note=(
                    f"Fits {len(fitting)} of {len(shelves_by_id)} configured shelf bay(s)."
                    if fitting
                    else "Exceeds dimensions, volume, weight, or class of all configured shelves."
                ),
            )

    # 6. Initial Inventory & Shelf Assignments
    inventory_records: list[InventoryRecord] = []
    seen_stock_keys: set[StockKey] = set()
    zone_inv_vol: dict[str, Decimal] = {}
    shelf_inv_vol: dict[str, Decimal] = {}
    shelf_inv_wt: dict[str, Decimal] = {}
    shelf_inv_skus: dict[str, set[str]] = {}

    for idx, inv_d in enumerate(draft.inventory, start=1):
        sid = str(inv_d.sku_id).strip()
        zid = str(inv_d.zone_id).strip()
        sh_raw = str(inv_d.shelf_id).strip()
        sh_opt = sh_raw if sh_raw else None

        if not sid:
            issues.append(ValidationIssue("inventory", idx, "sku_id", "sku_id is required."))
        elif sid not in skus_by_id:
            issues.append(ValidationIssue("inventory", idx, "sku_id", f"Unknown sku_id {sid!r}."))
        if not zid:
            issues.append(ValidationIssue("inventory", idx, "zone_id", "zone_id is required."))
        elif zid not in zones_by_id:
            issues.append(
                ValidationIssue("inventory", idx, "zone_id", f"Unknown zone_id {zid!r}.")
            )
        qty = _parse_pos_int(
            inv_d.quantity, table="inventory", row_number=idx, field_name="quantity", issues=issues
        )

        if sh_opt is not None:
            if sh_opt not in shelves_by_id:
                issues.append(
                    ValidationIssue("inventory", idx, "shelf_id", f"Unknown shelf_id {sh_opt!r}.")
                )
            elif zid in zones_by_id and shelves_by_id[sh_opt].zone_id != zid:
                issues.append(
                    ValidationIssue(
                        "inventory",
                        idx,
                        "shelf_id",
                        f"Shelf {sh_opt!r} belongs to zone {shelves_by_id[sh_opt].zone_id!r}, not {zid!r}.",
                    )
                )

        if sid not in skus_by_id or zid not in zones_by_id or qty is None:
            continue

        sku = skus_by_id[sid]
        zone = zones_by_id[zid]
        if not is_storage_compatible(sku, zone):
            issues.append(
                ValidationIssue(
                    "inventory",
                    idx,
                    "storage_class",
                    f"SKU {sid!r} ({sku.storage_class.value}) is incompatible with zone {zid!r}.",
                )
            )
            continue

        skey = StockKey(sid, zid, sh_opt)
        if skey in seen_stock_keys:
            issues.append(
                ValidationIssue(
                    "inventory",
                    idx,
                    "sku_id",
                    f"Duplicate opening inventory row for (sku_id={sid!r}, zone_id={zid!r}, shelf_id={sh_opt!r}).",
                )
            )
            continue
        seen_stock_keys.add(skey)

        row_vol = sku.volume_for(qty)
        zone_inv_vol[zid] = zone_inv_vol.get(zid, Decimal("0")) + row_vol

        if sh_opt is not None and sh_opt in shelves_by_id and shelves_by_id[sh_opt].zone_id == zid:
            shelf_obj = shelves_by_id[sh_opt]
            spec = item_specs_by_id.get(sid)

            if sku.storage_class not in shelf_obj.allowed_storage_classes:
                issues.append(
                    ValidationIssue(
                        "inventory",
                        idx,
                        "shelf_id",
                        f"SKU {sid!r} ({sku.storage_class.value}) is incompatible with shelf {sh_opt!r}.",
                    )
                )
            if shelf_obj.allowed_sku_ids is not None and sid not in shelf_obj.allowed_sku_ids:
                issues.append(
                    ValidationIssue(
                        "inventory",
                        idx,
                        "shelf_id",
                        f"Shelf {sh_opt!r} does not allow SKU {sid!r}.",
                    )
                )
            if spec is not None and spec.dimensions_m is not None:
                if not spec.dimensions_m.fits_within(
                    shelf_obj.dimensions_m, allow_planar_rotation=True
                ):
                    issues.append(
                        ValidationIssue(
                            "inventory",
                            idx,
                            "shelf_id",
                            f"SKU {sid!r} unit dimensions exceed clear opening of shelf {sh_opt!r}.",
                        )
                    )

            existing_on_sh = shelf_inv_skus.setdefault(sh_opt, set())
            other_on_sh = existing_on_sh - {sid}
            if not shelf_obj.allow_mixed_skus and other_on_sh:
                issues.append(
                    ValidationIssue(
                        "inventory",
                        idx,
                        "shelf_id",
                        f"Shelf {sh_opt!r} has allow_mixed_skus=False and already holds {sorted(other_on_sh)}.",
                    )
                )
            if other_on_sh and spec is not None:
                conflict = bool(spec.incompatible_sku_ids & other_on_sh)
                if not conflict:
                    for oth in other_on_sh:
                        oth_spec = item_specs_by_id.get(oth)
                        if oth_spec is not None and sid in oth_spec.incompatible_sku_ids:
                            conflict = True
                            break
                if conflict:
                    issues.append(
                        ValidationIssue(
                            "inventory",
                            idx,
                            "shelf_id",
                            f"SKU {sid!r} has co-storage incompatibility with existing stock on shelf {sh_opt!r}.",
                        )
                    )
            existing_on_sh.add(sid)

            shelf_inv_vol[sh_opt] = shelf_inv_vol.get(sh_opt, Decimal("0")) + row_vol
            if spec is not None and spec.unit_weight_kg is not None:
                shelf_inv_wt[sh_opt] = (
                    shelf_inv_wt.get(sh_opt, Decimal("0")) + spec.unit_weight_kg * qty
                )

        inventory_records.append(InventoryRecord(sid, zid, qty, sh_opt))

    for zid, used_vol in sorted(zone_inv_vol.items()):
        if used_vol > zones_by_id[zid].capacity_m3:
            issues.append(
                ValidationIssue(
                    "inventory",
                    None,
                    "quantity",
                    f"Opening inventory in zone {zid!r} ({used_vol:.2f} m³) exceeds zone capacity "
                    f"({zones_by_id[zid].capacity_m3:.2f} m³).",
                )
            )

    for sh_id, used_vol in sorted(shelf_inv_vol.items()):
        if used_vol > shelves_by_id[sh_id].capacity_m3:
            issues.append(
                ValidationIssue(
                    "inventory",
                    None,
                    "shelf_id",
                    f"Opening inventory on shelf {sh_id!r} ({used_vol:.2f} m³) exceeds shelf capacity "
                    f"({shelves_by_id[sh_id].capacity_m3:.2f} m³).",
                )
            )

    for sh_id, used_wt in sorted(shelf_inv_wt.items()):
        if used_wt > shelves_by_id[sh_id].max_weight_kg:
            issues.append(
                ValidationIssue(
                    "inventory",
                    None,
                    "shelf_id",
                    f"Opening inventory weight on shelf {sh_id!r} ({used_wt:.2f} kg) exceeds shelf "
                    f"max_weight_kg ({shelves_by_id[sh_id].max_weight_kg:.2f} kg).",
                )
            )

    # 7. Scenario Events
    events_by_episode: dict[int, list[InventoryEvent]] = {}
    seen_event_ids: set[str] = set()
    for idx, ev_d in enumerate(draft.events, start=1):
        ev_id = str(ev_d.event_id).strip()
        if not ev_id:
            issues.append(ValidationIssue("events", idx, "event_id", "event_id is required."))
        elif ev_id in seen_event_ids:
            issues.append(
                ValidationIssue("events", idx, "event_id", f"Duplicate event_id {ev_id!r}.")
            )

        ts = _parse_iso_timestamp(
            ev_d.timestamp, table="events", row_number=idx, field_name="timestamp", issues=issues
        )
        etype_raw = str(ev_d.event_type).strip().lower()
        etype: EventType | None = None
        if etype_raw not in VALID_EVENT_TYPES:
            issues.append(
                ValidationIssue(
                    "events",
                    idx,
                    "event_type",
                    f"Invalid event_type {ev_d.event_type!r}; expected 'inbound' or 'outbound'.",
                )
            )
        else:
            etype = EventType(etype_raw)

        sid = str(ev_d.sku_id).strip()
        zid = str(ev_d.zone_id).strip()
        if not sid:
            issues.append(ValidationIssue("events", idx, "sku_id", "sku_id is required."))
        elif sid not in skus_by_id:
            issues.append(ValidationIssue("events", idx, "sku_id", f"Unknown sku_id {sid!r}."))
        if not zid:
            issues.append(ValidationIssue("events", idx, "zone_id", "zone_id is required."))
        elif zid not in zones_by_id:
            issues.append(ValidationIssue("events", idx, "zone_id", f"Unknown zone_id {zid!r}."))

        qty = _parse_pos_int(
            ev_d.quantity, table="events", row_number=idx, field_name="quantity", issues=issues
        )
        sh_raw = str(ev_d.shelf_id).strip()
        sh_opt = sh_raw if sh_raw else None
        if sh_opt is not None:
            if sh_opt not in shelves_by_id:
                issues.append(
                    ValidationIssue("events", idx, "shelf_id", f"Unknown shelf_id {sh_opt!r}.")
                )
            elif zid in zones_by_id and shelves_by_id[sh_opt].zone_id != zid:
                issues.append(
                    ValidationIssue(
                        "events",
                        idx,
                        "shelf_id",
                        f"Shelf {sh_opt!r} belongs to zone {shelves_by_id[sh_opt].zone_id!r}, not {zid!r}.",
                    )
                )

        ep_raw = str(ev_d.episode).strip() or "1"
        ep_num = _parse_pos_int(
            ep_raw, table="events", row_number=idx, field_name="episode", issues=issues
        )

        if sid in skus_by_id and zid in zones_by_id:
            if not is_storage_compatible(skus_by_id[sid], zones_by_id[zid]):
                issues.append(
                    ValidationIssue(
                        "events",
                        idx,
                        "storage_class",
                        f"Event {ev_id or idx}: SKU {sid!r} ({skus_by_id[sid].storage_class.value}) "
                        f"is incompatible with zone {zid!r}.",
                    )
                )
                continue

        if (
            ev_id
            and ev_id not in seen_event_ids
            and ts is not None
            and etype is not None
            and sid in skus_by_id
            and zid in zones_by_id
            and qty is not None
            and ep_num is not None
            and (
                sh_opt is None
                or (sh_opt in shelves_by_id and shelves_by_id[sh_opt].zone_id == zid)
            )
        ):
            seen_event_ids.add(ev_id)
            events_by_episode.setdefault(ep_num, []).append(
                InventoryEvent(
                    event_id=ev_id,
                    timestamp=ts,
                    event_type=etype,
                    sku_id=sid,
                    zone_id=zid,
                    quantity=qty,
                    shelf_id=sh_opt,
                    note=str(ev_d.note).strip(),
                )
            )

    if events_by_episode:
        ep_keys = sorted(events_by_episode)
        expected_keys = list(range(1, len(ep_keys) + 1))
        if ep_keys != expected_keys:
            issues.append(
                ValidationIssue(
                    "events",
                    None,
                    "episode",
                    f"Episode numbers must be contiguous starting at 1 (got {ep_keys}).",
                )
            )

    # Readiness checks for simulation execution
    blockers: list[str] = []
    if len(zones_by_id) < 2:
        blockers.append(
            f"Configure at least 2 warehouse zones for inter-zone optimization (currently {len(zones_by_id)})."
        )
    if len(routes_by_id) < 1:
        blockers.append("Configure at least 1 directed route between zones.")
    if len(skus_by_id) < 1:
        blockers.append("Add at least 1 product (SKU) to the Product Catalog.")
    if not events_by_episode:
        blockers.append("Add at least 1 valid inbound/outbound scenario event.")

    compiled: CompiledCustomWarehouse | None = None
    if not issues and not blockers and building_dims is not None and gross_volume is not None:
        try:
            layout = WarehouseLayout.build(
                zones=zones_by_id.values(),
                skus=skus_by_id.values(),
                routes=routes_by_id.values(),
            )
            inv = Inventory(layout, inventory_records, enforce_capacity=True)

            racks_list = [
                Rack(
                    rack_id=rk_id,
                    zone_id=rack_zone_owner[rk_id],
                    name=f"Zone {rack_zone_owner[rk_id]} Rack {rk_id}",
                    shelves=tuple(rk_shelves),
                    is_synthetic=False,
                )
                for rk_id, rk_shelves in sorted(shelves_by_rack.items())
            ]
            empty_zones = sorted(set(zones_by_id) - set(rack_zone_owner.values()))
            shelf_catalog = WarehouseShelfCatalog.build(
                racks_list,
                item_specs_by_id.values(),
                layout=layout,
                registered_empty_zones=empty_zones,
                is_synthetic=False,
                catalog_label=f"CUSTOM_WAREHOUSE:{wh_name}",
            )

            # Verify chronological outbound stock feasibility per episode against opening snapshot
            base_snap = inv.snapshot()
            scenario_specs: list[EpisodeScenarioSpec] = []
            for ep_num in sorted(events_by_episode):
                ordered_ep_events = order_events(events_by_episode[ep_num])
                working_qty = dict(base_snap.quantities)
                working_vol = base_snap.zone_volumes()
                for ev in ordered_ep_events:
                    apply_event_to(layout, working_qty, working_vol, ev)

                pi = PlanningInput.from_inventory(base_snap, ordered_ep_events)
                t_start = ordered_ep_events[0].timestamp
                t_last = ordered_ep_events[-1].timestamp
                min_end = t_start + timedelta(
                    hours=float(DEFAULT_EPISODE_DURATION_HOURS)
                )
                win = EpisodeWindow(start=t_start, end=max(min_end, t_last))
                scenario_specs.append(
                    EpisodeScenarioSpec(
                        name=f"custom_ep{ep_num}",
                        planning_input=pi,
                        window=win,
                    )
                )

            compiled = CompiledCustomWarehouse(
                warehouse_name=wh_name,
                building_dimensions_m=building_dims,
                gross_volume_m3=gross_volume,
                usable_zone_capacity_m3=usable_zone_cap,
                non_storage_volume_m3=gross_volume - usable_zone_cap,
                usable_shelf_capacity_m3=usable_shelf_cap,
                layout=layout,
                inventory=inv,
                shelf_catalog=shelf_catalog,
                episode_scenarios=tuple(scenario_specs),
                sku_shelf_fit=sku_shelf_fit,
            )
        except MycoSpaceError as exc:
            issues.append(ValidationIssue("events", None, "simulation_check", str(exc)))

    if issues:
        blockers.insert(0, f"Resolve {len(issues)} validation error(s) before running simulation.")

    return CustomWarehouseValidationReport(
        issues=tuple(issues),
        readiness_blockers=tuple(blockers),
        gross_volume_m3=gross_volume,
        usable_zone_capacity_m3=usable_zone_cap,
        non_storage_volume_m3=non_storage_vol,
        usable_shelf_capacity_m3=usable_shelf_cap,
        sku_shelf_fit=sku_shelf_fit,
        compiled=compiled if not issues else None,
    )


# ---------------------------------------------------------------------------
# Sample Custom Warehouse & Downloadable CSV Templates / Export
# ---------------------------------------------------------------------------
def build_sample_custom_draft() -> CustomWarehouseConfigDraft:
    """Return a realistic, self-consistent 3-zone custom warehouse configuration.

    Includes an inbound surge on Zone Z-AMB with two competing routes (short Z-STG
    that fills near ceiling vs. spacious Z-BLK that drains at Hour 6) so users can
    test custom multi-episode adaptive learning and shelf placement immediately.
    """
    return CustomWarehouseConfigDraft(
        envelope=WarehouseEnvelopeDraft(
            warehouse_name="North Regional Hub",
            length_m="50.0",
            width_m="30.0",
            height_m="10.0",  # 15,000 m³ gross building volume
        ),
        zones=(
            ZoneDraft("Z-AMB", "Primary Ambient Racking", "400", "ambient", "95"),
            ZoneDraft("Z-BLK", "Overflow Bulk Bay", "600", "ambient|bulk", "95"),
            ZoneDraft("Z-STG", "Cross-Dock Staging", "300", "ambient|bulk", "95"),
            ZoneDraft("Z-CLD", "Chilled Vault", "200", "chilled", "95"),
        ),
        routes=(
            RouteDraft("RT-AMB-STG", "Z-AMB", "Z-STG", "25"),
            RouteDraft("RT-AMB-BLK", "Z-AMB", "Z-BLK", "28"),
            RouteDraft("RT-BLK-AMB", "Z-BLK", "Z-AMB", "28"),
            RouteDraft("RT-STG-BLK", "Z-STG", "Z-BLK", "35"),
        ),
        shelves=(
            ShelfDraft(
                "ZAMB-R1-S1", "ZAMB-R1", "Z-AMB", "1", "8.0", "2.4", "2.2", "120", "24000", "ambient"
            ),
            ShelfDraft(
                "ZAMB-R1-S2", "ZAMB-R1", "Z-AMB", "2", "8.0", "2.4", "2.2", "120", "24000", "ambient"
            ),
            ShelfDraft(
                "ZBLK-R1-S1", "ZBLK-R1", "Z-BLK", "1", "10.0", "2.5", "2.4", "150", "32000", "ambient|bulk"
            ),
            ShelfDraft(
                "ZBLK-R1-S2", "ZBLK-R1", "Z-BLK", "2", "10.0", "2.5", "2.4", "150", "32000", "ambient|bulk"
            ),
            ShelfDraft(
                "ZSTG-R1-S1", "ZSTG-R1", "Z-STG", "1", "8.0", "2.4", "2.2", "100", "20000", "ambient|bulk"
            ),
            ShelfDraft(
                "ZCLD-R1-S1", "ZCLD-R1", "Z-CLD", "1", "6.0", "2.0", "2.0", "80", "16000", "chilled"
            ),
        ),
        products=(
            ProductDraft(
                "SKU-AMB-01", "Dry Goods Euro-Pallet", "ambient", "1.20", "1.20", "0.80", "1.25", "220", ""
            ),
            ProductDraft(
                "SKU-BULK-01", "Industrial Resin Tote", "bulk", "2.00", "1.20", "1.20", "1.40", "450", ""
            ),
            ProductDraft(
                "SKU-CLD-01", "Chilled Dairy Crate", "chilled", "0.50", "0.80", "0.60", "1.05", "90", ""
            ),
        ),
        inventory=(
            InventoryDraft("SKU-AMB-01", "Z-AMB", "80", "ZAMB-R1-S1"),
            InventoryDraft("SKU-AMB-01", "Z-AMB", "80", "ZAMB-R1-S2"),
            InventoryDraft("SKU-AMB-01", "Z-AMB", "70", ""),
            InventoryDraft("SKU-BULK-01", "Z-BLK", "120", ""),
            InventoryDraft("SKU-BULK-01", "Z-STG", "100", ""),
            InventoryDraft("SKU-CLD-01", "Z-CLD", "80", "ZCLD-R1-S1"),
        ),
        events=(
            EventDraft(
                "CEV-001", "2027-03-01T09:00:00Z", "inbound", "SKU-BULK-01", "Z-BLK", "165", "", "1", "Morning bulk staging"
            ),
            EventDraft(
                "CEV-002", "2027-03-01T10:00:00Z", "inbound", "SKU-BULK-01", "Z-STG", "42", "", "1", "Cross-dock arrival"
            ),
            EventDraft(
                "CEV-003", "2027-03-01T12:00:00Z", "inbound", "SKU-AMB-01", "Z-AMB", "115", "", "1", "Primary ambient surge"
            ),
            EventDraft(
                "CEV-004", "2027-03-01T14:00:00Z", "outbound", "SKU-BULK-01", "Z-BLK", "140", "", "1", "Scheduled bulk dispatch"
            ),
            EventDraft(
                "CEV-005", "2027-03-01T18:00:00Z", "inbound", "SKU-AMB-01", "Z-AMB", "40", "", "1", "Afternoon ambient wave"
            ),
        ),
    )


def _rows_to_csv_string(columns: Sequence[str], rows: Iterable[Mapping[str, object]]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(columns), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({col: row.get(col, "") for col in columns})
    return buf.getvalue()


def export_custom_warehouse_csvs(draft: CustomWarehouseConfigDraft) -> dict[str, str]:
    """Serialize all six tables of ``draft`` to clean CSV text strings."""
    return {
        "zones.csv": _rows_to_csv_string(
            CSV_SCHEMAS["zones"],
            [
                {
                    "zone_id": z.zone_id,
                    "name": z.name,
                    "capacity_m3": z.capacity_m3,
                    "storage_classes": z.storage_classes,
                    "warning_threshold_pct": z.warning_threshold_pct,
                }
                for z in draft.zones
            ],
        ),
        "routes.csv": _rows_to_csv_string(
            CSV_SCHEMAS["routes"],
            [
                {
                    "route_id": r.route_id,
                    "origin_zone_id": r.origin_zone_id,
                    "destination_zone_id": r.destination_zone_id,
                    "distance_m": r.distance_m,
                }
                for r in draft.routes
            ],
        ),
        "shelves.csv": _rows_to_csv_string(
            CSV_SCHEMAS["shelves"],
            [
                {
                    "shelf_id": s.shelf_id,
                    "rack_id": s.rack_id,
                    "zone_id": s.zone_id,
                    "level": s.level,
                    "length_m": s.length_m,
                    "width_m": s.width_m,
                    "height_m": s.height_m,
                    "capacity_m3": s.capacity_m3,
                    "max_weight_kg": s.max_weight_kg,
                    "allowed_storage_classes": s.allowed_storage_classes,
                    "allow_mixed_skus": s.allow_mixed_skus,
                    "allowed_sku_ids": s.allowed_sku_ids,
                }
                for s in draft.shelves
            ],
        ),
        "products.csv": _rows_to_csv_string(
            CSV_SCHEMAS["products"],
            [
                {
                    "sku_id": p.sku_id,
                    "name": p.name,
                    "storage_class": p.storage_class,
                    "unit_volume_m3": p.unit_volume_m3,
                    "length_m": p.length_m,
                    "width_m": p.width_m,
                    "height_m": p.height_m,
                    "unit_weight_kg": p.unit_weight_kg,
                    "incompatible_sku_ids": p.incompatible_sku_ids,
                }
                for p in draft.products
            ],
        ),
        "inventory.csv": _rows_to_csv_string(
            CSV_SCHEMAS["inventory"],
            [
                {
                    "sku_id": i.sku_id,
                    "zone_id": i.zone_id,
                    "quantity": i.quantity,
                    "shelf_id": i.shelf_id,
                }
                for i in draft.inventory
            ],
        ),
        "events.csv": _rows_to_csv_string(
            CSV_SCHEMAS["events"],
            [
                {
                    "event_id": e.event_id,
                    "timestamp": e.timestamp,
                    "event_type": e.event_type,
                    "sku_id": e.sku_id,
                    "zone_id": e.zone_id,
                    "quantity": e.quantity,
                    "shelf_id": e.shelf_id,
                    "episode": e.episode,
                    "note": e.note,
                }
                for e in draft.events
            ],
        ),
    }


def build_csv_templates() -> dict[str, str]:
    """Return downloadable sample CSV templates for all six warehouse tables."""
    return export_custom_warehouse_csvs(build_sample_custom_draft())


def export_custom_warehouse_zip(draft: CustomWarehouseConfigDraft) -> bytes:
    """Package ``warehouse_envelope.json`` + all 6 CSV tables into an in-memory ZIP archive."""
    csv_files = export_custom_warehouse_csvs(draft)
    envelope_payload = {
        "warehouse_name": draft.envelope.warehouse_name,
        "length_m": draft.envelope.length_m,
        "width_m": draft.envelope.width_m,
        "height_m": draft.envelope.height_m,
    }
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("warehouse_envelope.json", json.dumps(envelope_payload, indent=2) + "\n")
        for fname, content in sorted(csv_files.items()):
            zf.writestr(fname, content)
    return mem.getvalue()


def _identify_csv_table(filename: str, fieldnames: Sequence[str]) -> str | None:
    lower_name = filename.lower().strip()
    for tname in CSV_TABLE_NAMES:
        if lower_name == f"{tname}.csv" or lower_name.endswith(f"_{tname}.csv") or lower_name.startswith(f"{tname}_"):
            return tname

    header_set = {h.strip() for h in fieldnames if h}
    # Match uniquely by required column signatures (most specific first)
    ordered_candidates = ("shelves", "events", "products", "routes", "zones", "inventory")
    for tname in ordered_candidates:
        req = CSV_REQUIRED_COLUMNS[tname]
        allowed = set(CSV_SCHEMAS[tname])
        if req.issubset(header_set) and header_set.issubset(allowed):
            return tname
    return None


def parse_and_validate_csv_uploads(
    uploaded_files: Mapping[str, str | bytes],
    base_draft: CustomWarehouseConfigDraft | None = None,
    *,
    replace_unspecified_tables: bool = False,
) -> CsvUploadValidationResult:
    """Atomically parse and cross-validate one or more uploaded CSV files.

    If ANY syntax, schema, reference, physical dimension, compatibility, or
    capacity error is found across the uploaded bundle, ``is_valid=False`` and
    ``accepted_draft=None`` are returned so invalid uploads never partially
    apply to session state.
    """
    starting = (
        CustomWarehouseConfigDraft(envelope=base_draft.envelope)
        if (base_draft is not None and replace_unspecified_tables)
        else (base_draft if base_draft is not None else CustomWarehouseConfigDraft())
    )

    issues: list[ValidationIssue] = []
    previews: list[CsvTablePreview] = []
    parsed_tables: dict[str, list[dict[str, str]]] = {}

    if not uploaded_files:
        issues.append(ValidationIssue("upload", None, "files", "No CSV files provided."))
        return CsvUploadValidationResult(
            is_valid=False,
            issues=tuple(issues),
            previews=(),
            updated_tables=(),
            accepted_draft=None,
            validation_report=None,
        )

    for filename, raw_content in uploaded_files.items():
        if isinstance(raw_content, bytes):
            try:
                text = raw_content.decode("utf-8-sig")
            except UnicodeDecodeError:
                issues.append(
                    ValidationIssue(filename, None, "encoding", f"{filename} is not valid UTF-8.")
                )
                continue
        else:
            text = raw_content

        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames:
            issues.append(
                ValidationIssue(filename, None, "header", f"{filename} is empty or missing headers.")
            )
            continue

        clean_headers = tuple(h.strip() for h in reader.fieldnames if h is not None)
        tname = _identify_csv_table(filename, clean_headers)
        raw_rows: list[dict[str, str]] = []
        malformed_row = False
        for row_idx, row in enumerate(reader, start=1):
            if None in row and row[None]:
                issues.append(
                    ValidationIssue(
                        tname or filename,
                        row_idx,
                        "columns",
                        f"{filename} row {row_idx} has extra unlabelled columns.",
                    )
                )
                malformed_row = True
                continue
            cleaned_row = {
                (k.strip() if k else ""): (v.strip() if isinstance(v, str) else "")
                for k, v in row.items()
                if k is not None
            }
            if not any(cleaned_row.values()):
                continue
            raw_rows.append(cleaned_row)

        previews.append(
            CsvTablePreview(
                filename=filename,
                table_name=tname,
                columns=clean_headers,
                rows=tuple(MappingProxyType(r) for r in raw_rows),
            )
        )

        if tname is None:
            issues.append(
                ValidationIssue(
                    filename,
                    None,
                    "schema",
                    f"Could not match {filename!r} headers {list(clean_headers)} to any supported "
                    f"MycoSpace CSV schema ({', '.join(CSV_TABLE_NAMES)}).",
                )
            )
            continue

        missing_cols = sorted(CSV_REQUIRED_COLUMNS[tname] - set(clean_headers))
        if missing_cols:
            issues.append(
                ValidationIssue(
                    tname,
                    None,
                    "header",
                    f"{filename} is missing required column(s) for {tname}: {missing_cols}.",
                )
            )
            continue

        if tname in parsed_tables:
            issues.append(
                ValidationIssue(
                    tname,
                    None,
                    "files",
                    f"Multiple files uploaded for table {tname!r}; upload at most one file per table.",
                )
            )
            continue

        if not malformed_row:
            parsed_tables[tname] = raw_rows

    if issues:
        return CsvUploadValidationResult(
            is_valid=False,
            issues=tuple(issues),
            previews=tuple(previews),
            updated_tables=tuple(sorted(parsed_tables)),
            accepted_draft=None,
            validation_report=None,
        )

    candidate = starting
    if "zones" in parsed_tables:
        candidate = replace(
            candidate,
            zones=tuple(
                ZoneDraft(
                    zone_id=r.get("zone_id", ""),
                    name=r.get("name", ""),
                    capacity_m3=r.get("capacity_m3", ""),
                    storage_classes=r.get("storage_classes", ""),
                    warning_threshold_pct=r.get("warning_threshold_pct", "") or "95",
                )
                for r in parsed_tables["zones"]
            ),
        )
    if "routes" in parsed_tables:
        candidate = replace(
            candidate,
            routes=tuple(
                RouteDraft(
                    route_id=r.get("route_id", ""),
                    origin_zone_id=r.get("origin_zone_id", ""),
                    destination_zone_id=r.get("destination_zone_id", ""),
                    distance_m=r.get("distance_m", ""),
                )
                for r in parsed_tables["routes"]
            ),
        )
    if "shelves" in parsed_tables:
        candidate = replace(
            candidate,
            shelves=tuple(
                ShelfDraft(
                    shelf_id=r.get("shelf_id", ""),
                    rack_id=r.get("rack_id", ""),
                    zone_id=r.get("zone_id", ""),
                    level=r.get("level", ""),
                    length_m=r.get("length_m", ""),
                    width_m=r.get("width_m", ""),
                    height_m=r.get("height_m", ""),
                    capacity_m3=r.get("capacity_m3", ""),
                    max_weight_kg=r.get("max_weight_kg", ""),
                    allowed_storage_classes=r.get("allowed_storage_classes", ""),
                    allow_mixed_skus=r.get("allow_mixed_skus", "") or "true",
                    allowed_sku_ids=r.get("allowed_sku_ids", ""),
                )
                for r in parsed_tables["shelves"]
            ),
        )
    if "products" in parsed_tables:
        candidate = replace(
            candidate,
            products=tuple(
                ProductDraft(
                    sku_id=r.get("sku_id", ""),
                    name=r.get("name", ""),
                    storage_class=r.get("storage_class", ""),
                    unit_volume_m3=r.get("unit_volume_m3", ""),
                    length_m=r.get("length_m", ""),
                    width_m=r.get("width_m", ""),
                    height_m=r.get("height_m", ""),
                    unit_weight_kg=r.get("unit_weight_kg", ""),
                    incompatible_sku_ids=r.get("incompatible_sku_ids", ""),
                )
                for r in parsed_tables["products"]
            ),
        )
    if "inventory" in parsed_tables:
        candidate = replace(
            candidate,
            inventory=tuple(
                InventoryDraft(
                    sku_id=r.get("sku_id", ""),
                    zone_id=r.get("zone_id", ""),
                    quantity=r.get("quantity", ""),
                    shelf_id=r.get("shelf_id", ""),
                )
                for r in parsed_tables["inventory"]
            ),
        )
    if "events" in parsed_tables:
        candidate = replace(
            candidate,
            events=tuple(
                EventDraft(
                    event_id=r.get("event_id", ""),
                    timestamp=r.get("timestamp", ""),
                    event_type=r.get("event_type", ""),
                    sku_id=r.get("sku_id", ""),
                    zone_id=r.get("zone_id", ""),
                    quantity=r.get("quantity", ""),
                    shelf_id=r.get("shelf_id", ""),
                    episode=r.get("episode", "") or "1",
                    note=r.get("note", ""),
                )
                for r in parsed_tables["events"]
            ),
        )

    report = validate_and_compile_custom_warehouse(candidate)
    if not report.is_valid:
        return CsvUploadValidationResult(
            is_valid=False,
            issues=report.issues,
            previews=tuple(previews),
            updated_tables=tuple(sorted(parsed_tables)),
            accepted_draft=None,
            validation_report=report,
        )

    return CsvUploadValidationResult(
        is_valid=True,
        issues=(),
        previews=tuple(previews),
        updated_tables=tuple(sorted(parsed_tables)),
        accepted_draft=candidate,
        validation_report=report,
    )
