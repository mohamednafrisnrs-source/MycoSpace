"""MycoSpace: deterministic warehouse simulation engine and optimization baselines."""

from .errors import (
    CapacityExceededError,
    ChronologyError,
    DuplicateEventError,
    MycoSpaceError,
    NegativeStockError,
    StorageIncompatibilityError,
    UnknownReferenceError,
    ValidationError,
)
from .inventory import Inventory, InventorySnapshot
from .layout import WarehouseLayout, is_storage_compatible
from .models import (
    DEFAULT_WARNING_THRESHOLD,
    SKU,
    EventType,
    InventoryEvent,
    InventoryRecord,
    Route,
    StockKey,
    StorageClass,
    Zone,
)
from .occupancy import ZoneOccupancy, occupancy_by_zone, zone_occupancy
from .planning import (
    CandidatePlan,
    DirectPutawayAction,
    PlanEvaluation,
    PlanKPIs,
    PlanStatus,
    PlanningInput,
    PlanningStrategy,
    RelocationAction,
    evaluate_plan,
)
from .simulation import AlertLevel, CapacityAlert, ProjectionResult, ZoneProjection, project
from .strategies import (
    CostAwareStrategy,
    GreedyStrategy,
    StaticBaselineStrategy,
    compare_strategies,
    default_baseline_strategies,
)

__all__ = [
    "AlertLevel",
    "CandidatePlan",
    "CapacityAlert",
    "CapacityExceededError",
    "ChronologyError",
    "CostAwareStrategy",
    "DEFAULT_WARNING_THRESHOLD",
    "DirectPutawayAction",
    "DuplicateEventError",
    "EventType",
    "GreedyStrategy",
    "Inventory",
    "InventoryEvent",
    "InventoryRecord",
    "InventorySnapshot",
    "MycoSpaceError",
    "NegativeStockError",
    "PlanEvaluation",
    "PlanKPIs",
    "PlanStatus",
    "PlanningInput",
    "PlanningStrategy",
    "ProjectionResult",
    "RelocationAction",
    "Route",
    "SKU",
    "StaticBaselineStrategy",
    "StockKey",
    "StorageClass",
    "StorageIncompatibilityError",
    "UnknownReferenceError",
    "ValidationError",
    "WarehouseLayout",
    "Zone",
    "ZoneOccupancy",
    "ZoneProjection",
    "compare_strategies",
    "default_baseline_strategies",
    "evaluate_plan",
    "is_storage_compatible",
    "occupancy_by_zone",
    "project",
    "zone_occupancy",
]
__version__ = "0.2.0"
