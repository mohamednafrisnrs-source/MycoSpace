"""MycoSpace Phase 1: deterministic warehouse simulation engine."""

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
from .simulation import AlertLevel, CapacityAlert, ProjectionResult, ZoneProjection, project

__all__ = [
    "AlertLevel", "CapacityAlert", "CapacityExceededError", "ChronologyError",
    "DuplicateEventError", "EventType", "Inventory", "InventoryEvent", "InventoryRecord",
    "InventorySnapshot", "MycoSpaceError", "NegativeStockError", "ProjectionResult", "Route",
    "SKU", "StockKey", "StorageClass", "StorageIncompatibilityError", "UnknownReferenceError",
    "ValidationError", "WarehouseLayout", "Zone", "ZoneOccupancy", "ZoneProjection",
    "is_storage_compatible", "occupancy_by_zone", "project", "zone_occupancy",
]
__version__ = "0.1.0"
