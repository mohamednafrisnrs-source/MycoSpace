"""Shared event-transition rules.

Both the actual inventory ledger and the forecasting projection use exactly
these functions, so the rules (duplicates, chronology, compatibility,
non-negative stock) can never drift apart. The functions operate on a
*working copy* that the caller owns; they never touch the ledger itself.
"""

from __future__ import annotations

from collections.abc import Iterable, Set
from datetime import datetime
from decimal import Decimal

from .errors import ChronologyError, DuplicateEventError, NegativeStockError
from .layout import WarehouseLayout
from .models import InventoryEvent, StockKey


def order_events(
    events: Iterable[InventoryEvent],
    *,
    seen_event_ids: Set[str] = frozenset(),
    not_before: datetime | None = None,
) -> list[InventoryEvent]:
    """Validate a batch for duplicates/chronology and return it in deterministic order.

    Order is ``(timestamp, event_id)`` so identical inputs always produce
    identical results regardless of the order they were supplied in.
    """
    batch = list(events)
    ids_in_batch: set[str] = set()
    for event in batch:
        if event.event_id in seen_event_ids:
            raise DuplicateEventError(f"Event {event.event_id} has already been applied")
        if event.event_id in ids_in_batch:
            raise DuplicateEventError(f"Event {event.event_id} appears more than once in batch")
        ids_in_batch.add(event.event_id)

    ordered = sorted(batch, key=InventoryEvent.sort_key)
    if not_before is not None and ordered and ordered[0].timestamp < not_before:
        raise ChronologyError(
            f"Event {ordered[0].event_id} at {ordered[0].timestamp.isoformat()} is earlier "
            f"than the last committed event at {not_before.isoformat()}"
        )
    return ordered


def apply_event_to(
    layout: WarehouseLayout,
    quantities: dict[StockKey, int],
    zone_volumes: dict[str, Decimal],
    event: InventoryEvent,
) -> Decimal:
    """Apply ``event`` to the working copies in place; return the zone volume delta.

    Raises before mutating anything if the event is invalid.
    """
    sku, _zone = layout.validate_placement(event.sku_id, event.zone_id, f"Event {event.event_id}")
    key = event.key
    current = quantities.get(key, 0)
    new_qty = current + event.signed_quantity
    if new_qty < 0:
        raise NegativeStockError(
            f"Event {event.event_id}: cannot remove {event.quantity} x {event.sku_id} from "
            f"zone {event.zone_id}"
            + (f" shelf {event.shelf_id}" if event.shelf_id else "")
            + f"; only {current} available"
        )
    if new_qty == 0:
        quantities.pop(key, None)
    else:
        quantities[key] = new_qty
    delta = sku.volume_for(event.signed_quantity)
    zone_volumes[event.zone_id] = zone_volumes.get(event.zone_id, Decimal(0)) + delta
    return delta
