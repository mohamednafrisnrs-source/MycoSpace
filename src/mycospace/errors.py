"""Exception hierarchy for the MycoSpace simulation engine."""

from __future__ import annotations


class MycoSpaceError(Exception):
    """Base class for all MycoSpace errors."""


class ValidationError(MycoSpaceError, ValueError):
    """A domain object or reference is invalid."""


class UnknownReferenceError(ValidationError):
    """A record or event references a zone/SKU that does not exist."""


class StorageIncompatibilityError(ValidationError):
    """A SKU's storage class is not supported by the target zone."""


class DuplicateEventError(ValidationError):
    """An event ID has already been seen (in a batch or in the ledger)."""


class NegativeStockError(ValidationError):
    """An outbound event would drive stock below zero."""


class ChronologyError(ValidationError):
    """An event is earlier than the ledger's last committed event."""


class CapacityExceededError(ValidationError):
    """Committing would push actual occupancy above zone capacity."""
