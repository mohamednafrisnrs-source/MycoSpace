"""Phase 2 conventional optimization baselines: Static, Greedy, and Cost-Aware.

All three strategies conform to :class:`~mycospace.planning.PlanningStrategy`
and operate strictly on isolated copies of :class:`~mycospace.planning.PlanningInput`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal

from .layout import WarehouseLayout, is_storage_compatible
from .ledger import apply_event_to
from .models import EventType, InventoryEvent, Route, StockKey
from .numeric import DecimalLike, to_decimal
from .planning import (
    CandidatePlan,
    DirectPutawayAction,
    PlanEvaluation,
    PlanStatus,
    PlanningInput,
    PlanningStrategy,
    RelocationAction,
    evaluate_plan,
)
from .simulation import project


def _ceil_units(volume_needed_m3: Decimal, unit_volume_m3: Decimal) -> int:
    """Smallest integer unit count whose volume is >= ``volume_needed_m3``."""
    if volume_needed_m3 <= Decimal(0):
        return 0
    quotient, remainder = divmod(volume_needed_m3, unit_volume_m3)
    units = int(quotient)
    if remainder > Decimal(0):
        units += 1
    return max(1, units)


def _floor_units(available_m3: Decimal, unit_volume_m3: Decimal) -> int:
    """Largest integer unit count whose volume is <= ``available_m3``."""
    if available_m3 <= Decimal(0):
        return 0
    return int(available_m3 // unit_volume_m3)


def _compute_outbound_reserved(
    current_quantities: dict[StockKey, int],
    remaining_events: Sequence[InventoryEvent],
) -> dict[StockKey, int]:
    """Minimum current stock per :class:`StockKey` that must stay put so future outbounds never go negative."""
    cum_delta: dict[StockKey, int] = {}
    min_delta: dict[StockKey, int] = {}
    for ev in remaining_events:
        k = ev.key
        if k not in current_quantities:
            continue
        cur = cum_delta.get(k, 0) + ev.signed_quantity
        cum_delta[k] = cur
        if cur < min_delta.get(k, 0):
            min_delta[k] = cur
    reserved: dict[StockKey, int] = {}
    for k, qty in current_quantities.items():
        need = -min_delta.get(k, 0)
        if need > 0:
            reserved[k] = min(qty, need)
    return reserved


def _compute_inbound_redirectable_qty(
    event: InventoryEvent,
    current_qty_at_key: int,
    subsequent_events: Sequence[InventoryEvent],
) -> int:
    """Max units of an inbound ``event`` that can be redirected without starving later outbounds on ``event.key``."""
    key = event.key
    cum = current_qty_at_key + event.quantity
    min_balance = cum
    for later in subsequent_events:
        if later.key == key:
            cum += later.signed_quantity
            if cum < min_balance:
                min_balance = cum
    return max(0, min(event.quantity, min_balance))


def _compute_future_net_peaks(
    zone_ids: Sequence[str],
    subsequent_events: Sequence[InventoryEvent],
    layout: WarehouseLayout,
) -> dict[str, Decimal]:
    """Maximum cumulative future volume increase (>= 0) per zone over ``subsequent_events``."""
    cum: dict[str, Decimal] = {z: Decimal(0) for z in zone_ids}
    peak: dict[str, Decimal] = {z: Decimal(0) for z in zone_ids}
    for ev in subsequent_events:
        delta = layout.sku(ev.sku_id).volume_for(ev.signed_quantity)
        zid = ev.zone_id
        cum[zid] = cum.get(zid, Decimal(0)) + delta
        if cum[zid] > peak[zid]:
            peak[zid] = cum[zid]
    return peak


def _safe_destination_headroom(
    target_zone_id: str,
    current_vol: Decimal,
    future_peak_delta: Decimal,
    planning_input: PlanningInput,
    *,
    use_operational_ceiling: bool,
) -> Decimal:
    """Volume that can be added to ``target_zone_id`` right now without breaching ceiling (or physical capacity)."""
    phys_cap = planning_input.layout.zone(target_zone_id).capacity_m3
    limit = (
        min(planning_input.planning_ceiling_m3(target_zone_id), phys_cap)
        if use_operational_ceiling
        else phys_cap
    )
    return max(Decimal(0), limit - (current_vol + future_peak_delta))


@dataclass(frozen=True)
class StaticBaselineStrategy:
    """Baseline 1: Preserves all original stock and inbound zone assignments (no interventions).

    Reports ``NO_MOVE`` when no zone exceeds physical capacity (or its operational ceiling),
    and ``INFEASIBLE`` if unmitigated physical overflow occurs.
    """

    @property
    def name(self) -> str:
        return "static"

    def build_plan(self, planning_input: PlanningInput) -> CandidatePlan:
        proj = project(planning_input.snapshot, planning_input.events)
        notes: list[str] = []
        has_physical_overflow = False
        for zid, zp in proj.zones.items():
            if zp.overflow_detected:
                has_physical_overflow = True
                notes.append(
                    f"Zone {zid} overflows physical capacity ({zp.peak_m3} / {zp.capacity_m3} m³)"
                )
            else:
                ceiling = planning_input.planning_ceiling_m3(zid)
                if zp.peak_m3 > ceiling:
                    notes.append(
                        f"Zone {zid} exceeds planning ceiling ({zp.peak_m3} / {ceiling} m³)"
                    )
        status = PlanStatus.INFEASIBLE if has_physical_overflow else PlanStatus.NO_MOVE
        return CandidatePlan(
            strategy_name=self.name,
            status=status,
            direct_putaways=(),
            relocations=(),
            notes=tuple(notes),
        )


@dataclass(frozen=True)
class GreedyStrategy:
    """Baseline 2: Deterministic Best-Fit / Largest-Free-Headroom Greedy Strategy.

    Selection & Tie-Breaking Rule:
    1. Chronologically inspects each inbound event against the target zone's operational
       planning ceiling (95% default, configurable per zone).
    2. When an inbound event would push ``zone_id`` above its planning ceiling:
       a. **Direct Putaway First**: Evaluates all storage-compatible destination zones reachable
          via an active (unblocked) route from ``zone_id``, ordered by:
          ``(-available_headroom_m3, route.distance_m, destination_zone_id, route.route_id)``
          (largest free safe headroom first, then shortest route, then lexical IDs).
       b. **Pre-Event Relocation Fallback**: If direct putaway alone cannot absorb the excess
          (e.g. inbound SKU is incompatible with reachable destinations or outbound-reserved),
          iterates existing movable stock in ``zone_id`` ordered by:
          ``(-sku.unit_volume_m3, sku_id, shelf_id or "")`` (largest unit volume first to
          minimize unit touches, then lexical SKU/shelf), routing each to compatible destinations
          using the same largest-free-headroom rule.
    3. Destinations first respect their operational planning ceiling; if overflow past 100%
       physical capacity would still remain, a second pass uses remaining physical capacity
       (up to 100%, never exceeding physical capacity).
    4. Returns ``NO_MOVE`` if no zone ever breaches its planning ceiling, ``FEASIBLE`` if all
       physical overflows are resolved, or ``INFEASIBLE`` (with best-effort valid moves) if
       physical capacity cannot prevent overflow.
    """

    @property
    def name(self) -> str:
        return "greedy"

    def build_plan(self, planning_input: PlanningInput) -> CandidatePlan:
        layout = planning_input.layout
        quantities: dict[StockKey, int] = dict(planning_input.snapshot.quantities)
        volumes: dict[str, Decimal] = planning_input.snapshot.zone_volumes()
        events = list(planning_input.events)
        zone_ids = tuple(sorted(layout.zones))

        direct_putaways: list[DirectPutawayAction] = []
        relocations: list[RelocationAction] = []
        notes: list[str] = []
        dp_seq = 0
        rel_seq = 0
        unresolved_physical = False

        for idx, event in enumerate(events):
            if event.event_type is EventType.OUTBOUND:
                apply_event_to(layout, quantities, volumes, event)
                continue

            subsequent = events[idx + 1 :]
            zid = event.zone_id
            sku = layout.sku(event.sku_id)
            inbound_vol = sku.volume_for(event.quantity)
            ceiling = planning_input.planning_ceiling_m3(zid)
            phys_cap = layout.zone(zid).capacity_m3

            projected_here = volumes[zid] + inbound_vol
            if projected_here <= ceiling:
                apply_event_to(layout, quantities, volumes, event)
                continue

            excess_m3 = projected_here - ceiling
            future_peaks = _compute_future_net_peaks(zone_ids, subsequent, layout)

            # Max units of this inbound we are allowed to divert without breaking future outbounds
            redirectable_left = _compute_inbound_redirectable_qty(
                event, quantities.get(event.key, 0), subsequent
            )
            remaining_inbound_qty = event.quantity

            # Pass 1: respect destination operational ceilings.
            # Pass 2 (only if physical overflow at source still threatens): allow destination up to 100% physical cap.
            for use_ceiling in (True, False):
                target_threshold = ceiling if use_ceiling else phys_cap
                current_projected = volumes[zid] + sku.volume_for(remaining_inbound_qty)
                need_m3 = current_projected - target_threshold
                if need_m3 <= Decimal(0):
                    break

                # (a) Direct Putaway candidates ordered by (-headroom, distance, dest_id, route_id)
                if redirectable_left > 0:
                    dp_candidates: list[tuple[Decimal, Decimal, str, str, Route]] = []
                    for route in planning_input.active_routes_from(zid):
                        dest_zone = layout.zone(route.destination_zone_id)
                        if not is_storage_compatible(sku, dest_zone):
                            continue
                        headroom = _safe_destination_headroom(
                            dest_zone.zone_id,
                            volumes[dest_zone.zone_id],
                            future_peaks[dest_zone.zone_id],
                            planning_input,
                            use_operational_ceiling=use_ceiling,
                        )
                        if _floor_units(headroom, sku.unit_volume_m3) > 0:
                            dp_candidates.append(
                                (-headroom, route.distance_m, dest_zone.zone_id, route.route_id, route)
                            )
                    dp_candidates.sort(key=lambda item: item[:4])

                    for _, _, dest_id, _, route in dp_candidates:
                        if need_m3 <= Decimal(0) or redirectable_left <= 0:
                            break
                        headroom = _safe_destination_headroom(
                            dest_id,
                            volumes[dest_id],
                            future_peaks[dest_id],
                            planning_input,
                            use_operational_ceiling=use_ceiling,
                        )
                        fit_units = _floor_units(headroom, sku.unit_volume_m3)
                        want_units = _ceil_units(need_m3, sku.unit_volume_m3)
                        move_qty = min(redirectable_left, remaining_inbound_qty, fit_units, want_units)
                        if move_qty <= 0:
                            continue
                        dp_seq += 1
                        direct_putaways.append(
                            DirectPutawayAction(
                                action_id=f"GRD-DP-{dp_seq:04d}",
                                event_id=event.event_id,
                                sku_id=event.sku_id,
                                original_zone_id=zid,
                                target_zone_id=dest_id,
                                quantity=move_qty,
                                route_id=route.route_id,
                                timestamp=event.timestamp,
                            )
                        )
                        moved_vol = sku.volume_for(move_qty)
                        dest_key = StockKey(event.sku_id, dest_id, None)
                        quantities[dest_key] = quantities.get(dest_key, 0) + move_qty
                        volumes[dest_id] += moved_vol
                        remaining_inbound_qty -= move_qty
                        redirectable_left -= move_qty
                        need_m3 -= moved_vol

                # (b) Pre-Event Relocation fallback if need_m3 still > 0
                current_projected = volumes[zid] + sku.volume_for(remaining_inbound_qty)
                need_m3 = current_projected - target_threshold
                if need_m3 > Decimal(0):
                    remaining_slice = (
                        [
                            InventoryEvent(
                                event.event_id,
                                event.timestamp,
                                EventType.INBOUND,
                                event.sku_id,
                                zid,
                                remaining_inbound_qty,
                                event.shelf_id,
                            ),
                            *subsequent,
                        ]
                        if remaining_inbound_qty > 0
                        else list(subsequent)
                    )
                    reserved = _compute_outbound_reserved(quantities, remaining_slice)

                    source_buckets = [
                        k for k, q in quantities.items() if k.zone_id == zid and q - reserved.get(k, 0) > 0
                    ]
                    source_buckets.sort(
                        key=lambda k: (-layout.sku(k.sku_id).unit_volume_m3, k.sku_id, k.shelf_id or "")
                    )

                    for skey in source_buckets:
                        if need_m3 <= Decimal(0):
                            break
                        avail_qty = quantities.get(skey, 0) - reserved.get(skey, 0)
                        if avail_qty <= 0:
                            continue
                        rel_sku = layout.sku(skey.sku_id)

                        rel_candidates: list[tuple[Decimal, Decimal, str, str, Route]] = []
                        for route in planning_input.active_routes_from(zid):
                            dest_zone = layout.zone(route.destination_zone_id)
                            if not is_storage_compatible(rel_sku, dest_zone):
                                continue
                            headroom = _safe_destination_headroom(
                                dest_zone.zone_id,
                                volumes[dest_zone.zone_id],
                                future_peaks[dest_zone.zone_id],
                                planning_input,
                                use_operational_ceiling=use_ceiling,
                            )
                            if _floor_units(headroom, rel_sku.unit_volume_m3) > 0:
                                rel_candidates.append(
                                    (-headroom, route.distance_m, dest_zone.zone_id, route.route_id, route)
                                )
                        rel_candidates.sort(key=lambda item: item[:4])

                        for _, _, dest_id, _, route in rel_candidates:
                            if need_m3 <= Decimal(0) or avail_qty <= 0:
                                break
                            headroom = _safe_destination_headroom(
                                dest_id,
                                volumes[dest_id],
                                future_peaks[dest_id],
                                planning_input,
                                use_operational_ceiling=use_ceiling,
                            )
                            fit_units = _floor_units(headroom, rel_sku.unit_volume_m3)
                            want_units = _ceil_units(need_m3, rel_sku.unit_volume_m3)
                            move_qty = min(avail_qty, fit_units, want_units)
                            if move_qty <= 0:
                                continue
                            rel_seq += 1
                            relocations.append(
                                RelocationAction(
                                    action_id=f"GRD-REL-{rel_seq:04d}",
                                    timestamp=event.timestamp,
                                    sku_id=skey.sku_id,
                                    source_zone_id=zid,
                                    target_zone_id=dest_id,
                                    quantity=move_qty,
                                    route_id=route.route_id,
                                    source_shelf_id=skey.shelf_id,
                                )
                            )
                            moved_vol = rel_sku.volume_for(move_qty)
                            new_src = quantities[skey] - move_qty
                            if new_src == 0:
                                quantities.pop(skey, None)
                            else:
                                quantities[skey] = new_src
                            volumes[zid] -= moved_vol

                            dest_key = StockKey(skey.sku_id, dest_id, None)
                            quantities[dest_key] = quantities.get(dest_key, 0) + move_qty
                            volumes[dest_id] += moved_vol

                            avail_qty -= move_qty
                            need_m3 -= moved_vol

            # Apply remaining portion of the original inbound to source zone
            if remaining_inbound_qty > 0:
                quantities[event.key] = quantities.get(event.key, 0) + remaining_inbound_qty
                volumes[zid] += sku.volume_for(remaining_inbound_qty)

            if volumes[zid] > phys_cap:
                unresolved_physical = True
                notes.append(
                    f"Event {event.event_id}: zone {zid} reaches {volumes[zid]} m³ > capacity {phys_cap} m³"
                )

        # Also check if any zone started above physical capacity
        for zid in zone_ids:
            if planning_input.snapshot.zone_volumes()[zid] > layout.zone(zid).capacity_m3:
                unresolved_physical = True

        if unresolved_physical:
            status = PlanStatus.INFEASIBLE
        elif not direct_putaways and not relocations:
            status = PlanStatus.NO_MOVE
        else:
            status = PlanStatus.FEASIBLE

        return CandidatePlan(
            strategy_name=self.name,
            status=status,
            direct_putaways=tuple(direct_putaways),
            relocations=tuple(relocations),
            notes=tuple(notes),
        )


RouteDistanceResolver = Callable[[PlanningInput, Route], Decimal]


@dataclass(frozen=True)
class _CostOption:
    kind: str  # "dp" or "rel"
    marginal_cost_per_m3: Decimal
    effective_distance_m: Decimal
    physical_distance_m: Decimal
    route: Route
    sku_id: str
    unit_volume_m3: Decimal
    max_units: int
    source_shelf_id: str | None = None

    def sort_key(self) -> tuple[Decimal, Decimal, Decimal, int, str, str, str, str]:
        # Lowest marginal cost per m³ relieved -> shortest effective distance
        # -> shortest physical distance -> direct putaway before relocation
        # -> lexical destination_zone_id -> sku_id -> shelf_id -> route_id
        kind_rank = 0 if self.kind == "dp" else 1
        return (
            self.marginal_cost_per_m3,
            self.effective_distance_m,
            self.physical_distance_m,
            kind_rank,
            self.route.destination_zone_id,
            self.sku_id,
            self.source_shelf_id or "",
            self.route.route_id,
        )


@dataclass(frozen=True)
class CostAwareStrategy:
    """Baseline 3: Minimum-Marginal-Cost Joint Direct-Putaway & Relocation Optimizer.

    Explicitly compares redirecting the incoming shipment (direct putaway) against
    relocating existing compatible stock out of the congested zone on a common
    cost-per-m³-relieved basis:

        ``marginal_cost_per_m3 = handling_weight + distance_weight * route.distance_m``

    Because relocating existing stock requires double handling (pick + transport + putaway,
    default ``relocation_handling_weight = 2.0``) whereas direct putaway redirects at
    receiving (default ``putaway_handling_weight = 1.0``), direct putaway is naturally
    favored on equal-distance routes—**unless** existing inventory can be relocated to a
    substantially closer compatible zone (e.g., an ambient buffer next door when the
    arriving SKU requires a distant specialty zone, or vice versa).

    Tie-breaking order:
    ``(marginal_cost_per_m3, route.distance_m, direct_putaway_before_relocation,
    destination_zone_id, sku_id, shelf_id, route_id)``.
    """

    distance_weight: Decimal = Decimal("0.02")

    def __post_init__(self) -> None:
        dw = to_decimal(self.distance_weight, "distance_weight")
        if dw < Decimal(0):
            raise ValueError("distance_weight must be >= 0")
        object.__setattr__(self, "distance_weight", dw)

    @property
    def name(self) -> str:
        return "cost_aware"

    def build_plan(self, planning_input: PlanningInput) -> CandidatePlan:
        return self._run_cost_optimizer(
            planning_input=planning_input,
            strategy_name=self.name,
            action_prefix="OPT",
            route_distance_fn=None,
        )

    def _run_cost_optimizer(
        self,
        *,
        planning_input: PlanningInput,
        strategy_name: str,
        action_prefix: str,
        route_distance_fn: RouteDistanceResolver | None = None,
    ) -> CandidatePlan:
        layout = planning_input.layout
        quantities: dict[StockKey, int] = dict(planning_input.snapshot.quantities)
        volumes: dict[str, Decimal] = planning_input.snapshot.zone_volumes()
        events = list(planning_input.events)
        zone_ids = tuple(sorted(layout.zones))

        # Action aggregators keyed so split allocations along the same route/event merge cleanly
        dp_accum: dict[tuple[str, str, str], int] = {}  # (event_id, dest_id, route_id) -> qty
        dp_meta: dict[tuple[str, str, str], tuple[str, str, InventoryEvent]] = {}
        rel_accum: dict[tuple[int, str, str | None, str, str], int] = {}  # (event_idx, sku_id, shelf, dest_id, route_id) -> qty
        rel_meta: dict[tuple[int, str, str | None, str, str], tuple[InventoryEvent, str]] = {}

        notes: list[str] = []
        unresolved_physical = False

        for idx, event in enumerate(events):
            if event.event_type is EventType.OUTBOUND:
                apply_event_to(layout, quantities, volumes, event)
                continue

            subsequent = events[idx + 1 :]
            zid = event.zone_id
            in_sku = layout.sku(event.sku_id)
            ceiling = planning_input.planning_ceiling_m3(zid)
            phys_cap = layout.zone(zid).capacity_m3

            if volumes[zid] + in_sku.volume_for(event.quantity) <= ceiling:
                apply_event_to(layout, quantities, volumes, event)
                continue

            future_peaks = _compute_future_net_peaks(zone_ids, subsequent, layout)
            redirectable_left = _compute_inbound_redirectable_qty(
                event, quantities.get(event.key, 0), subsequent
            )
            remaining_inbound_qty = event.quantity

            # Pass 1: relieve zone down to operational ceiling using destination operational ceilings.
            # Pass 2: if physical overflow still remains, relieve down to physical capacity using destination physical caps.
            for use_ceiling in (True, False):
                target_threshold = ceiling if use_ceiling else phys_cap

                while True:
                    current_projected = volumes[zid] + in_sku.volume_for(remaining_inbound_qty)
                    need_m3 = current_projected - target_threshold
                    if need_m3 <= Decimal(0):
                        break

                    remaining_slice = (
                        [
                            InventoryEvent(
                                event.event_id,
                                event.timestamp,
                                EventType.INBOUND,
                                event.sku_id,
                                zid,
                                remaining_inbound_qty,
                                event.shelf_id,
                            ),
                            *subsequent,
                        ]
                        if remaining_inbound_qty > 0
                        else list(subsequent)
                    )
                    reserved = _compute_outbound_reserved(quantities, remaining_slice)

                    options = self._enumerate_options(
                        planning_input=planning_input,
                        event=event,
                        source_zone_id=zid,
                        quantities=quantities,
                        volumes=volumes,
                        reserved=reserved,
                        future_peaks=future_peaks,
                        redirectable_left=min(redirectable_left, remaining_inbound_qty),
                        use_ceiling=use_ceiling,
                        route_distance_fn=route_distance_fn,
                    )
                    if not options:
                        break

                    # Pick option that minimizes total actual step cost for relieving up to need_m3
                    # (accounts for discrete unit volume rounding overshoot when two SKUs differ in size,
                    # breaking ties deterministically via marginal_cost_per_m3 and lexical IDs).
                    best = min(options, key=lambda opt: self._score_option(opt, need_m3))
                    want_units = _ceil_units(need_m3, best.unit_volume_m3)
                    move_qty = min(best.max_units, want_units)
                    if move_qty <= 0:
                        break

                    dest_id = best.route.destination_zone_id
                    moved_vol = best.unit_volume_m3 * move_qty

                    if best.kind == "dp":
                        dp_key = (event.event_id, dest_id, best.route.route_id)
                        dp_accum[dp_key] = dp_accum.get(dp_key, 0) + move_qty
                        dp_meta[dp_key] = (dest_id, best.route.route_id, event)

                        dest_skey = StockKey(event.sku_id, dest_id, None)
                        quantities[dest_skey] = quantities.get(dest_skey, 0) + move_qty
                        volumes[dest_id] += moved_vol
                        remaining_inbound_qty -= move_qty
                        redirectable_left -= move_qty
                    else:
                        r_key = (idx, best.sku_id, best.source_shelf_id, dest_id, best.route.route_id)
                        rel_accum[r_key] = rel_accum.get(r_key, 0) + move_qty
                        rel_meta[r_key] = (event, zid)

                        src_skey = StockKey(best.sku_id, zid, best.source_shelf_id)
                        new_src = quantities[src_skey] - move_qty
                        if new_src == 0:
                            quantities.pop(src_skey, None)
                        else:
                            quantities[src_skey] = new_src
                        volumes[zid] -= moved_vol

                        dest_skey = StockKey(best.sku_id, dest_id, None)
                        quantities[dest_skey] = quantities.get(dest_skey, 0) + move_qty
                        volumes[dest_id] += moved_vol

            if remaining_inbound_qty > 0:
                quantities[event.key] = quantities.get(event.key, 0) + remaining_inbound_qty
                volumes[zid] += in_sku.volume_for(remaining_inbound_qty)

            if volumes[zid] > phys_cap:
                unresolved_physical = True
                notes.append(
                    f"Event {event.event_id}: zone {zid} reaches {volumes[zid]} m³ > capacity {phys_cap} m³"
                )

        for zid in zone_ids:
            if planning_input.snapshot.zone_volumes()[zid] > layout.zone(zid).capacity_m3:
                unresolved_physical = True

        direct_putaways: list[DirectPutawayAction] = []
        for dp_seq, (dp_key, qty) in enumerate(dp_accum.items(), start=1):
            dest_id, route_id, orig_ev = dp_meta[dp_key]
            direct_putaways.append(
                DirectPutawayAction(
                    action_id=f"{action_prefix}-DP-{dp_seq:04d}",
                    event_id=orig_ev.event_id,
                    sku_id=orig_ev.sku_id,
                    original_zone_id=orig_ev.zone_id,
                    target_zone_id=dest_id,
                    quantity=qty,
                    route_id=route_id,
                    timestamp=orig_ev.timestamp,
                )
            )

        relocations: list[RelocationAction] = []
        for rel_seq, (r_key, qty) in enumerate(rel_accum.items(), start=1):
            _, sku_id, shelf_id, dest_id, route_id = r_key
            trig_ev, src_zid = rel_meta[r_key]
            relocations.append(
                RelocationAction(
                    action_id=f"{action_prefix}-REL-{rel_seq:04d}",
                    timestamp=trig_ev.timestamp,
                    sku_id=sku_id,
                    source_zone_id=src_zid,
                    target_zone_id=dest_id,
                    quantity=qty,
                    route_id=route_id,
                    source_shelf_id=shelf_id,
                )
            )

        if unresolved_physical:
            status = PlanStatus.INFEASIBLE
        elif not direct_putaways and not relocations:
            status = PlanStatus.NO_MOVE
        else:
            status = PlanStatus.FEASIBLE

        return CandidatePlan(
            strategy_name=strategy_name,
            status=status,
            direct_putaways=tuple(direct_putaways),
            relocations=tuple(relocations),
            notes=tuple(notes),
        )

    def _enumerate_options(
        self,
        *,
        planning_input: PlanningInput,
        event: InventoryEvent,
        source_zone_id: str,
        quantities: dict[StockKey, int],
        volumes: dict[str, Decimal],
        reserved: dict[StockKey, int],
        future_peaks: dict[str, Decimal],
        redirectable_left: int,
        use_ceiling: bool,
        route_distance_fn: RouteDistanceResolver | None = None,
    ) -> list[_CostOption]:
        layout = planning_input.layout
        in_sku = layout.sku(event.sku_id)
        active_routes = planning_input.active_routes_from(source_zone_id)
        if not active_routes:
            return []

        def _eff_dist(route: Route) -> Decimal:
            if route_distance_fn is None:
                return route.distance_m
            return route_distance_fn(planning_input, route)

        # Lowest-effective-distance active route per destination zone
        # Tie-breakers: (effective_distance_m, physical_distance_m, destination_zone_id, route_id)
        ranked_routes = sorted(
            ((_eff_dist(r), r.distance_m, r.destination_zone_id, r.route_id, r) for r in active_routes),
            key=lambda item: item[:4],
        )
        best_route_by_dest: dict[str, tuple[Route, Decimal]] = {}
        for eff_d, _, dest_id, _, r in ranked_routes:
            if dest_id not in best_route_by_dest:
                best_route_by_dest[dest_id] = (r, eff_d)

        options: list[_CostOption] = []

        # 1. Direct putaway options for the arriving shipment
        if redirectable_left > 0:
            for dest_id in sorted(best_route_by_dest):
                route, eff_d = best_route_by_dest[dest_id]
                dest_zone = layout.zone(dest_id)
                if not is_storage_compatible(in_sku, dest_zone):
                    continue
                headroom = _safe_destination_headroom(
                    dest_id,
                    volumes[dest_id],
                    future_peaks[dest_id],
                    planning_input,
                    use_operational_ceiling=use_ceiling,
                )
                fit_units = _floor_units(headroom, in_sku.unit_volume_m3)
                max_u = min(redirectable_left, fit_units)
                if max_u > 0:
                    mcost = (
                        planning_input.putaway_handling_weight
                        + self.distance_weight * eff_d
                    )
                    options.append(
                        _CostOption(
                            kind="dp",
                            marginal_cost_per_m3=mcost,
                            effective_distance_m=eff_d,
                            physical_distance_m=route.distance_m,
                            route=route,
                            sku_id=in_sku.sku_id,
                            unit_volume_m3=in_sku.unit_volume_m3,
                            max_units=max_u,
                        )
                    )

        # 2. Existing-stock relocation options from source_zone_id
        source_keys = sorted(
            (k for k, q in quantities.items() if k.zone_id == source_zone_id and q - reserved.get(k, 0) > 0),
            key=StockKey.sort_tuple,
        )
        for skey in source_keys:
            avail_u = quantities[skey] - reserved.get(skey, 0)
            if avail_u <= 0:
                continue
            rel_sku = layout.sku(skey.sku_id)
            for dest_id in sorted(best_route_by_dest):
                route, eff_d = best_route_by_dest[dest_id]
                dest_zone = layout.zone(dest_id)
                if not is_storage_compatible(rel_sku, dest_zone):
                    continue
                headroom = _safe_destination_headroom(
                    dest_id,
                    volumes[dest_id],
                    future_peaks[dest_id],
                    planning_input,
                    use_operational_ceiling=use_ceiling,
                )
                fit_units = _floor_units(headroom, rel_sku.unit_volume_m3)
                max_u = min(avail_u, fit_units)
                if max_u > 0:
                    mcost = (
                        planning_input.relocation_handling_weight
                        + self.distance_weight * eff_d
                    )
                    options.append(
                        _CostOption(
                            kind="rel",
                            marginal_cost_per_m3=mcost,
                            effective_distance_m=eff_d,
                            physical_distance_m=route.distance_m,
                            route=route,
                            sku_id=rel_sku.sku_id,
                            unit_volume_m3=rel_sku.unit_volume_m3,
                            max_units=max_u,
                            source_shelf_id=skey.shelf_id,
                        )
                    )

        options.sort(key=_CostOption.sort_key)
        return options

    @staticmethod
    def _score_option(
        opt: _CostOption, need_m3: Decimal
    ) -> tuple[Decimal, Decimal, Decimal, int, str, str, str, str]:
        """Effective cost per m³ of actual required relief (penalizing lumpy unit-rounding overshoot),
        followed by deterministic tie-breakers.
        """
        units = min(opt.max_units, _ceil_units(need_m3, opt.unit_volume_m3))
        moved_vol = opt.unit_volume_m3 * units
        relieved = min(need_m3, moved_vol)
        effective_rate = (moved_vol * opt.marginal_cost_per_m3) / relieved
        base = opt.sort_key()
        return (effective_rate, base[1], base[2], base[3], base[4], base[5], base[6], base[7])


def default_baseline_strategies() -> tuple[PlanningStrategy, ...]:
    """Return the three Phase 2 baseline strategies in canonical comparison order."""
    return (
        StaticBaselineStrategy(),
        GreedyStrategy(),
        CostAwareStrategy(),
    )


def compare_strategies(
    planning_input: PlanningInput,
    strategies: Sequence[PlanningStrategy] | None = None,
) -> tuple[PlanEvaluation, ...]:
    """Run all ``strategies`` against the exact same ``planning_input`` and evaluate identical KPIs."""
    active = tuple(strategies) if strategies is not None else default_baseline_strategies()
    return tuple(evaluate_plan(planning_input, strategy.build_plan(planning_input)) for strategy in active)
