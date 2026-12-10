"""Phase 3, Task 2: MycoSpace Adaptive Optimization Strategy.

Implements :class:`MycoSpaceAdaptiveStrategy` conforming to
:class:`~mycospace.planning.PlanningStrategy`. It reuses the exact candidate
generation, safety constraints, no-move gate, handling weights, and discrete
overshoot scoring of :class:`~mycospace.strategies.CostAwareStrategy`, while
substituting effective route distance (``physical_distance / conductance``) from
a frozen :class:`~mycospace.network.ConductanceSnapshot`.

Task 2 boundary:
- Consumes an immutable :class:`ConductanceSnapshot` without mutating it.
- Never updates conductances, calculates rewards, or runs multi-episode learning.
- Never modifies actual inventory or reported physical travel distances.
- Never overrides blocked routes, route directionality, capacity limits,
  outbound stock reservations, or storage compatibility.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from .errors import ValidationError
from .models import Route
from .network import AdaptiveNetwork, ConductanceSnapshot
from .numeric import to_decimal
from .planning import CandidatePlan, PlanningInput
from .strategies import CostAwareStrategy


@dataclass(frozen=True)
class MycoSpaceAdaptiveStrategy:
    """Fungal/Physarum-inspired adaptive planner operating on a frozen :class:`ConductanceSnapshot`.

    Marginal cost per m³ relieved on active directed route ``r``:
        ``marginal_cost_per_m3 = handling_weight + distance_weight * (r.distance_m / C(r))``

    When all route conductances equal ``1.0``, effective distance equals physical
    distance and :meth:`build_plan` produces the exact same actions, routes, quantities,
    and status as :class:`~mycospace.strategies.CostAwareStrategy`.
    """

    conductance_snapshot: ConductanceSnapshot | None = None
    distance_weight: Decimal = Decimal("0.02")

    def __post_init__(self) -> None:
        if self.conductance_snapshot is not None and not isinstance(
            self.conductance_snapshot, ConductanceSnapshot
        ):
            raise TypeError(
                f"conductance_snapshot must be ConductanceSnapshot or None, got {type(self.conductance_snapshot).__name__}"
            )
        dw = to_decimal(self.distance_weight, "distance_weight")
        if dw < Decimal(0):
            raise ValidationError("distance_weight must be >= 0")
        object.__setattr__(self, "distance_weight", dw)

    @classmethod
    def from_network(
        cls,
        network: AdaptiveNetwork,
        *,
        distance_weight: Decimal | int | str = Decimal("0.02"),
    ) -> MycoSpaceAdaptiveStrategy:
        """Construct a strategy bound to an immutable snapshot of ``network``."""
        if not isinstance(network, AdaptiveNetwork):
            raise TypeError(f"network must be AdaptiveNetwork, got {type(network).__name__}")
        return cls(
            conductance_snapshot=network.snapshot(),
            distance_weight=to_decimal(distance_weight, "distance_weight"),
        )

    @property
    def name(self) -> str:
        return "mycospace"

    def build_plan(self, planning_input: PlanningInput) -> CandidatePlan:
        snapshot = self._resolve_snapshot(planning_input)
        optimizer = CostAwareStrategy(distance_weight=self.distance_weight)

        def _effective_route_distance(p_input: PlanningInput, route: Route) -> Decimal:
            return snapshot.effective_distance(
                route.route_id,
                blocked_route_ids=p_input.blocked_route_ids,
            )

        return optimizer._run_cost_optimizer(
            planning_input=planning_input,
            strategy_name=self.name,
            action_prefix="MYC",
            route_distance_fn=_effective_route_distance,
        )

    def _resolve_snapshot(self, planning_input: PlanningInput) -> ConductanceSnapshot:
        """Return validated frozen snapshot for ``planning_input.layout``."""
        layout = planning_input.layout
        if self.conductance_snapshot is None:
            return AdaptiveNetwork(layout).snapshot()

        snap = self.conductance_snapshot
        layout_route_ids = set(layout.routes.keys())
        snap_route_ids = set(snap.conductances.keys())
        if snap_route_ids != layout_route_ids:
            missing = sorted(layout_route_ids - snap_route_ids)
            extra = sorted(snap_route_ids - layout_route_ids)
            raise ValidationError(
                f"ConductanceSnapshot routes do not match WarehouseLayout routes "
                f"(missing={missing}, extra={extra})"
            )
        for rid, route in layout.routes.items():
            if snap.physical_distance(rid) != route.distance_m:
                raise ValidationError(
                    f"ConductanceSnapshot physical distance for {rid!r} ({snap.physical_distance(rid)}) "
                    f"does not match layout Route.distance_m ({route.distance_m})"
                )
        return snap
