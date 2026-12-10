"""Phase 3, Task 1: MycoSpace Adaptive Network Foundation.

Models a Physarum/mycelium-inspired adaptive conductance overlay on top of the
static :class:`~mycospace.layout.WarehouseLayout` directed :class:`~mycospace.models.Route`
graph, without mutating layout, routes, or actual inventory.

Key invariants:
- Exact ``Decimal`` arithmetic throughout (floats and booleans rejected).
- Directed edges: ``A -> B`` and ``B -> A`` have independent conductances.
- Blocked routes remain unusable for routing regardless of conductance, while
  preserving physical distance on ``Route.distance_m`` for KPI reporting.
- Conductances are clamped strictly to ``[min_conductance, max_conductance]``.
- Episode snapshots (:class:`ConductanceSnapshot`) are deeply immutable and only
  advance when an explicit post-episode update (:meth:`AdaptiveNetwork.apply_episode_update`)
  is invoked.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from types import MappingProxyType

from .errors import UnknownReferenceError, ValidationError
from .layout import WarehouseLayout
from .models import Route, _require_id
from .numeric import DecimalLike, to_decimal

DEFAULT_INITIAL_CONDUCTANCE = Decimal("1.0")
DEFAULT_MIN_CONDUCTANCE = Decimal("0.25")
DEFAULT_MAX_CONDUCTANCE = Decimal("4.0")
DEFAULT_LEARNING_RATE = Decimal("0.20")
DEFAULT_DECAY_RATE = Decimal("0.10")

# High-precision Decimal quantum for deterministic rounding of division operations
CONDUCTANCE_QUANTUM = Decimal("0.000001")


class BlockedRouteError(ValidationError):
    """Attempted to query usable routing distance on a blocked route."""


def clamp_conductance(
    value: Decimal,
    min_conductance: Decimal,
    max_conductance: Decimal,
) -> Decimal:
    """Clamp ``value`` into ``[min_conductance, max_conductance]`` and quantize deterministically."""
    quantized = value.quantize(CONDUCTANCE_QUANTUM)
    if quantized < min_conductance:
        return min_conductance
    if quantized > max_conductance:
        return max_conductance
    return quantized


def compute_effective_distance(physical_distance_m: DecimalLike, conductance: DecimalLike) -> Decimal:
    """Compute effective routing distance ``physical_distance_m / conductance``."""
    dist = to_decimal(physical_distance_m, "physical_distance_m")
    cond = to_decimal(conductance, "conductance")
    if dist <= Decimal(0):
        raise ValidationError(f"physical_distance_m must be > 0, got {dist}")
    if cond <= Decimal(0):
        raise ValidationError(f"conductance must be > 0, got {cond}")
    return (dist / cond).quantize(CONDUCTANCE_QUANTUM)


@dataclass(frozen=True, slots=True)
class ConductanceConfig:
    """Validated hyperparameters for adaptive route conductance dynamics."""

    initial_conductance: Decimal = DEFAULT_INITIAL_CONDUCTANCE
    min_conductance: Decimal = DEFAULT_MIN_CONDUCTANCE
    max_conductance: Decimal = DEFAULT_MAX_CONDUCTANCE
    learning_rate: Decimal = DEFAULT_LEARNING_RATE
    decay_rate: Decimal = DEFAULT_DECAY_RATE

    def __post_init__(self) -> None:
        init_c = to_decimal(self.initial_conductance, "initial_conductance")
        min_c = to_decimal(self.min_conductance, "min_conductance")
        max_c = to_decimal(self.max_conductance, "max_conductance")
        lr = to_decimal(self.learning_rate, "learning_rate")
        decay = to_decimal(self.decay_rate, "decay_rate")

        if min_c <= Decimal(0):
            raise ValidationError(f"min_conductance must be > 0, got {min_c}")
        if max_c < min_c:
            raise ValidationError(
                f"max_conductance ({max_c}) must be >= min_conductance ({min_c})"
            )
        if not (min_c <= init_c <= max_c):
            raise ValidationError(
                f"initial_conductance ({init_c}) must be within [{min_c}, {max_c}]"
            )
        if lr < Decimal(0):
            raise ValidationError(f"learning_rate must be >= 0, got {lr}")
        if not (Decimal(0) <= decay <= Decimal(1)):
            raise ValidationError(f"decay_rate must be in [0, 1], got {decay}")

        object.__setattr__(self, "initial_conductance", init_c)
        object.__setattr__(self, "min_conductance", min_c)
        object.__setattr__(self, "max_conductance", max_c)
        object.__setattr__(self, "learning_rate", lr)
        object.__setattr__(self, "decay_rate", decay)


@dataclass(frozen=True, slots=True)
class RouteUsageSample:
    """Single usage observation on a directed route within an episode.

    ``volume_m3`` weights ``reward`` during post-episode volume-weighted aggregation.
    ``reward`` is signed or non-negative quality feedback (e.g., ``1.0`` for clean
    overflow relief, lower or negative if downstream congestion occurred).
    """

    route_id: str
    volume_m3: Decimal
    reward: Decimal = Decimal("1.0")

    def __post_init__(self) -> None:
        _require_id(self.route_id, "route_id")
        vol = to_decimal(self.volume_m3, "volume_m3")
        rew = to_decimal(self.reward, "reward")
        if vol <= Decimal(0):
            raise ValidationError(
                f"RouteUsageSample on {self.route_id}: volume_m3 must be > 0, got {vol}"
            )
        object.__setattr__(self, "volume_m3", vol)
        object.__setattr__(self, "reward", rew)


@dataclass(frozen=True, slots=True)
class AggregatedRouteFeedback:
    """Deterministic volume-weighted reward summary for one route over an episode."""

    route_id: str
    usage_count: int
    total_volume_m3: Decimal
    weighted_reward: Decimal


def aggregate_route_feedback(
    samples: Iterable[RouteUsageSample],
    *,
    known_route_ids: Iterable[str] | None = None,
    blocked_route_ids: Iterable[str] = (),
) -> dict[str, AggregatedRouteFeedback]:
    """Aggregate repeated route usages using volume-weighted average reward.

    For route ``r`` used ``k`` times with ``(volume_i, reward_i)``:
        ``total_volume = sum(volume_i)``
        ``weighted_reward = sum(volume_i * reward_i) / total_volume``

    Results are ordered deterministically by ``route_id`` and independent of
    input sample ordering. Raises :class:`UnknownReferenceError` if ``known_route_ids``
    is provided and a sample references an unknown route, or :class:`BlockedRouteError`
    if a sample records flow on a blocked route.
    """
    known = set(known_route_ids) if known_route_ids is not None else None
    blocked = set(blocked_route_ids)

    counts: dict[str, int] = {}
    vol_sums: dict[str, Decimal] = {}
    weighted_sums: dict[str, Decimal] = {}

    for sample in samples:
        if not isinstance(sample, RouteUsageSample):
            raise TypeError(f"Expected RouteUsageSample, got {type(sample).__name__}")
        rid = sample.route_id
        if known is not None and rid not in known:
            raise UnknownReferenceError(f"Unknown route_id {rid!r} in RouteUsageSample")
        if rid in blocked:
            raise BlockedRouteError(
                f"Cannot record usage feedback for blocked route {rid!r}"
            )
        counts[rid] = counts.get(rid, 0) + 1
        vol_sums[rid] = vol_sums.get(rid, Decimal(0)) + sample.volume_m3
        weighted_sums[rid] = (
            weighted_sums.get(rid, Decimal(0)) + sample.volume_m3 * sample.reward
        )

    out: dict[str, AggregatedRouteFeedback] = {}
    for rid in sorted(counts):
        total_vol = vol_sums[rid]
        avg_reward = (weighted_sums[rid] / total_vol).quantize(CONDUCTANCE_QUANTUM)
        out[rid] = AggregatedRouteFeedback(
            route_id=rid,
            usage_count=counts[rid],
            total_volume_m3=total_vol,
            weighted_reward=avg_reward,
        )
    return out


def update_conductance_value(
    current: DecimalLike,
    config: ConductanceConfig,
    *,
    reward: DecimalLike | None = None,
) -> Decimal:
    """Compute next-episode conductance for a single directed route.

    Update law (relaxation toward baseline ``C0`` + reinforcement, clamped to ``[C_min, C_max]``):
        ``C_next = clamp(C0 + (1 - decay_rate) * (C_current - C0) + learning_rate * reward, C_min, C_max)``

    Unused eligible routes (``reward is None``) receive ``reward = 0``.
    """
    cur = to_decimal(current, "current")
    if cur <= Decimal(0):
        raise ValidationError(f"current conductance must be > 0, got {cur}")
    c0 = config.initial_conductance
    rew = to_decimal(reward, "reward") if reward is not None else Decimal(0)
    raw_next = c0 + (Decimal(1) - config.decay_rate) * (cur - c0) + config.learning_rate * rew
    return clamp_conductance(raw_next, config.min_conductance, config.max_conductance)


@dataclass(frozen=True, slots=True)
class AdaptiveEdgeView:
    """Read-only view of a single directed route inside a snapshot or adaptive network.

    ``physical_distance_m`` always equals the underlying ``Route.distance_m`` so physical
    KPI reporting can never be distorted by adaptive conductance.
    """

    route: Route
    conductance: Decimal
    is_blocked: bool

    @property
    def route_id(self) -> str:
        return self.route.route_id

    @property
    def origin_zone_id(self) -> str:
        return self.route.origin_zone_id

    @property
    def destination_zone_id(self) -> str:
        return self.route.destination_zone_id

    @property
    def physical_distance_m(self) -> Decimal:
        return self.route.distance_m

    @property
    def effective_distance_m(self) -> Decimal | None:
        """``physical_distance_m / conductance`` when active; ``None`` if blocked."""
        if self.is_blocked:
            return None
        return compute_effective_distance(self.route.distance_m, self.conductance)


@dataclass(frozen=True)
class ConductanceSnapshot:
    """Immutable episode snapshot of route conductances and effective distances."""

    episode_index: int
    config: ConductanceConfig
    conductances: Mapping[str, Decimal]
    physical_distances_m: Mapping[str, Decimal]

    def __post_init__(self) -> None:
        if isinstance(self.episode_index, bool) or not isinstance(self.episode_index, int) or self.episode_index < 0:
            raise ValidationError(f"episode_index must be an int >= 0, got {self.episode_index!r}")
        ordered_c = {k: to_decimal(v, f"conductance[{k}]") for k, v in sorted(self.conductances.items())}
        ordered_d = {k: to_decimal(v, f"physical_distance[{k}]") for k, v in sorted(self.physical_distances_m.items())}
        if set(ordered_c) != set(ordered_d):
            raise ValidationError("conductances and physical_distances_m must cover the exact same route IDs")
        for rid, c in ordered_c.items():
            if not (self.config.min_conductance <= c <= self.config.max_conductance):
                raise ValidationError(
                    f"Route {rid}: conductance {c} outside [{self.config.min_conductance}, {self.config.max_conductance}]"
                )
        object.__setattr__(self, "conductances", MappingProxyType(ordered_c))
        object.__setattr__(self, "physical_distances_m", MappingProxyType(ordered_d))

    def conductance(self, route_id: str) -> Decimal:
        try:
            return self.conductances[route_id]
        except KeyError:
            raise UnknownReferenceError(f"Unknown route {route_id!r}") from None

    def physical_distance(self, route_id: str) -> Decimal:
        try:
            return self.physical_distances_m[route_id]
        except KeyError:
            raise UnknownReferenceError(f"Unknown route {route_id!r}") from None

    def effective_distance(
        self,
        route_id: str,
        *,
        blocked_route_ids: Iterable[str] = (),
    ) -> Decimal:
        """Effective routing distance for ``route_id``; raises :class:`BlockedRouteError` if blocked."""
        c = self.conductance(route_id)
        if route_id in set(blocked_route_ids):
            raise BlockedRouteError(f"Route {route_id!r} is blocked and cannot be traversed")
        return compute_effective_distance(self.physical_distances_m[route_id], c)


@dataclass(frozen=True)
class EpisodeUpdateResult:
    """Immutable audit record produced by an explicit post-episode conductance update."""

    previous_snapshot: ConductanceSnapshot
    new_snapshot: ConductanceSnapshot
    feedback_by_route: Mapping[str, AggregatedRouteFeedback]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "feedback_by_route",
            MappingProxyType(dict(sorted(self.feedback_by_route.items()))),
        )


class AdaptiveNetwork:
    """Directed warehouse route network with adaptive conductances.

    Wraps a :class:`~mycospace.layout.WarehouseLayout` without mutating it.
    Conductances stay frozen during planning/evaluation and only change when
    :meth:`apply_episode_update` is explicitly called.
    """

    def __init__(
        self,
        layout: WarehouseLayout,
        config: ConductanceConfig | None = None,
        *,
        initial_conductances: Mapping[str, DecimalLike] | None = None,
    ) -> None:
        if not isinstance(layout, WarehouseLayout):
            raise TypeError(f"layout must be WarehouseLayout, got {type(layout).__name__}")
        self._layout = layout
        self._config = config if config is not None else ConductanceConfig()
        self._episode_index = 0

        conds: dict[str, Decimal] = {
            rid: self._config.initial_conductance for rid in sorted(layout.routes)
        }
        if initial_conductances is not None:
            for rid, raw_val in initial_conductances.items():
                if rid not in layout.routes:
                    raise UnknownReferenceError(f"Unknown route {rid!r} in initial_conductances")
                val = to_decimal(raw_val, f"initial_conductances[{rid}]")
                if not (self._config.min_conductance <= val <= self._config.max_conductance):
                    raise ValidationError(
                        f"Initial conductance {val} for route {rid!r} outside "
                        f"[{self._config.min_conductance}, {self._config.max_conductance}]"
                    )
                conds[rid] = val
        self._conductances: dict[str, Decimal] = conds

    @property
    def layout(self) -> WarehouseLayout:
        return self._layout

    @property
    def config(self) -> ConductanceConfig:
        return self._config

    @property
    def episode_index(self) -> int:
        return self._episode_index

    def conductance(self, route_id: str) -> Decimal:
        if route_id not in self._layout.routes:
            raise UnknownReferenceError(f"Unknown route {route_id!r}")
        return self._conductances[route_id]

    def physical_distance(self, route_id: str) -> Decimal:
        """Original physical distance (m) of ``route_id``; never scaled by conductance."""
        if route_id not in self._layout.routes:
            raise UnknownReferenceError(f"Unknown route {route_id!r}")
        return self._layout.routes[route_id].distance_m

    def effective_distance(
        self,
        route_id: str,
        *,
        blocked_route_ids: Iterable[str] = (),
    ) -> Decimal:
        """Effective routing distance ``physical_distance / conductance`` for an active route.

        Raises :class:`BlockedRouteError` if ``route_id`` is in ``blocked_route_ids`` so
        blocked routes can never be selected even at maximum conductance.
        """
        if route_id not in self._layout.routes:
            raise UnknownReferenceError(f"Unknown route {route_id!r}")
        blocked = self._validate_blocked_ids(blocked_route_ids)
        if route_id in blocked:
            raise BlockedRouteError(f"Route {route_id!r} is blocked and unusable")
        route = self._layout.routes[route_id]
        return compute_effective_distance(route.distance_m, self._conductances[route_id])

    def edge_view(
        self,
        route_id: str,
        *,
        blocked_route_ids: Iterable[str] = (),
    ) -> AdaptiveEdgeView:
        if route_id not in self._layout.routes:
            raise UnknownReferenceError(f"Unknown route {route_id!r}")
        blocked = self._validate_blocked_ids(blocked_route_ids)
        return AdaptiveEdgeView(
            route=self._layout.routes[route_id],
            conductance=self._conductances[route_id],
            is_blocked=route_id in blocked,
        )

    def active_edges_from(
        self,
        origin_zone_id: str,
        *,
        blocked_route_ids: Iterable[str] = (),
    ) -> tuple[AdaptiveEdgeView, ...]:
        """Unblocked directed edges leaving ``origin_zone_id``, ordered deterministically by
        ``(effective_distance_m, physical_distance_m, destination_zone_id, route_id)``.
        """
        self._layout.zone(origin_zone_id)  # validate zone exists
        blocked = self._validate_blocked_ids(blocked_route_ids)
        edges = [
            AdaptiveEdgeView(
                route=r,
                conductance=self._conductances[r.route_id],
                is_blocked=False,
            )
            for r in self._layout.routes.values()
            if r.origin_zone_id == origin_zone_id and r.route_id not in blocked
        ]
        edges.sort(
            key=lambda e: (
                e.effective_distance_m,  # non-None because blocked edges are excluded
                e.physical_distance_m,
                e.destination_zone_id,
                e.route_id,
            )
        )
        return tuple(edges)

    def best_active_edge(
        self,
        origin_zone_id: str,
        destination_zone_id: str,
        *,
        blocked_route_ids: Iterable[str] = (),
    ) -> AdaptiveEdgeView | None:
        """Lowest-effective-distance active directed edge from ``origin_zone_id`` to ``destination_zone_id``."""
        self._layout.zone(destination_zone_id)
        for edge in self.active_edges_from(origin_zone_id, blocked_route_ids=blocked_route_ids):
            if edge.destination_zone_id == destination_zone_id:
                return edge
        return None

    def snapshot(self) -> ConductanceSnapshot:
        """Create an immutable snapshot of current episode conductances and physical distances."""
        return ConductanceSnapshot(
            episode_index=self._episode_index,
            config=self._config,
            conductances=dict(self._conductances),
            physical_distances_m={
                rid: self._layout.routes[rid].distance_m for rid in sorted(self._layout.routes)
            },
        )

    def apply_episode_update(
        self,
        samples: Sequence[RouteUsageSample] = (),
        *,
        blocked_route_ids: Iterable[str] = (),
    ) -> EpisodeUpdateResult:
        """Explicit post-episode update: aggregate volume-weighted rewards, apply reinforcement & decay.

        - Every route updates via relaxation toward ``C0`` plus reinforcement:
          ``C_next = clamp(C0 + (1 - decay) * (C_current - C0) + lr * reward, C_min, C_max)``.
        - Used active routes use their volume-weighted ``reward``; unused routes receive ``reward = 0``.
        - Atomic: validates all samples and blocked IDs before mutating network state.
        """
        blocked = self._validate_blocked_ids(blocked_route_ids)
        feedback = aggregate_route_feedback(
            samples,
            known_route_ids=self._layout.routes.keys(),
            blocked_route_ids=blocked,
        )
        prev_snap = self.snapshot()

        next_conductances: dict[str, Decimal] = {}
        for rid in sorted(self._layout.routes):
            fb = feedback.get(rid)
            reward = fb.weighted_reward if fb is not None else Decimal(0)
            next_conductances[rid] = update_conductance_value(
                self._conductances[rid],
                self._config,
                reward=reward,
            )

        self._conductances = next_conductances
        self._episode_index += 1
        new_snap = self.snapshot()
        return EpisodeUpdateResult(
            previous_snapshot=prev_snap,
            new_snapshot=new_snap,
            feedback_by_route=feedback,
        )

    def _validate_blocked_ids(self, blocked_route_ids: Iterable[str]) -> frozenset[str]:
        blocked = frozenset(blocked_route_ids)
        for rid in blocked:
            if rid not in self._layout.routes:
                raise UnknownReferenceError(f"Unknown blocked route_id {rid!r}")
        return blocked
