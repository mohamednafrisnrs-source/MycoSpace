"""Phase 3, Task 3: MycoSpace Episode Learning Engine.

Provides:
1. Deterministic 48-hour episode runner (:func:`run_episode`, :class:`EpisodeWindow`).
2. Frozen :class:`~mycospace.network.ConductanceSnapshot` usage within each episode.
3. Exact piecewise-constant time-weighted warehouse pressure integration in m³-hours
   (:func:`compute_warehouse_pressure`).
4. Action-level leave-one-out counterfactual reward evaluation (:func:`evaluate_action_rewards`)
   with physical volume-distance cost normalization (configurable ``vd_reference_m4 > 0``).
5. Volume-weighted route feedback aggregation and exactly one post-episode conductance
   update per completed learning episode (reusing :class:`~mycospace.network.AdaptiveNetwork`).
6. Controlled multi-episode learning experiment runner (:func:`run_learning_experiment`)
   comparing learning MycoSpace, no-learning MycoSpace control, and ``CostAwareStrategy``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
import time
from types import MappingProxyType

from .errors import ValidationError
from .models import _require_id
from .network import (
    CONDUCTANCE_QUANTUM,
    AdaptiveNetwork,
    AggregatedRouteFeedback,
    ConductanceConfig,
    ConductanceSnapshot,
    EpisodeUpdateResult,
    RouteUsageSample,
    aggregate_route_feedback,
)
from .mycelium import MycoSpaceAdaptiveStrategy
from .numeric import DecimalLike, to_decimal
from .planning import (
    CandidatePlan,
    DirectPutawayAction,
    PlanEvaluation,
    PlanningInput,
    PlanningStrategy,
    RelocationAction,
    build_transformed_events,
    evaluate_plan,
)
from .simulation import ProjectionResult, project
from .strategies import CostAwareStrategy

DEFAULT_EPISODE_DURATION_HOURS = Decimal("48")
DEFAULT_VD_REFERENCE_M4 = Decimal("25000")
DEFAULT_PRESSURE_EPSILON = Decimal("0.000001")
REWARD_BENEFIT_WEIGHT = Decimal("0.7")
REWARD_COST_WEIGHT = Decimal("0.3")
PRESSURE_QUANTUM = Decimal("0.000001")
SECONDS_PER_HOUR = Decimal("3600")


def _clip(value: Decimal, lower: Decimal, upper: Decimal) -> Decimal:
    if value < lower:
        return lower
    if value > upper:
        return upper
    return value


@dataclass(frozen=True, slots=True)
class EpisodeWindow:
    """Explicit time window ``[start, end]`` over which episode pressure is integrated.

    Defaults to a 48-hour window starting at ``start``.
    """

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        for label, dt in (("start", self.start), ("end", self.end)):
            if not isinstance(dt, datetime) or dt.tzinfo is None or dt.utcoffset() is None:
                raise ValidationError(f"EpisodeWindow.{label} must be a timezone-aware datetime")
        if self.end <= self.start:
            raise ValidationError(
                f"EpisodeWindow.end ({self.end.isoformat()}) must be after start ({self.start.isoformat()})"
            )

    @classmethod
    def for_hours(
        cls,
        start: datetime,
        duration_hours: DecimalLike = DEFAULT_EPISODE_DURATION_HOURS,
    ) -> EpisodeWindow:
        hours = to_decimal(duration_hours, "duration_hours")
        if hours <= Decimal(0):
            raise ValidationError(f"duration_hours must be > 0, got {hours}")
        seconds = float(hours * SECONDS_PER_HOUR)
        return cls(start=start, end=start + timedelta(seconds=seconds))

    @property
    def duration_hours(self) -> Decimal:
        delta_seconds = Decimal(str((self.end - self.start).total_seconds()))
        return (delta_seconds / SECONDS_PER_HOUR).quantize(PRESSURE_QUANTUM)


@dataclass(frozen=True, slots=True)
class RewardConfig:
    """Validated parameters for counterfactual action reward evaluation.

    - ``vd_reference_m4``: Positive reference physical volume-distance scale (m³·m)
      used to normalize physical transport cost ``K_a = clip(VD_a / VD_reference, 0, 1)``.
      Default ``25000`` m³·m corresponds to moving ~200 m³ across a 125 m warehouse corridor.
    - ``epsilon``: Positive denominator floor in
      ``B_a = clip((P_without_a - P_with) / max(P_without_a, epsilon), -1, 1)``.
    """

    vd_reference_m4: Decimal = DEFAULT_VD_REFERENCE_M4
    epsilon: Decimal = DEFAULT_PRESSURE_EPSILON

    def __post_init__(self) -> None:
        vd_ref = to_decimal(self.vd_reference_m4, "vd_reference_m4")
        eps = to_decimal(self.epsilon, "epsilon")
        if vd_ref <= Decimal(0):
            raise ValidationError(f"vd_reference_m4 must be > 0, got {vd_ref}")
        if eps <= Decimal(0):
            raise ValidationError(f"epsilon must be > 0, got {eps}")
        object.__setattr__(self, "vd_reference_m4", vd_ref)
        object.__setattr__(self, "epsilon", eps)


@dataclass(frozen=True)
class PressureBreakdown:
    """Exact time-weighted warehouse pressure in m³-hours across an :class:`EpisodeWindow`."""

    window: EpisodeWindow
    total_pressure_m3_hours: Decimal
    zone_pressure_m3_hours: Mapping[str, Decimal]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "zone_pressure_m3_hours",
            MappingProxyType(dict(sorted(self.zone_pressure_m3_hours.items()))),
        )


def compute_warehouse_pressure(
    planning_input: PlanningInput,
    projection: ProjectionResult,
    window: EpisodeWindow,
) -> PressureBreakdown:
    """Compute exact piecewise-constant time-weighted warehouse pressure in m³-hours:

        ``P = sum_z integral_{window.start}^{window.end} max(0, occupancy_z(t) - threshold_z) dt``

    where ``threshold_z = capacity_z * warning_threshold`` (or ``planning_ceiling_m3(z)`` when
    ``PlanningInput.threshold_override`` is set).

    Validates that all projected events fall within ``[window.start, window.end]``.
    """
    for ev in projection.events:
        if ev.timestamp < window.start or ev.timestamp > window.end:
            raise ValidationError(
                f"Event {ev.event_id} at {ev.timestamp.isoformat()} lies outside episode window "
                f"[{window.start.isoformat()}, {window.end.isoformat()}]"
            )

    zone_pressures: dict[str, Decimal] = {}
    total = Decimal(0)

    for zid in sorted(planning_input.layout.zones):
        zp = projection.zones[zid]
        # Spec: threshold_z = capacity_z * warning_threshold (honoring threshold_override if configured)
        threshold_m3 = planning_input.planning_ceiling_m3(zid)

        cur_t = window.start
        cur_occ = zp.timeline[0].occupied_m3
        accum_seconds = Decimal(0)

        for point in zp.timeline[1:]:
            assert point.timestamp is not None
            dt_sec = Decimal(str((point.timestamp - cur_t).total_seconds()))
            if dt_sec > Decimal(0):
                excess = max(Decimal(0), cur_occ - threshold_m3)
                if excess > Decimal(0):
                    accum_seconds += excess * dt_sec
            cur_t = point.timestamp
            cur_occ = point.occupied_m3

        tail_sec = Decimal(str((window.end - cur_t).total_seconds()))
        if tail_sec > Decimal(0):
            excess = max(Decimal(0), cur_occ - threshold_m3)
            if excess > Decimal(0):
                accum_seconds += excess * tail_sec

        p_hours = (accum_seconds / SECONDS_PER_HOUR).quantize(PRESSURE_QUANTUM)
        zone_pressures[zid] = p_hours
        total += p_hours

    return PressureBreakdown(
        window=window,
        total_pressure_m3_hours=total.quantize(PRESSURE_QUANTUM),
        zone_pressure_m3_hours=zone_pressures,
    )


@dataclass(frozen=True, slots=True)
class ActionRewardRecord:
    """Audit record for a single action's leave-one-out counterfactual evaluation."""

    action_id: str
    action_kind: str  # "direct_putaway" or "relocation"
    route_id: str
    volume_m3: Decimal
    physical_distance_m: Decimal
    physical_volume_distance_m4: Decimal
    counterfactual_reliable: bool
    pressure_with_m3_hours: Decimal
    pressure_without_m3_hours: Decimal | None
    benefit_b: Decimal | None
    cost_k: Decimal | None
    reward_r: Decimal | None
    skipped_reason: str = ""


def compute_action_reward_terms(
    *,
    pressure_with_m3_hours: DecimalLike,
    pressure_without_m3_hours: DecimalLike,
    physical_volume_distance_m4: DecimalLike,
    reward_config: RewardConfig,
) -> tuple[Decimal, Decimal, Decimal]:
    """Compute ``(B_a, K_a, R_a)`` using the exact specification formulas:

        ``B_a = clip((P_without_a - P_with) / max(P_without_a, epsilon), -1, 1)``
        ``K_a = clip(VD_a / VD_reference, 0, 1)``
        ``R_a = clip(0.7 * B_a - 0.3 * K_a, -1, 1)``
    """
    p_with = to_decimal(pressure_with_m3_hours, "pressure_with_m3_hours")
    p_without = to_decimal(pressure_without_m3_hours, "pressure_without_m3_hours")
    vd_a = to_decimal(physical_volume_distance_m4, "physical_volume_distance_m4")
    if vd_a < Decimal(0):
        raise ValidationError(f"physical_volume_distance_m4 must be >= 0, got {vd_a}")

    denom = max(p_without, reward_config.epsilon)
    raw_b = (p_without - p_with) / denom
    b_a = _clip(raw_b, Decimal("-1"), Decimal("1")).quantize(CONDUCTANCE_QUANTUM)

    raw_k = vd_a / reward_config.vd_reference_m4
    k_a = _clip(raw_k, Decimal("0"), Decimal("1")).quantize(CONDUCTANCE_QUANTUM)

    raw_r = REWARD_BENEFIT_WEIGHT * b_a - REWARD_COST_WEIGHT * k_a
    r_a = _clip(raw_r, Decimal("-1"), Decimal("1")).quantize(CONDUCTANCE_QUANTUM)
    return b_a, k_a, r_a


def evaluate_action_rewards(
    planning_input: PlanningInput,
    evaluation: PlanEvaluation,
    window: EpisodeWindow,
    reward_config: RewardConfig | None = None,
) -> tuple[tuple[ActionRewardRecord, ...], tuple[RouteUsageSample, ...]]:
    """Evaluate leave-one-out counterfactual rewards for every action in ``evaluation.plan``.

    If the baseline evaluation has no valid projection or if removing action ``a``
    produces an invalid/unsimulatable counterfactual (e.g., dependent downstream pick
    would experience negative stock when ``a`` is removed in isolation), no synthetic
    reward is invented: ``counterfactual_reliable=False`` is recorded and no
    :class:`RouteUsageSample` is emitted for ``a``.
    """
    cfg = reward_config if reward_config is not None else RewardConfig()
    plan = evaluation.plan
    layout = planning_input.layout

    if evaluation.projection is None or not evaluation.is_valid:
        return (), ()

    p_with = compute_warehouse_pressure(
        planning_input, evaluation.projection, window
    ).total_pressure_m3_hours

    records: list[ActionRewardRecord] = []
    samples: list[RouteUsageSample] = []

    # Evaluate direct putaways in deterministic order
    for idx, dp in enumerate(plan.direct_putaways):
        vol = layout.sku(dp.sku_id).volume_for(dp.quantity)
        phys_dist = layout.routes[dp.route_id].distance_m
        phys_vd = vol * phys_dist

        without_plan = CandidatePlan(
            strategy_name=plan.strategy_name,
            status=plan.status,
            direct_putaways=plan.direct_putaways[:idx] + plan.direct_putaways[idx + 1 :],
            relocations=plan.relocations,
        )
        rec, sample = _evaluate_single_counterfactual(
            planning_input=planning_input,
            without_plan=without_plan,
            window=window,
            reward_config=cfg,
            p_with=p_with,
            action_id=dp.action_id,
            action_kind="direct_putaway",
            route_id=dp.route_id,
            vol=vol,
            phys_dist=phys_dist,
            phys_vd=phys_vd,
        )
        records.append(rec)
        if sample is not None:
            samples.append(sample)

    # Evaluate relocations in deterministic order
    for idx, rel in enumerate(plan.relocations):
        vol = layout.sku(rel.sku_id).volume_for(rel.quantity)
        phys_dist = layout.routes[rel.route_id].distance_m
        phys_vd = vol * phys_dist

        without_plan = CandidatePlan(
            strategy_name=plan.strategy_name,
            status=plan.status,
            direct_putaways=plan.direct_putaways,
            relocations=plan.relocations[:idx] + plan.relocations[idx + 1 :],
        )
        rec, sample = _evaluate_single_counterfactual(
            planning_input=planning_input,
            without_plan=without_plan,
            window=window,
            reward_config=cfg,
            p_with=p_with,
            action_id=rel.action_id,
            action_kind="relocation",
            route_id=rel.route_id,
            vol=vol,
            phys_dist=phys_dist,
            phys_vd=phys_vd,
        )
        records.append(rec)
        if sample is not None:
            samples.append(sample)

    return tuple(records), tuple(samples)


def _evaluate_single_counterfactual(
    *,
    planning_input: PlanningInput,
    without_plan: CandidatePlan,
    window: EpisodeWindow,
    reward_config: RewardConfig,
    p_with: Decimal,
    action_id: str,
    action_kind: str,
    route_id: str,
    vol: Decimal,
    phys_dist: Decimal,
    phys_vd: Decimal,
) -> tuple[ActionRewardRecord, RouteUsageSample | None]:
    transformed, violations = build_transformed_events(planning_input, without_plan)
    if violations:
        return (
            ActionRewardRecord(
                action_id=action_id,
                action_kind=action_kind,
                route_id=route_id,
                volume_m3=vol,
                physical_distance_m=phys_dist,
                physical_volume_distance_m4=phys_vd,
                counterfactual_reliable=False,
                pressure_with_m3_hours=p_with,
                pressure_without_m3_hours=None,
                benefit_b=None,
                cost_k=None,
                reward_r=None,
                skipped_reason="; ".join(violations),
            ),
            None,
        )

    try:
        cf_projection = project(planning_input.snapshot, transformed)
        p_without = compute_warehouse_pressure(
            planning_input, cf_projection, window
        ).total_pressure_m3_hours
    except Exception as exc:
        return (
            ActionRewardRecord(
                action_id=action_id,
                action_kind=action_kind,
                route_id=route_id,
                volume_m3=vol,
                physical_distance_m=phys_dist,
                physical_volume_distance_m4=phys_vd,
                counterfactual_reliable=False,
                pressure_with_m3_hours=p_with,
                pressure_without_m3_hours=None,
                benefit_b=None,
                cost_k=None,
                reward_r=None,
                skipped_reason=str(exc),
            ),
            None,
        )

    b_a, k_a, r_a = compute_action_reward_terms(
        pressure_with_m3_hours=p_with,
        pressure_without_m3_hours=p_without,
        physical_volume_distance_m4=phys_vd,
        reward_config=reward_config,
    )
    record = ActionRewardRecord(
        action_id=action_id,
        action_kind=action_kind,
        route_id=route_id,
        volume_m3=vol,
        physical_distance_m=phys_dist,
        physical_volume_distance_m4=phys_vd,
        counterfactual_reliable=True,
        pressure_with_m3_hours=p_with,
        pressure_without_m3_hours=p_without,
        benefit_b=b_a,
        cost_k=k_a,
        reward_r=r_a,
    )
    return record, RouteUsageSample(route_id=route_id, volume_m3=vol, reward=r_a)


@dataclass(frozen=True)
class EpisodeResult:
    """Complete immutable record of one 48-hour episode execution."""

    episode_number: int
    strategy_name: str
    window: EpisodeWindow
    evaluation: PlanEvaluation
    pressure: PressureBreakdown | None
    conductance_before: ConductanceSnapshot | None
    conductance_after: ConductanceSnapshot | None
    action_rewards: tuple[ActionRewardRecord, ...]
    route_feedback: Mapping[str, AggregatedRouteFeedback]
    conductance_updated: bool
    scenario_name: str = ""
    runtime_ms: Decimal = field(default=Decimal("0"), compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "action_rewards", tuple(self.action_rewards))
        object.__setattr__(
            self,
            "route_feedback",
            MappingProxyType(dict(sorted(self.route_feedback.items()))),
        )
        rt = to_decimal(self.runtime_ms, "runtime_ms")
        if rt < Decimal(0):
            raise ValidationError(f"runtime_ms must be >= 0, got {rt}")
        object.__setattr__(self, "runtime_ms", rt)

    @property
    def total_moved_volume_m3(self) -> Decimal:
        """Total physical volume (m³) moved across direct putaways and relocations."""
        k = self.evaluation.kpis
        return k.redirected_putaway_volume_m3 + k.relocated_volume_m3


def resolve_episode_window(
    planning_input: PlanningInput,
    window: EpisodeWindow | None = None,
    *,
    duration_hours: DecimalLike = DEFAULT_EPISODE_DURATION_HOURS,
) -> EpisodeWindow:
    """Return ``window`` if supplied, or a deterministic ``duration_hours`` (default 48h) window.

    When derived automatically, ``start`` is ``snapshot.last_event_at`` if present,
    otherwise the earliest event timestamp in ``planning_input.events``.
    """
    if window is not None:
        return window
    if planning_input.snapshot.last_event_at is not None:
        start = planning_input.snapshot.last_event_at
    elif planning_input.events:
        start = planning_input.events[0].timestamp
    else:
        raise ValidationError(
            "Cannot infer EpisodeWindow start from empty events and last_event_at=None; pass an explicit EpisodeWindow"
        )
    return EpisodeWindow.for_hours(start, duration_hours)


def run_episode(
    planning_input: PlanningInput,
    *,
    network: AdaptiveNetwork | None = None,
    strategy: PlanningStrategy | None = None,
    window: EpisodeWindow | None = None,
    reward_config: RewardConfig | None = None,
    learning_enabled: bool = True,
    distance_weight: DecimalLike = Decimal("0.02"),
    episode_number: int = 1,
    scenario_name: str = "",
) -> EpisodeResult:
    """Execute one deterministic episode (default 48 hours).

    - Freezes ``conductance_before = network.snapshot()`` before planning.
    - Builds a candidate plan and evaluates physical KPIs on an isolated simulation copy
      (starting inventory snapshot is never mutated).
    - Integrates piecewise-constant warehouse pressure over ``window``.
    - Evaluates leave-one-out counterfactual rewards and aggregates volume-weighted route feedback.
    - Performs **at most one** post-episode conductance update on ``network``:
      only when ``network is not None``, ``learning_enabled=True``, and ``evaluation.is_valid``.
    """
    t_start_ns = time.perf_counter_ns()
    if episode_number < 1:
        raise ValidationError(f"episode_number must be >= 1, got {episode_number}")
    ep_window = resolve_episode_window(planning_input, window)
    cfg = reward_config if reward_config is not None else RewardConfig()

    frozen_before: ConductanceSnapshot | None = (
        network.snapshot() if network is not None else None
    )

    if strategy is not None:
        active_strategy = strategy
    elif frozen_before is not None:
        active_strategy = MycoSpaceAdaptiveStrategy(
            conductance_snapshot=frozen_before,
            distance_weight=to_decimal(distance_weight, "distance_weight"),
        )
    else:
        raise ValidationError("Provide either `network` or `strategy` to run_episode")

    plan = active_strategy.build_plan(planning_input)
    evaluation = evaluate_plan(planning_input, plan)

    # Verify frozen snapshot was not mutated during planning or evaluation
    if network is not None and frozen_before is not None:
        assert network.snapshot() == frozen_before

    if evaluation.projection is None or not evaluation.is_valid:
        elapsed_ms = (Decimal(time.perf_counter_ns() - t_start_ns) / Decimal("1000000")).quantize(
            Decimal("0.001")
        )
        return EpisodeResult(
            episode_number=episode_number,
            strategy_name=active_strategy.name,
            window=ep_window,
            evaluation=evaluation,
            pressure=None,
            conductance_before=frozen_before,
            conductance_after=frozen_before,
            action_rewards=(),
            route_feedback={},
            conductance_updated=False,
            scenario_name=scenario_name,
            runtime_ms=elapsed_ms,
        )

    pressure = compute_warehouse_pressure(planning_input, evaluation.projection, ep_window)
    action_rewards, usage_samples = evaluate_action_rewards(
        planning_input, evaluation, ep_window, cfg
    )
    feedback = aggregate_route_feedback(
        usage_samples,
        known_route_ids=planning_input.layout.routes.keys(),
        blocked_route_ids=planning_input.blocked_route_ids,
    )

    conductance_after = frozen_before
    updated = False
    if network is not None and learning_enabled:
        update_res: EpisodeUpdateResult = network.apply_episode_update(
            usage_samples,
            blocked_route_ids=planning_input.blocked_route_ids,
        )
        conductance_after = update_res.new_snapshot
        updated = True

    elapsed_ms = (Decimal(time.perf_counter_ns() - t_start_ns) / Decimal("1000000")).quantize(
        Decimal("0.001")
    )
    return EpisodeResult(
        episode_number=episode_number,
        strategy_name=active_strategy.name,
        window=ep_window,
        evaluation=evaluation,
        pressure=pressure,
        conductance_before=frozen_before,
        conductance_after=conductance_after,
        action_rewards=action_rewards,
        route_feedback=feedback,
        conductance_updated=updated,
        scenario_name=scenario_name,
        runtime_ms=elapsed_ms,
    )


@dataclass(frozen=True)
class EpisodeScenarioSpec:
    """Specification of one episode's starting inventory, external events, constraints, and window."""

    name: str
    planning_input: PlanningInput
    window: EpisodeWindow

    def __post_init__(self) -> None:
        _require_id(self.name, "name")


@dataclass(frozen=True)
class LearningExperimentResult:
    """Controlled multi-episode comparison across three experimental arms:

    1. ``learning_episodes``: MycoSpace with conductance preserved & updated across episodes.
    2. ``no_learning_episodes``: MycoSpace control with conductance reset to ``C0`` every episode.
    3. ``cost_aware_episodes``: Conventional ``CostAwareStrategy`` baseline on the exact same episodes.
    """

    num_episodes: int
    window: EpisodeWindow
    conductance_config: ConductanceConfig
    reward_config: RewardConfig
    learning_episodes: tuple[EpisodeResult, ...]
    no_learning_episodes: tuple[EpisodeResult, ...]
    cost_aware_episodes: tuple[EpisodeResult, ...]
    final_network_snapshot: ConductanceSnapshot
    scenario_names: tuple[str, ...] = ()
    episode_windows: tuple[EpisodeWindow, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "scenario_names", tuple(self.scenario_names))
        object.__setattr__(
            self,
            "episode_windows",
            tuple(self.episode_windows) if self.episode_windows else tuple(e.window for e in self.learning_episodes),
        )


def run_scenario_sequence_experiment(
    scenarios: Sequence[EpisodeScenarioSpec],
    *,
    conductance_config: ConductanceConfig | None = None,
    reward_config: RewardConfig | None = None,
    initial_conductances: Mapping[str, DecimalLike] | None = None,
    distance_weight: DecimalLike = Decimal("0.02"),
) -> LearningExperimentResult:
    """Run a controlled multi-episode experiment over an ordered sequence of distinct warehouse scenarios.

    Benchmark rules enforced:
    - All scenarios must share compatible route graphs on the same warehouse layout.
    - At episode ``k``, all three arms receive the exact same ``scenarios[k].planning_input``
      and ``scenarios[k].window`` (with inventory reset to ``scenarios[k].planning_input.snapshot``).
    - Learned conductance persists across episodes ONLY in the learning arm.
    - Conductance resets to the initial configuration every episode in the no-learning control arm.
    - ``CostAwareStrategy`` serves as the conventional baseline arm.
    """
    specs = tuple(scenarios)
    if not specs:
        raise ValidationError("scenarios sequence must contain at least one EpisodeScenarioSpec")

    base_layout = specs[0].planning_input.layout
    base_routes = {rid: r for rid, r in base_layout.routes.items()}
    for spec in specs[1:]:
        other_routes = {rid: r for rid, r in spec.planning_input.layout.routes.items()}
        if other_routes != base_routes:
            raise ValidationError(
                f"Scenario {spec.name!r} route graph does not match base layout routes"
            )

    c_cfg = conductance_config if conductance_config is not None else ConductanceConfig()
    r_cfg = reward_config if reward_config is not None else RewardConfig()
    dw = to_decimal(distance_weight, "distance_weight")

    learning_net = AdaptiveNetwork(
        base_layout,
        c_cfg,
        initial_conductances=initial_conductances,
    )
    cost_strategy = CostAwareStrategy(distance_weight=dw)

    learning_runs: list[EpisodeResult] = []
    control_runs: list[EpisodeResult] = []
    cost_runs: list[EpisodeResult] = []

    for ep, spec in enumerate(specs, start=1):
        learning_runs.append(
            run_episode(
                spec.planning_input,
                network=learning_net,
                window=spec.window,
                reward_config=r_cfg,
                learning_enabled=True,
                distance_weight=dw,
                episode_number=ep,
                scenario_name=spec.name,
            )
        )

        fresh_control_net = AdaptiveNetwork(
            spec.planning_input.layout,
            c_cfg,
            initial_conductances=initial_conductances,
        )
        control_runs.append(
            run_episode(
                spec.planning_input,
                network=fresh_control_net,
                window=spec.window,
                reward_config=r_cfg,
                learning_enabled=False,
                distance_weight=dw,
                episode_number=ep,
                scenario_name=spec.name,
            )
        )

        cost_runs.append(
            run_episode(
                spec.planning_input,
                strategy=cost_strategy,
                window=spec.window,
                reward_config=r_cfg,
                learning_enabled=False,
                distance_weight=dw,
                episode_number=ep,
                scenario_name=spec.name,
            )
        )

    return LearningExperimentResult(
        num_episodes=len(specs),
        window=specs[0].window,
        conductance_config=c_cfg,
        reward_config=r_cfg,
        learning_episodes=tuple(learning_runs),
        no_learning_episodes=tuple(control_runs),
        cost_aware_episodes=tuple(cost_runs),
        final_network_snapshot=learning_net.snapshot(),
        scenario_names=tuple(s.name for s in specs),
        episode_windows=tuple(s.window for s in specs),
    )


def run_learning_experiment(
    planning_input: PlanningInput,
    *,
    num_episodes: int = 5,
    window: EpisodeWindow | None = None,
    conductance_config: ConductanceConfig | None = None,
    reward_config: RewardConfig | None = None,
    initial_conductances: Mapping[str, DecimalLike] | None = None,
    distance_weight: DecimalLike = Decimal("0.02"),
) -> LearningExperimentResult:
    """Run a controlled ``num_episodes`` benchmark repeating ``planning_input`` across episodes."""
    if isinstance(num_episodes, bool) or not isinstance(num_episodes, int) or num_episodes < 1:
        raise ValidationError(f"num_episodes must be an int >= 1, got {num_episodes!r}")

    ep_window = resolve_episode_window(planning_input, window)
    specs = [
        EpisodeScenarioSpec(
            name=f"episode_{ep}",
            planning_input=planning_input,
            window=ep_window,
        )
        for ep in range(1, num_episodes + 1)
    ]
    return run_scenario_sequence_experiment(
        specs,
        conductance_config=conductance_config,
        reward_config=reward_config,
        initial_conductances=initial_conductances,
        distance_weight=distance_weight,
    )
