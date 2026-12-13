"""Phase 4 thin UI adapter layer for the MycoSpace Streamlit prototype.

Strictly delegates all simulation, planning, optimization, pressure integration,
reward evaluation, and conductance updates to existing backend modules
(:mod:`mycospace.synthetic`, :mod:`mycospace.scenarios`, :mod:`mycospace.learning`,
:mod:`mycospace.network`, and :mod:`mycospace.planning`).

No optimization mathematics or hardcoded performance numbers live here.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from types import MappingProxyType

from .custom_warehouse import CompiledCustomWarehouse
from .errors import ValidationError
from .inventory import InventorySnapshot
from .learning import (
    DEFAULT_VD_REFERENCE_M4,
    EpisodeResult,
    EpisodeScenarioSpec,
    LearningExperimentResult,
    RewardConfig,
    run_learning_experiment,
    run_scenario_sequence_experiment,
)
from .network import (
    DEFAULT_DECAY_RATE,
    DEFAULT_INITIAL_CONDUCTANCE,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MAX_CONDUCTANCE,
    DEFAULT_MIN_CONDUCTANCE,
    ConductanceConfig,
)
from .numeric import DecimalLike, to_decimal
from .occupancy import ZoneOccupancy
from .planning import PlanStatus, PlanningInput
from .scenarios import (
    LEARNING_DEFAULT_SEED,
    adaptive_learning_48h_scenario,
    changing_conditions_5ep_scenarios,
)
from .shelf_identification import (
    ActionShelfRecommendation,
    ShelfIdentificationStatus,
    WarehouseShelfCatalog,
    build_synthetic_shelf_catalog,
    identify_shelves_for_evaluation,
)
from .synthetic import build_synthetic_inventory

EXPERIMENT_MODES = ("changing", "stationary")
ARM_KEYS = ("mycospace_learn", "mycospace_ctrl", "cost_aware")
ARM_LABELS: Mapping[str, str] = MappingProxyType(
    {
        "mycospace_learn": "MycoSpace (Learning)",
        "mycospace_ctrl": "MycoSpace (No-Learning Control)",
        "cost_aware": "Cost-Aware Baseline",
    }
)


@dataclass(frozen=True, slots=True)
class ExperimentRequest:
    """Validated user configuration submitted from the Streamlit controls."""

    mode: str = "changing"
    seed: int = LEARNING_DEFAULT_SEED
    num_episodes: int = 5
    threshold_pct: Decimal = Decimal("95")
    initial_conductance: Decimal = DEFAULT_INITIAL_CONDUCTANCE
    min_conductance: Decimal = DEFAULT_MIN_CONDUCTANCE
    max_conductance: Decimal = DEFAULT_MAX_CONDUCTANCE
    learning_rate: Decimal = DEFAULT_LEARNING_RATE
    decay_rate: Decimal = DEFAULT_DECAY_RATE
    vd_reference_m4: Decimal = DEFAULT_VD_REFERENCE_M4
    distance_weight: Decimal = Decimal("0.02")
    extra_blocked_route_ids: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if self.mode not in EXPERIMENT_MODES:
            raise ValidationError(
                f"Invalid experiment mode {self.mode!r}; expected one of {EXPERIMENT_MODES}"
            )
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValidationError(f"seed must be a non-negative integer, got {self.seed!r}")
        if (
            isinstance(self.num_episodes, bool)
            or not isinstance(self.num_episodes, int)
            or not (1 <= self.num_episodes <= 25)
        ):
            raise ValidationError(
                f"num_episodes must be an integer between 1 and 25, got {self.num_episodes!r}"
            )

        pct = to_decimal(self.threshold_pct, "threshold_pct")
        if not (Decimal("50") <= pct <= Decimal("100")):
            raise ValidationError(
                f"Planning threshold (%) must be between 50 and 100, got {pct}"
            )
        dw = to_decimal(self.distance_weight, "distance_weight")
        if dw < Decimal(0):
            raise ValidationError(f"distance_weight must be >= 0, got {dw}")

        # Validate conductance and reward configs via existing backend domain models
        c_cfg = ConductanceConfig(
            initial_conductance=self.initial_conductance,
            min_conductance=self.min_conductance,
            max_conductance=self.max_conductance,
            learning_rate=self.learning_rate,
            decay_rate=self.decay_rate,
        )
        r_cfg = RewardConfig(vd_reference_m4=self.vd_reference_m4)

        object.__setattr__(self, "threshold_pct", pct)
        object.__setattr__(self, "initial_conductance", c_cfg.initial_conductance)
        object.__setattr__(self, "min_conductance", c_cfg.min_conductance)
        object.__setattr__(self, "max_conductance", c_cfg.max_conductance)
        object.__setattr__(self, "learning_rate", c_cfg.learning_rate)
        object.__setattr__(self, "decay_rate", c_cfg.decay_rate)
        object.__setattr__(self, "vd_reference_m4", r_cfg.vd_reference_m4)
        object.__setattr__(self, "distance_weight", dw)
        object.__setattr__(self, "extra_blocked_route_ids", frozenset(self.extra_blocked_route_ids))

    @property
    def threshold_fraction(self) -> Decimal:
        return (self.threshold_pct / Decimal("100")).quantize(Decimal("0.0001"))

    @property
    def conductance_config(self) -> ConductanceConfig:
        return ConductanceConfig(
            initial_conductance=self.initial_conductance,
            min_conductance=self.min_conductance,
            max_conductance=self.max_conductance,
            learning_rate=self.learning_rate,
            decay_rate=self.decay_rate,
        )

    @property
    def reward_config(self) -> RewardConfig:
        return RewardConfig(vd_reference_m4=self.vd_reference_m4)


@dataclass(frozen=True)
class ZoneOverviewRow:
    """Backend-computed current status row for one warehouse zone."""

    zone_id: str
    name: str
    storage_classes: str
    occupied_m3: Decimal
    capacity_m3: Decimal
    free_m3: Decimal
    utilization_pct: Decimal
    planning_threshold_pct: Decimal
    planning_ceiling_m3: Decimal
    headroom_to_ceiling_m3: Decimal
    status: str  # "NORMAL", "WARNING", or "OVERFLOW"


@dataclass(frozen=True)
class RouteSnapshotRow:
    """Directed route state for a selected episode showing physical vs. effective distances distinctly."""

    route_id: str
    origin_zone_id: str
    destination_zone_id: str
    is_blocked: bool
    physical_distance_m: Decimal
    conductance_before: Decimal
    conductance_after: Decimal
    conductance_delta: Decimal
    effective_distance_before_m: Decimal | None
    effective_distance_after_m: Decimal | None
    episode_usage_count: int
    episode_volume_m3: Decimal
    episode_weighted_reward: Decimal | None


@dataclass(frozen=True)
class ActionDetailRow:
    """Concrete plan action row extracted directly from backend CandidatePlan & ActionRewardRecord."""

    action_id: str
    action_type: str
    timestamp_iso: str
    event_id: str
    sku_id: str
    storage_class: str
    source_zone_id: str
    source_shelf_id: str
    destination_zone_id: str
    route_id: str
    quantity: int
    volume_m3: Decimal
    physical_route_distance_m: Decimal
    physical_volume_distance_m4: Decimal
    reward_r: Decimal | None


@dataclass(frozen=True)
class ArmComparisonRow:
    """Per-episode or aggregate KPI row comparing the three experimental arms."""

    episode_number: int
    scenario_name: str
    arm_key: str
    arm_label: str
    plan_status: str
    pressure_m3_hours: Decimal
    unresolved_overflow_m3: Decimal
    physical_distance_m: Decimal
    volume_moved_m3: Decimal
    physical_volume_distance_m4: Decimal
    handling_effort_m3: Decimal
    action_count: int
    direct_putaway_count: int
    relocation_count: int
    safety_violations: int
    runtime_ms: Decimal


@dataclass(frozen=True)
class ConductanceHistoryPoint:
    """One point on the multi-episode conductance trajectory (Episode 0 = initial C0, 1..N = post-episode)."""

    episode_step: int
    step_label: str
    route_id: str
    direction: str
    physical_distance_m: Decimal
    conductance: Decimal
    effective_distance_m: Decimal


@dataclass(frozen=True)
class ShelfRecommendationRow:
    """UI presentation row for one post-planning shelf identification result."""

    action_id: str
    action_type: str
    sku_id: str
    storage_class: str
    target_zone_id: str
    rack_id: str
    shelf_id: str
    location_path: str
    quantity: int
    required_volume_m3: Decimal | None
    required_weight_kg: Decimal | None
    remaining_shelf_volume_m3: Decimal | None
    remaining_shelf_weight_kg: Decimal | None
    status: str
    explanation: str
    is_synthetic_shelf_data: bool


@dataclass(frozen=True)
class ShelfDirectoryRow:
    """UI presentation row for one synthetic Zone -> Rack -> Shelf bay definition."""

    zone_id: str
    rack_id: str
    shelf_id: str
    level: int
    dimensions_label: str
    capacity_m3: Decimal
    opening_occupied_m3: Decimal
    opening_free_m3: Decimal
    max_weight_kg: Decimal
    opening_weight_kg: Decimal
    storage_classes: str
    data_source: str


@dataclass(frozen=True)
class ShelfIdentificationView:
    """Immutable view model for the Phase 4.5 Shelf Identification dashboard tab."""

    plan_status: PlanStatus
    overall_status: str
    identification_executed: bool
    skipped_reason: str | None
    is_synthetic_shelf_data: bool
    catalog_label: str
    verified_checks: tuple[str, ...]
    assigned_count: int
    no_suitable_shelf_count: int
    unverified_count: int
    skipped_count: int
    rows: tuple[ShelfRecommendationRow, ...]
    directory_rows: tuple[ShelfDirectoryRow, ...]


@dataclass(frozen=True)
class DashboardRunBundle:
    """Immutable bundle stored in ``st.session_state`` after an explicit Run action."""

    request: ExperimentRequest
    scenarios: tuple[EpisodeScenarioSpec, ...]
    experiment: LearningExperimentResult
    initial_zone_rows: tuple[ZoneOverviewRow, ...]
    custom_shelf_catalog: WarehouseShelfCatalog | None = None
    is_custom_mode: bool = False
    custom_warehouse_name: str | None = None
    gross_warehouse_volume_m3: Decimal | None = None
    non_storage_volume_m3: Decimal | None = None


def _with_request_overrides(
    planning_input: PlanningInput,
    *,
    threshold_fraction: Decimal,
    extra_blocked_route_ids: Iterable[str],
) -> PlanningInput:
    merged_blocked = frozenset(planning_input.blocked_route_ids) | frozenset(extra_blocked_route_ids)
    return PlanningInput(
        snapshot=planning_input.snapshot,
        events=planning_input.events,
        blocked_route_ids=merged_blocked,
        threshold_override=threshold_fraction,
        relocation_handling_weight=planning_input.relocation_handling_weight,
        putaway_handling_weight=planning_input.putaway_handling_weight,
    )


def build_zone_overview(
    seed: int = LEARNING_DEFAULT_SEED,
    threshold_pct: DecimalLike = Decimal("95"),
    *,
    snapshot: InventorySnapshot | None = None,
) -> tuple[ZoneOverviewRow, ...]:
    """Compute opening warehouse overview across all six zones directly from backend inventory."""
    pct = to_decimal(threshold_pct, "threshold_pct")
    if not (Decimal("50") <= pct <= Decimal("100")):
        raise ValidationError(f"Planning threshold (%) must be between 50 and 100, got {pct}")
    frac = pct / Decimal("100")

    snap = snapshot if snapshot is not None else build_synthetic_inventory(seed).snapshot()
    layout = snap.layout
    volumes = snap.zone_volumes()

    rows: list[ZoneOverviewRow] = []
    for zid in sorted(layout.zones):
        zone = layout.zone(zid)
        occ = ZoneOccupancy.for_zone(zone, volumes[zid])
        ceiling_m3 = (zone.capacity_m3 * frac).quantize(Decimal("0.01"))
        util_pct = (occ.utilization * Decimal("100")).quantize(Decimal("0.01"))
        headroom_ceiling = ceiling_m3 - occ.occupied_m3

        if occ.occupied_m3 > zone.capacity_m3:
            status = "OVERFLOW"
        elif occ.occupied_m3 >= ceiling_m3:
            status = "WARNING"
        else:
            status = "NORMAL"

        classes_str = ", ".join(sorted(c.value for c in zone.storage_classes))
        rows.append(
            ZoneOverviewRow(
                zone_id=zid,
                name=zone.name,
                storage_classes=classes_str,
                occupied_m3=occ.occupied_m3,
                capacity_m3=zone.capacity_m3,
                free_m3=occ.free_m3,
                utilization_pct=util_pct,
                planning_threshold_pct=pct,
                planning_ceiling_m3=ceiling_m3,
                headroom_to_ceiling_m3=headroom_ceiling,
                status=status,
            )
        )
    return tuple(rows)


def available_route_choices(seed: int = LEARNING_DEFAULT_SEED) -> tuple[tuple[str, str], ...]:
    """Return ``(route_id, human_label)`` pairs for all represented routes in the seeded layout."""
    layout = build_synthetic_inventory(seed).layout
    out: list[tuple[str, str]] = []
    for rid in sorted(layout.routes):
        r = layout.routes[rid]
        out.append((rid, f"{rid} ({r.origin_zone_id} -> {r.destination_zone_id}, {r.distance_m} m)"))
    return tuple(out)


def execute_dashboard_experiment(request: ExperimentRequest) -> DashboardRunBundle:
    """Execute a complete, deterministic experiment using the real backend engine."""
    frac = request.threshold_fraction

    if request.mode == "changing":
        raw_specs = changing_conditions_5ep_scenarios(request.seed)
        specs = tuple(
            EpisodeScenarioSpec(
                name=s.name,
                planning_input=_with_request_overrides(
                    s.planning_input,
                    threshold_fraction=frac,
                    extra_blocked_route_ids=request.extra_blocked_route_ids,
                ),
                window=s.window,
            )
            for s in raw_specs
        )
        experiment = run_scenario_sequence_experiment(
            specs,
            conductance_config=request.conductance_config,
            reward_config=request.reward_config,
            distance_weight=request.distance_weight,
        )
    else:
        raw_pi, window = adaptive_learning_48h_scenario(request.seed)
        pi = _with_request_overrides(
            raw_pi,
            threshold_fraction=frac,
            extra_blocked_route_ids=request.extra_blocked_route_ids,
        )
        experiment = run_learning_experiment(
            pi,
            num_episodes=request.num_episodes,
            window=window,
            conductance_config=request.conductance_config,
            reward_config=request.reward_config,
            distance_weight=request.distance_weight,
        )
        specs = tuple(
            EpisodeScenarioSpec(
                name=f"stationary_ep{ep}",
                planning_input=pi,
                window=window,
            )
            for ep in range(1, request.num_episodes + 1)
        )

    zone_rows = build_zone_overview(
        request.seed,
        request.threshold_pct,
        snapshot=specs[0].planning_input.snapshot,
    )
    return DashboardRunBundle(
        request=request,
        scenarios=specs,
        experiment=experiment,
        initial_zone_rows=zone_rows,
    )


def execute_custom_dashboard_experiment(
    compiled: CompiledCustomWarehouse,
    request: ExperimentRequest,
) -> DashboardRunBundle:
    """Execute a deterministic experiment on a validated user-configured custom warehouse.

    Never falls back to synthetic warehouse generators.
    """
    frac = request.threshold_fraction
    valid_blocked = frozenset(
        rid for rid in request.extra_blocked_route_ids if rid in compiled.layout.routes
    )

    overridden_specs = tuple(
        EpisodeScenarioSpec(
            name=s.name,
            planning_input=_with_request_overrides(
                s.planning_input,
                threshold_fraction=frac,
                extra_blocked_route_ids=valid_blocked,
            ),
            window=s.window,
        )
        for s in compiled.episode_scenarios
    )
    if not overridden_specs:
        raise ValidationError("Custom warehouse has no validated episode scenarios to simulate.")

    if len(overridden_specs) == 1:
        single = overridden_specs[0]
        experiment = run_learning_experiment(
            single.planning_input,
            num_episodes=request.num_episodes,
            window=single.window,
            conductance_config=request.conductance_config,
            reward_config=request.reward_config,
            distance_weight=request.distance_weight,
        )
        specs = tuple(
            EpisodeScenarioSpec(
                name=f"custom_ep{ep}",
                planning_input=single.planning_input,
                window=single.window,
            )
            for ep in range(1, request.num_episodes + 1)
        )
    else:
        specs = overridden_specs
        experiment = run_scenario_sequence_experiment(
            specs,
            conductance_config=request.conductance_config,
            reward_config=request.reward_config,
            distance_weight=request.distance_weight,
        )

    zone_rows = build_zone_overview(
        seed=0,
        threshold_pct=request.threshold_pct,
        snapshot=specs[0].planning_input.snapshot,
    )
    return DashboardRunBundle(
        request=request,
        scenarios=specs,
        experiment=experiment,
        initial_zone_rows=zone_rows,
        custom_shelf_catalog=compiled.shelf_catalog,
        is_custom_mode=True,
        custom_warehouse_name=compiled.warehouse_name,
        gross_warehouse_volume_m3=compiled.gross_volume_m3,
        non_storage_volume_m3=compiled.non_storage_volume_m3,
    )


def extract_episode_routes(
    bundle: DashboardRunBundle,
    episode_index: int,
) -> tuple[RouteSnapshotRow, ...]:
    """Build directed route inspection rows (before/after conductance, blocked status, physical vs effective distance)."""
    if not (0 <= episode_index < bundle.experiment.num_episodes):
        raise ValidationError(f"episode_index {episode_index} out of range")

    spec = bundle.scenarios[episode_index]
    ep_res = bundle.experiment.learning_episodes[episode_index]
    layout = spec.planning_input.layout
    blocked = spec.planning_input.blocked_route_ids

    snap_before = ep_res.conductance_before
    snap_after = ep_res.conductance_after
    assert snap_before is not None and snap_after is not None

    rows: list[RouteSnapshotRow] = []
    for rid in sorted(layout.routes):
        route = layout.routes[rid]
        is_blk = rid in blocked
        c_before = snap_before.conductance(rid)
        c_after = snap_after.conductance(rid)
        eff_before = None if is_blk else snap_before.effective_distance(rid)
        eff_after = None if is_blk else snap_after.effective_distance(rid)
        fb = ep_res.route_feedback.get(rid)

        rows.append(
            RouteSnapshotRow(
                route_id=rid,
                origin_zone_id=route.origin_zone_id,
                destination_zone_id=route.destination_zone_id,
                is_blocked=is_blk,
                physical_distance_m=route.distance_m,
                conductance_before=c_before,
                conductance_after=c_after,
                conductance_delta=c_after - c_before,
                effective_distance_before_m=eff_before,
                effective_distance_after_m=eff_after,
                episode_usage_count=fb.usage_count if fb is not None else 0,
                episode_volume_m3=fb.total_volume_m3 if fb is not None else Decimal(0),
                episode_weighted_reward=fb.weighted_reward if fb is not None else None,
            )
        )
    return tuple(rows)


def get_arm_episode(
    bundle: DashboardRunBundle,
    arm_key: str,
    episode_index: int,
) -> EpisodeResult:
    if arm_key not in ARM_KEYS:
        raise ValidationError(f"Unknown arm_key {arm_key!r}; expected one of {ARM_KEYS}")
    if not (0 <= episode_index < bundle.experiment.num_episodes):
        raise ValidationError(f"episode_index {episode_index} out of range")
    if arm_key == "mycospace_learn":
        return bundle.experiment.learning_episodes[episode_index]
    if arm_key == "mycospace_ctrl":
        return bundle.experiment.no_learning_episodes[episode_index]
    return bundle.experiment.cost_aware_episodes[episode_index]


def extract_decision_details(
    bundle: DashboardRunBundle,
    arm_key: str,
    episode_index: int,
) -> tuple[PlanStatus, tuple[str, ...], tuple[str, ...], tuple[ActionDetailRow, ...]]:
    """Return ``(status, plan_notes, violations, action_rows)`` for a selected arm and episode."""
    ep_res = get_arm_episode(bundle, arm_key, episode_index)
    spec = bundle.scenarios[episode_index]
    layout = spec.planning_input.layout
    plan = ep_res.evaluation.plan

    reward_by_action = {
        rec.action_id: rec.reward_r for rec in ep_res.action_rewards if rec.counterfactual_reliable
    }

    rows: list[ActionDetailRow] = []
    for dp in plan.direct_putaways:
        sku = layout.sku(dp.sku_id)
        vol = sku.volume_for(dp.quantity)
        phys_d = layout.routes[dp.route_id].distance_m
        rows.append(
            ActionDetailRow(
                action_id=dp.action_id,
                action_type="Direct Putaway",
                timestamp_iso=dp.timestamp.strftime("%Y-%m-%d %H:%M UTC"),
                event_id=dp.event_id,
                sku_id=dp.sku_id,
                storage_class=sku.storage_class.value,
                source_zone_id=dp.original_zone_id,
                source_shelf_id="—",
                destination_zone_id=dp.target_zone_id,
                route_id=dp.route_id,
                quantity=dp.quantity,
                volume_m3=vol,
                physical_route_distance_m=phys_d,
                physical_volume_distance_m4=vol * phys_d,
                reward_r=reward_by_action.get(dp.action_id),
            )
        )

    for rel in plan.relocations:
        sku = layout.sku(rel.sku_id)
        vol = sku.volume_for(rel.quantity)
        phys_d = layout.routes[rel.route_id].distance_m
        rows.append(
            ActionDetailRow(
                action_id=rel.action_id,
                action_type="Relocation",
                timestamp_iso=rel.timestamp.strftime("%Y-%m-%d %H:%M UTC"),
                event_id="—",
                sku_id=rel.sku_id,
                storage_class=sku.storage_class.value,
                source_zone_id=rel.source_zone_id,
                source_shelf_id=rel.source_shelf_id or "unshelved",
                destination_zone_id=rel.target_zone_id,
                route_id=rel.route_id,
                quantity=rel.quantity,
                volume_m3=vol,
                physical_route_distance_m=phys_d,
                physical_volume_distance_m4=vol * phys_d,
                reward_r=reward_by_action.get(rel.action_id),
            )
        )

    return plan.status, plan.notes, ep_res.evaluation.violations, tuple(rows)


def extract_comparison_rows(bundle: DashboardRunBundle) -> tuple[ArmComparisonRow, ...]:
    """Extract per-episode KPI comparison rows across all three arms."""
    rows: list[ArmComparisonRow] = []
    for i in range(bundle.experiment.num_episodes):
        scen_name = bundle.scenarios[i].name
        for arm_key in ARM_KEYS:
            ep_res = get_arm_episode(bundle, arm_key, i)
            k = ep_res.evaluation.kpis
            pressure_val = (
                ep_res.pressure.total_pressure_m3_hours
                if ep_res.pressure is not None
                else Decimal(0)
            )
            rows.append(
                ArmComparisonRow(
                    episode_number=ep_res.episode_number,
                    scenario_name=scen_name,
                    arm_key=arm_key,
                    arm_label=ARM_LABELS[arm_key],
                    plan_status=ep_res.evaluation.plan.status.value,
                    pressure_m3_hours=pressure_val,
                    unresolved_overflow_m3=k.unresolved_overflow_m3,
                    physical_distance_m=k.total_travel_distance_m,
                    volume_moved_m3=ep_res.total_moved_volume_m3,
                    physical_volume_distance_m4=k.volume_distance_m4,
                    handling_effort_m3=k.handling_effort_m3,
                    action_count=k.action_count,
                    direct_putaway_count=k.direct_putaway_count,
                    relocation_count=k.relocation_count,
                    safety_violations=k.constraint_violation_count,
                    runtime_ms=ep_res.runtime_ms,
                )
            )
    return tuple(rows)


def extract_conductance_history(
    bundle: DashboardRunBundle,
    *,
    only_changed_routes: bool = False,
) -> tuple[ConductanceHistoryPoint, ...]:
    """Extract episode-by-episode conductance series (Step 0 = initial snapshot, Steps 1..N = after each episode)."""
    learning_eps = bundle.experiment.learning_episodes
    layout = bundle.scenarios[0].planning_input.layout
    first_snap = learning_eps[0].conductance_before
    assert first_snap is not None

    route_ids = sorted(layout.routes)
    if only_changed_routes:
        c0 = bundle.experiment.conductance_config.initial_conductance
        changed = {
            rid
            for ep in learning_eps
            for snap in (ep.conductance_before, ep.conductance_after)
            if snap is not None
            for rid, val in snap.conductances.items()
            if val != c0
        }
        if changed:
            route_ids = sorted(changed)

    points: list[ConductanceHistoryPoint] = []
    for rid in route_ids:
        r = layout.routes[rid]
        direction = f"{r.origin_zone_id} -> {r.destination_zone_id}"
        points.append(
            ConductanceHistoryPoint(
                episode_step=0,
                step_label="Ep 0 (Init)",
                route_id=rid,
                direction=direction,
                physical_distance_m=r.distance_m,
                conductance=first_snap.conductance(rid),
                effective_distance_m=first_snap.effective_distance(rid),
            )
        )
        for ep in learning_eps:
            assert ep.conductance_after is not None
            points.append(
                ConductanceHistoryPoint(
                    episode_step=ep.episode_number,
                    step_label=f"Ep {ep.episode_number}",
                    route_id=rid,
                    direction=direction,
                    physical_distance_m=r.distance_m,
                    conductance=ep.conductance_after.conductance(rid),
                    effective_distance_m=ep.conductance_after.effective_distance(rid),
                )
            )
    return tuple(points)


def _format_shelf_explanation(rec: ActionShelfRecommendation) -> str:
    if rec.status is not ShelfIdentificationStatus.NO_SUITABLE_SHELF or not rec.shelf_rejections:
        return rec.reason
    code_counts: dict[str, int] = {}
    for codes in rec.shelf_rejections.values():
        for code in codes:
            code_counts[code.value] = code_counts.get(code.value, 0) + 1
    summary = ", ".join(f"{k} ({v})" for k, v in sorted(code_counts.items()))
    return f"{rec.reason} Rejected shelves: {summary}."


def extract_shelf_identification(
    bundle: DashboardRunBundle,
    arm_key: str,
    episode_index: int,
    *,
    catalog: WarehouseShelfCatalog | None = None,
) -> ShelfIdentificationView:
    """Run post-planning shelf identification on an episode's real evaluation and snapshot."""
    ep_res = get_arm_episode(bundle, arm_key, episode_index)
    spec = bundle.scenarios[episode_index]
    snapshot = spec.planning_input.snapshot
    layout = spec.planning_input.layout
    plan = ep_res.evaluation.plan

    if catalog is not None:
        shelf_catalog = catalog
    elif bundle.custom_shelf_catalog is not None:
        shelf_catalog = bundle.custom_shelf_catalog
    elif bundle.is_custom_mode:
        raise ValidationError(
            "Custom Mode bundle is missing custom_shelf_catalog; refusing synthetic fallback."
        )
    else:
        shelf_catalog = build_synthetic_shelf_catalog(snapshot, seed=bundle.request.seed)
    result = identify_shelves_for_evaluation(
        ep_res.evaluation,
        layout,
        shelf_catalog,
        snapshot=snapshot,
    )

    rows: list[ShelfRecommendationRow] = []
    skipped_count = 0

    if not result.identification_executed:
        # Expose any non-executed actions on rejected/infeasible plans explicitly as SKIPPED_NON_FEASIBLE
        raw_actions = [*plan.relocations, *plan.direct_putaways]
        skipped_count = len(raw_actions)
        for act in raw_actions:
            is_dp = hasattr(act, "event_id")
            sku_class = (
                layout.sku(act.sku_id).storage_class.value
                if act.sku_id in layout.skus
                else "unknown"
            )
            vol = (
                layout.sku(act.sku_id).volume_for(act.quantity)
                if act.sku_id in layout.skus
                else None
            )
            rows.append(
                ShelfRecommendationRow(
                    action_id=act.action_id,
                    action_type="Direct Putaway" if is_dp else "Relocation",
                    sku_id=act.sku_id,
                    storage_class=sku_class,
                    target_zone_id=act.target_zone_id,
                    rack_id="—",
                    shelf_id="—",
                    location_path=f"Zone {act.target_zone_id} → — → —",
                    quantity=act.quantity,
                    required_volume_m3=vol,
                    required_weight_kg=None,
                    remaining_shelf_volume_m3=None,
                    remaining_shelf_weight_kg=None,
                    status=ShelfIdentificationStatus.SKIPPED_NON_FEASIBLE.value,
                    explanation=result.skipped_reason
                    or "Parent plan is not feasible; shelf identification skipped.",
                    is_synthetic_shelf_data=result.is_synthetic_shelf_data,
                )
            )
        overall_status = ShelfIdentificationStatus.SKIPPED_NON_FEASIBLE.value
    else:
        for rec in result.recommendations:
            act_label = "Direct Putaway" if rec.action_type == "direct_putaway" else "Relocation"
            sku_class = (
                layout.sku(rec.sku_id).storage_class.value
                if rec.sku_id in layout.skus
                else "unknown"
            )
            rack_str = rec.rack_id or "—"
            shelf_str = rec.shelf_id or "—"
            loc_path = f"Zone {rec.target_zone_id} → {rack_str} → {shelf_str}"
            alloc = rec.allocation
            if rec.status is ShelfIdentificationStatus.SKIPPED_NON_FEASIBLE:
                skipped_count += 1
            rows.append(
                ShelfRecommendationRow(
                    action_id=rec.action_id,
                    action_type=act_label,
                    sku_id=rec.sku_id,
                    storage_class=sku_class,
                    target_zone_id=rec.target_zone_id,
                    rack_id=rack_str,
                    shelf_id=shelf_str,
                    location_path=loc_path,
                    quantity=rec.quantity,
                    required_volume_m3=rec.required_volume_m3,
                    required_weight_kg=rec.required_weight_kg,
                    remaining_shelf_volume_m3=(
                        alloc.remaining_shelf_volume_m3 if alloc is not None else None
                    ),
                    remaining_shelf_weight_kg=(
                        alloc.remaining_shelf_weight_kg if alloc is not None else None
                    ),
                    status=rec.status.value,
                    explanation=_format_shelf_explanation(rec),
                    is_synthetic_shelf_data=rec.is_synthetic_shelf_data,
                )
            )

        if result.unverified_count > 0:
            overall_status = ShelfIdentificationStatus.UNVERIFIED.value
        elif result.no_suitable_shelf_count > 0:
            overall_status = ShelfIdentificationStatus.NO_SUITABLE_SHELF.value
        elif result.assigned_count > 0:
            overall_status = ShelfIdentificationStatus.ASSIGNED.value
        else:
            overall_status = ShelfIdentificationStatus.SKIPPED_NON_FEASIBLE.value

    # Include shelf-tagged opening snapshot stock when reporting opening shelf occupancy
    snap_vol_by_shelf: dict[str, Decimal] = {}
    snap_wt_by_shelf: dict[str, Decimal] = {}
    for skey, qty in snapshot.quantities.items():
        if qty <= 0 or skey.shelf_id is None:
            continue
        if skey.sku_id in layout.skus:
            snap_vol_by_shelf[skey.shelf_id] = snap_vol_by_shelf.get(
                skey.shelf_id, Decimal("0")
            ) + layout.sku(skey.sku_id).volume_for(qty)
        sp = shelf_catalog.item_specs.get(skey.sku_id)
        if sp is not None and sp.unit_weight_kg is not None:
            snap_wt_by_shelf[skey.shelf_id] = (
                snap_wt_by_shelf.get(skey.shelf_id, Decimal("0")) + sp.unit_weight_kg * qty
            )

    directory_rows: list[ShelfDirectoryRow] = []
    for zid in sorted(shelf_catalog.racks_by_zone):
        for shelf in shelf_catalog.shelves_in_zone(zid):
            d = shelf.dimensions_m
            classes_str = ", ".join(sorted(c.value for c in shelf.allowed_storage_classes))
            open_occ_vol = shelf.occupied_volume_m3 + snap_vol_by_shelf.get(
                shelf.shelf_id, Decimal("0")
            )
            open_free_vol = max(Decimal("0"), shelf.capacity_m3 - open_occ_vol)
            open_occ_wt = shelf.occupied_weight_kg + snap_wt_by_shelf.get(
                shelf.shelf_id, Decimal("0")
            )
            directory_rows.append(
                ShelfDirectoryRow(
                    zone_id=shelf.zone_id,
                    rack_id=shelf.rack_id,
                    shelf_id=shelf.shelf_id,
                    level=shelf.level,
                    dimensions_label=f"{d.length_m:.2f} × {d.width_m:.2f} × {d.height_m:.2f}",
                    capacity_m3=shelf.capacity_m3,
                    opening_occupied_m3=open_occ_vol,
                    opening_free_m3=open_free_vol,
                    max_weight_kg=shelf.max_weight_kg,
                    opening_weight_kg=open_occ_wt,
                    storage_classes=classes_str,
                    data_source="SYNTHETIC" if shelf.is_synthetic else "CONFIGURED",
                )
            )

    return ShelfIdentificationView(
        plan_status=result.plan_status,
        overall_status=overall_status,
        identification_executed=result.identification_executed,
        skipped_reason=result.skipped_reason,
        is_synthetic_shelf_data=result.is_synthetic_shelf_data,
        catalog_label=result.catalog_label,
        verified_checks=result.verified_checks,
        assigned_count=result.assigned_count,
        no_suitable_shelf_count=result.no_suitable_shelf_count,
        unverified_count=result.unverified_count,
        skipped_count=skipped_count,
        rows=tuple(rows),
        directory_rows=tuple(directory_rows),
    )
