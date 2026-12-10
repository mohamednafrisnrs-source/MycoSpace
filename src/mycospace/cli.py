"""Command-line demonstration: ``python -m mycospace [acceptance|synthetic|baselines|experiment]``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from decimal import Decimal

from .inventory import Inventory
from .learning import (
    LearningExperimentResult,
    RewardConfig,
    run_learning_experiment,
    run_scenario_sequence_experiment,
)
from .models import InventoryEvent
from .network import ConductanceConfig
from .planning import PlanEvaluation, PlanningInput
from .scenarios import (
    LEARNING_DEFAULT_SEED,
    acceptance_scenario,
    adaptive_learning_48h_scenario,
    changing_conditions_5ep_scenarios,
    inbound_surge_scenario,
    normal_baseline_scenario,
)
from .simulation import ProjectionResult, project
from .strategies import compare_strategies
from .synthetic import DEFAULT_SEED, build_synthetic_inventory, generate_synthetic_events


def _print_current(inventory: Inventory, title: str) -> None:
    print(f"== {title} ==")
    for occ in inventory.occupancy_report():
        print(
            f"  Zone {occ.zone_id}: {occ.occupied_m3} / {occ.capacity_m3} m³ "
            f"({occ.utilization:.2%}), free {occ.free_m3} m³"
        )


def _print_projection(result: ProjectionResult, show_events: bool) -> None:
    if show_events:
        print(f"== Proposed events (chronological, {len(result.events)}) ==")
        for e in result.events:
            print(
                f"  {e.timestamp.isoformat()}  {e.event_id:<9} {e.event_type.value:<8} "
                f"{e.quantity:>5} x {e.sku_id:<8} zone {e.zone_id}"
            )
    print("== Projection by zone ==")
    for p in result.zones.values():
        peak = p.peak
        peak_at = f"after {peak.event_id}" if peak.event_id else "at start"
        flags = []
        if p.overflow_detected:
            flags.append(f"OVERFLOW (peak over by {p.peak_overflow_m3} m³)")
        if p.peak_exceeds_final:
            flags.append("peak above final")
        print(
            f"  Zone {p.zone_id}: start {p.initial_m3} -> final {p.final_m3} m³ "
            f"| peak {p.peak_m3} m³ {peak_at} | capacity {p.capacity_m3} m³"
            + (f"  [{'; '.join(flags)}]" if flags else "")
        )
    print("== Capacity alerts ==")
    if not result.alerts:
        print("  none")
    for alert in result.alerts:
        print(f"  {alert.describe()}")


def _run(inventory: Inventory, events: list[InventoryEvent], show_events: bool) -> int:
    _print_current(inventory, "Actual inventory (source of truth)")
    before = inventory.records()
    result = project(inventory, events)
    _print_projection(result, show_events)
    unchanged = inventory.records() == before and not inventory.applied_event_ids
    print(f"== Actual inventory unchanged by forecast: {unchanged} ==")
    return 0


def _print_baseline_comparison(title: str, planning_input: PlanningInput, evaluations: Sequence[PlanEvaluation]) -> None:
    print(f"== {title} (events={len(planning_input.events)}) ==")
    header = (
        f"  {'Strategy':<12} {'Status':<11} {'Actions':>7} {'DP/Rel':>7} "
        f"{'Effort(m³)':>11} {'Dist(m)':>9} {'VolDist':>11} {'Overflow(m³)':>13} {'Violations':>10}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for ev in evaluations:
        k = ev.kpis
        dp_rel = f"{k.direct_putaway_count}/{k.relocation_count}"
        print(
            f"  {ev.plan.strategy_name:<12} {ev.plan.status.value:<11} {k.action_count:>7} {dp_rel:>7} "
            f"{k.handling_effort_m3:>11.2f} {k.total_travel_distance_m:>9.1f} "
            f"{k.volume_distance_m4:>11.1f} {k.unresolved_overflow_m3:>13.2f} "
            f"{k.constraint_violation_count:>10}"
        )


def _run_baselines(scenario_choice: str, seed: int) -> int:
    runs: list[tuple[str, PlanningInput]] = []
    if scenario_choice in ("normal", "both"):
        runs.append((f"Normal scenario (seed={seed})", normal_baseline_scenario(seed)))
    if scenario_choice in ("surge", "both"):
        runs.append((f"Inbound-surge scenario (seed={seed})", inbound_surge_scenario(seed)))

    for label, p_input in runs:
        evals = compare_strategies(p_input)
        _print_baseline_comparison(label, p_input, evals)
    return 0


def _print_experiment(result: LearningExperimentResult, seed: int, mode: str = "stationary") -> None:
    print(
        f"== MycoSpace 48h Controlled Learning Experiment "
        f"(mode={mode}, seed={seed}, episodes={result.num_episodes}, window={result.window.duration_hours:.1f}h, "
        f"VD_ref={result.reward_config.vd_reference_m4}) =="
    )
    header = (
        f"  {'Ep':>2}  {'Scenario':<23} {'Arm':<15} {'Status':<10} {'Act':>3} "
        f"{'Vol(m³)':>8} {'Effort':>8} {'PhysDist':>8} {'PhysVD':>9} "
        f"{'Pressure(m³·h)':>14} {'Ovf':>6} {'Viol':>4} {'Time(ms)':>8}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for i in range(result.num_episodes):
        arms = (
            ("mycospace_learn", result.learning_episodes[i]),
            ("mycospace_ctrl", result.no_learning_episodes[i]),
            ("cost_aware", result.cost_aware_episodes[i]),
        )
        for arm_label, ep_res in arms:
            k = ep_res.evaluation.kpis
            p_str = (
                f"{ep_res.pressure.total_pressure_m3_hours:.2f}"
                if ep_res.pressure is not None
                else "n/a"
            )
            scen_label = (ep_res.scenario_name or f"episode_{ep_res.episode_number}")[:23]
            print(
                f"  {ep_res.episode_number:>2}  {scen_label:<23} {arm_label:<15} "
                f"{ep_res.evaluation.plan.status.value:<10} {k.action_count:>3} "
                f"{ep_res.total_moved_volume_m3:>8.2f} {k.handling_effort_m3:>8.2f} "
                f"{k.total_travel_distance_m:>8.1f} {k.volume_distance_m4:>9.1f} {p_str:>14} "
                f"{k.unresolved_overflow_m3:>6.2f} {k.constraint_violation_count:>4} "
                f"{ep_res.runtime_ms:>8.3f}"
            )
    print("== Per-episode conductance trajectory (learning arm, active routes) ==")
    c0 = result.conductance_config.initial_conductance
    tracked_routes = sorted(
        {
            rid
            for ep in result.learning_episodes
            for snap in (ep.conductance_before, ep.conductance_after)
            if snap is not None
            for rid, val in snap.conductances.items()
            if val != c0
        }
    )
    if not tracked_routes:
        print(f"  all routes remained at C0={c0}")
    else:
        for ep in result.learning_episodes:
            assert ep.conductance_before is not None and ep.conductance_after is not None
            pairs = ", ".join(
                f"{rid}: {ep.conductance_before.conductance(rid):.4f}->{ep.conductance_after.conductance(rid):.4f}"
                for rid in tracked_routes
            )
            print(f"  Ep {ep.episode_number:>2} ({ep.scenario_name}): {pairs}")
    print("== Final learned route conductances (non-baseline) ==")
    changed = [
        (rid, c)
        for rid, c in result.final_network_snapshot.conductances.items()
        if c != c0
    ]
    if not changed:
        print(f"  all routes remained at C0={c0}")
    else:
        for rid, c in changed:
            phys = result.final_network_snapshot.physical_distance(rid)
            eff = result.final_network_snapshot.effective_distance(rid)
            print(f"  {rid:<8} C={c:.4f} (physical={phys} m, effective={eff:.2f} m)")


def _run_experiment(episodes: int, seed: int, vd_reference: str, mode: str) -> int:
    reward_cfg = RewardConfig(vd_reference_m4=Decimal(vd_reference))
    if mode == "changing":
        specs = changing_conditions_5ep_scenarios(seed)
        result = run_scenario_sequence_experiment(
            specs,
            conductance_config=ConductanceConfig(),
            reward_config=reward_cfg,
        )
        _print_experiment(result, seed, mode="changing")
        return 0

    p_input, window = adaptive_learning_48h_scenario(seed)
    result = run_learning_experiment(
        p_input,
        num_episodes=episodes,
        window=window,
        conductance_config=ConductanceConfig(),
        reward_config=reward_cfg,
    )
    _print_experiment(result, seed, mode="stationary")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mycospace", description=__doc__)
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("acceptance", help="Run the Phase 1 acceptance scenario (default)")
    syn = sub.add_parser("synthetic", help="Project events on the six-zone synthetic warehouse")
    syn.add_argument("--seed", type=int, default=DEFAULT_SEED)
    syn.add_argument("--events", type=int, default=30)
    syn.add_argument("--quiet", action="store_true", help="Do not list individual events")

    bas = sub.add_parser("baselines", help="Compare Phase 2 conventional optimization baselines")
    bas.add_argument(
        "--scenario",
        choices=("normal", "surge", "both"),
        default="both",
        help="Benchmark scenario to evaluate (default: both)",
    )
    bas.add_argument("--seed", type=int, default=DEFAULT_SEED)

    exp = sub.add_parser(
        "experiment",
        help="Run Phase 3 multi-episode 48h adaptive learning experiment vs controls",
    )
    exp.add_argument(
        "--mode",
        choices=("stationary", "changing"),
        default="stationary",
        help="Experiment regime: 'stationary' repeats one 48h surge; 'changing' runs the 5-episode changing-conditions sequence",
    )
    exp.add_argument("--episodes", type=int, default=5, help="Number of 48h episodes for stationary mode (default: 5)")
    exp.add_argument("--seed", type=int, default=LEARNING_DEFAULT_SEED)
    exp.add_argument(
        "--vd-reference",
        type=str,
        default="25000",
        help="Positive physical volume-distance reference scale VD_reference in m³·m (default: 25000)",
    )

    args = parser.parse_args(argv)

    if args.command == "synthetic":
        inventory = build_synthetic_inventory(args.seed)
        events = generate_synthetic_events(inventory, args.events, args.seed)
        print(f"Synthetic warehouse, seed={args.seed}, events={args.events}")
        return _run(inventory, events, show_events=not args.quiet)

    if args.command == "baselines":
        return _run_baselines(args.scenario, args.seed)

    if args.command == "experiment":
        return _run_experiment(args.episodes, args.seed, args.vd_reference, args.mode)

    inventory, events = acceptance_scenario()
    print("Phase 1 acceptance scenario")
    return _run(inventory, events, show_events=True)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
