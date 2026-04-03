#!/usr/bin/env python3
"""
Runs all filter types against all scenarios and produces a comparison table.
"""

import time
import numpy as np
from config import DT, SIM_DURATION
from scenarios import ScenarioBuilder
from tracker import MultiTracker
from fusion import SensorFusionEngine
from metrics import PerformanceMetrics


SCENARIOS = {
    "normal": ScenarioBuilder.normal,
    "crossing": ScenarioBuilder.crossing_targets,
    "heavy_clutter": ScenarioBuilder.heavy_clutter,
    "non_gaussian": ScenarioBuilder.non_gaussian,
    "degraded": ScenarioBuilder.degraded_sensors,
    "stress_test": ScenarioBuilder.stress_test,
    "dropout": ScenarioBuilder.sensor_dropout,
}

FILTERS = ["ekf", "ukf", "pf", "robust_ekf"]


def run_single(scenario_fn, filter_type, budget_ms=None, seed=42):
    scenario = scenario_fn(seed=seed)
    MultiTracker.reset_track_ids()
    tracker = MultiTracker(filter_type=filter_type)
    engine = SensorFusionEngine(tracker)
    if budget_ms:
        engine.set_budget(budget_ms)
    metrics = PerformanceMetrics()

    num_steps = int(SIM_DURATION / DT)
    t0 = time.perf_counter()

    for _ in range(num_steps):
        frame = scenario.step()
        tracks = engine.process(frame)
        metrics.evaluate(tracks, frame["ground_truth"])

    wall_time = time.perf_counter() - t0
    summary = metrics.summary()
    timing = engine.timing_summary()

    return {
        "filter": filter_type,
        "scenario": scenario.name,
        "detection_rate": summary.get("detection_rate", 0),
        "avg_fp": summary.get("avg_false_positives_per_frame", 0),
        "mean_error": summary.get("mean_position_error"),
        "median_error": summary.get("median_position_error"),
        "wall_time_s": wall_time,
        "mean_frame_ms": timing.get("mean_ms", 0),
        "p95_frame_ms": timing.get("p95_ms", 0),
        "budget_violations": timing.get("budget_violations", 0),
    }


def run_full_benchmark(budget_ms=None):
    results = []

    for scenario_name, scenario_fn in SCENARIOS.items():
        for filter_type in FILTERS:
            print(f"  Running {filter_type:12s} on {scenario_name:15s} ... ", end="", flush=True)
            try:
                r = run_single(scenario_fn, filter_type, budget_ms=budget_ms)
                results.append(r)
                dr = r["detection_rate"]
                me = r["mean_error"]
                me_str = f"{me:.1f}m" if me else "n/a"
                print(f"det={dr:.1%}  err={me_str}  t={r['wall_time_s']:.2f}s")
            except Exception as e:
                print(f"FAILED: {e}")
                results.append({
                    "filter": filter_type, "scenario": scenario_name,
                    "detection_rate": 0, "avg_fp": 0, "mean_error": None,
                    "median_error": None, "wall_time_s": 0,
                    "mean_frame_ms": 0, "p95_frame_ms": 0, "budget_violations": 0,
                })

    return results


def print_table(results):
    print("\n" + "=" * 100)
    print(f"{'Scenario':<16} {'Filter':<12} {'Det.Rate':>8} {'AvgFP':>6} {'MeanErr':>8} "
          f"{'MedErr':>8} {'Avg ms':>7} {'P95 ms':>7} {'Wall(s)':>7}")
    print("-" * 100)

    current_scenario = None
    for r in results:
        if r["scenario"] != current_scenario:
            if current_scenario is not None:
                print("-" * 100)
            current_scenario = r["scenario"]

        me = f"{r['mean_error']:.1f}" if r['mean_error'] else "n/a"
        mde = f"{r['median_error']:.1f}" if r['median_error'] else "n/a"
        print(f"{r['scenario']:<16} {r['filter']:<12} {r['detection_rate']:>7.1%} "
              f"{r['avg_fp']:>6.2f} {me:>8} {mde:>8} "
              f"{r['mean_frame_ms']:>7.2f} {r['p95_frame_ms']:>7.2f} {r['wall_time_s']:>7.2f}")

    print("=" * 100)


def print_budget_report(results, budget_ms):
    print(f"\n--- Compute Budget Report (budget = {budget_ms} ms/frame) ---")
    for r in results:
        if r["budget_violations"] > 0:
            print(f"  {r['filter']:<12} {r['scenario']:<16} "
                  f"violations={r['budget_violations']}  p95={r['p95_frame_ms']:.2f}ms")

    compliant = [r for r in results if r["budget_violations"] == 0]
    if compliant:
        print(f"\n  Fully compliant: {len(compliant)}/{len(results)} runs")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=float, default=None,
                        help="Compute budget in ms per frame")
    parser.add_argument("--scenario", type=str, default=None,
                        choices=list(SCENARIOS.keys()),
                        help="Run only this scenario")
    parser.add_argument("--filter", type=str, default=None,
                        choices=FILTERS,
                        help="Run only this filter")
    args = parser.parse_args()

    if args.scenario:
        SCENARIOS_TO_RUN = {args.scenario: SCENARIOS[args.scenario]}
    else:
        SCENARIOS_TO_RUN = SCENARIOS

    if args.filter:
        filters_to_run = [args.filter]
    else:
        filters_to_run = FILTERS

    old_scenarios = SCENARIOS.copy()
    old_filters = FILTERS.copy()

    results = []
    print("Running benchmark...\n")
    for sname, sfn in SCENARIOS_TO_RUN.items():
        for ft in filters_to_run:
            print(f"  Running {ft:12s} on {sname:15s} ... ", end="", flush=True)
            try:
                r = run_single(sfn, ft, budget_ms=args.budget)
                results.append(r)
                dr = r["detection_rate"]
                me = r["mean_error"]
                me_str = f"{me:.1f}m" if me else "n/a"
                print(f"det={dr:.1%}  err={me_str}  t={r['wall_time_s']:.2f}s")
            except Exception as e:
                print(f"FAILED: {e}")

    print_table(results)

    if args.budget:
        print_budget_report(results, args.budget)
