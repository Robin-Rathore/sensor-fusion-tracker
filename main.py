#!/usr/bin/env python3
"""
Multi-sensor fusion tracker: fuses simulated radar and camera
detections to track and classify multiple moving targets in real time.

Supports EKF, UKF, Particle Filter, and Robust EKF.
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from config import DT, SIM_DURATION
from scenarios import ScenarioBuilder
from tracker import MultiTracker
from fusion import SensorFusionEngine
from metrics import PerformanceMetrics
from viz import LiveDisplay


SCENARIO_MAP = {
    "normal": ScenarioBuilder.normal,
    "crossing": ScenarioBuilder.crossing_targets,
    "heavy_clutter": ScenarioBuilder.heavy_clutter,
    "non_gaussian": ScenarioBuilder.non_gaussian,
    "degraded": ScenarioBuilder.degraded_sensors,
    "stress_test": ScenarioBuilder.stress_test,
    "dropout": ScenarioBuilder.sensor_dropout,
}


def run_live(scenario_name, filter_type, seed=42):
    scenario_fn = SCENARIO_MAP[scenario_name]
    scenario = scenario_fn(seed=seed)
    MultiTracker.reset_track_ids()
    tracker = MultiTracker(filter_type=filter_type)
    engine = SensorFusionEngine(tracker)
    display = LiveDisplay()
    metrics = PerformanceMetrics()

    display.fig.suptitle(
        f"Multi-Sensor Fusion Tracker  |  {filter_type.upper()}  |  {scenario_name}",
        fontsize=14, fontweight='bold'
    )

    def update(frame_num):
        frame = scenario.step()
        tracks = engine.process(frame)
        metrics.evaluate(tracks, frame["ground_truth"])
        display.draw_frame(frame, tracks, engine)

    num_frames = int(SIM_DURATION / DT)
    anim = FuncAnimation(display.fig, update, frames=num_frames,
                         interval=30, repeat=False)
    plt.tight_layout()
    plt.show()
    print_summary(metrics, engine)


def run_headless(scenario_name, filter_type, seed=42, budget_ms=None):
    scenario_fn = SCENARIO_MAP[scenario_name]
    scenario = scenario_fn(seed=seed)
    MultiTracker.reset_track_ids()
    tracker = MultiTracker(filter_type=filter_type)
    engine = SensorFusionEngine(tracker)
    if budget_ms:
        engine.set_budget(budget_ms)
    metrics = PerformanceMetrics()

    print(f"\n--- {scenario_name} | {filter_type.upper()} ---")
    if budget_ms:
        print(f"Compute budget: {budget_ms} ms/frame\n")

    num_steps = int(SIM_DURATION / DT)
    for i in range(num_steps):
        frame = scenario.step()
        tracks = engine.process(frame)
        metrics.evaluate(tracks, frame["ground_truth"])

        if (i + 1) % 100 == 0:
            confirmed = len(tracks)
            all_tracks = len(tracker.tracks)
            health = engine.sensor_health(frame["time"])
            r_st = health.get("radar", "?")
            c_st = health.get("camera", "?")
            print(f"[t={frame['time']:6.1f}s]  confirmed={confirmed}  "
                  f"total={all_tracks}  radar={r_st}  camera={c_st}")

    print_summary(metrics, engine)
    return metrics.summary()


def print_summary(metrics, engine=None):
    s = metrics.summary()
    if not s:
        return
    print("\n" + "=" * 50)
    print("PERFORMANCE SUMMARY")
    print("=" * 50)
    print(f"  Frames processed:     {s['total_frames']}")
    print(f"  Detection rate:       {s['detection_rate']:.1%}")
    print(f"  Avg FP/frame:         {s['avg_false_positives_per_frame']:.2f}")
    if s['mean_position_error'] is not None:
        print(f"  Mean position error:  {s['mean_position_error']:.2f} m")
        print(f"  Median pos error:     {s['median_position_error']:.2f} m")

    if engine:
        t = engine.timing_summary()
        if t:
            print(f"\n  Avg frame time:       {t['mean_ms']:.3f} ms")
            print(f"  P95 frame time:       {t['p95_ms']:.3f} ms")
            print(f"  P99 frame time:       {t['p99_ms']:.3f} ms")
            print(f"  Max frame time:       {t['max_ms']:.3f} ms")
            if t.get("budget_ms"):
                print(f"  Budget violations:    {t['budget_violations']}")

    print("=" * 50)


def main():
    parser = argparse.ArgumentParser(
        description="Multi-Sensor Fusion Tracker",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--mode", choices=["live", "headless", "benchmark"],
                        default="live",
                        help="live: animated viz\nheadless: text output\nbenchmark: run all combos")
    parser.add_argument("--scenario", choices=list(SCENARIO_MAP.keys()),
                        default="normal",
                        help="Scenario to run")
    parser.add_argument("--filter", choices=["ekf", "ukf", "pf", "robust_ekf"],
                        default="ekf",
                        help="Filter type")
    parser.add_argument("--budget", type=float, default=None,
                        help="Compute budget in ms per frame")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mode == "benchmark":
        from benchmark import run_full_benchmark, print_table, print_budget_report
        results = run_full_benchmark(budget_ms=args.budget)
        print_table(results)
        if args.budget:
            print_budget_report(results, args.budget)
    elif args.mode == "live":
        run_live(args.scenario, args.filter, args.seed)
    elif args.mode == "headless":
        run_headless(args.scenario, args.filter, args.seed, budget_ms=args.budget)


if __name__ == "__main__":
    main()
