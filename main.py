#!/usr/bin/env python3
"""
Multi-sensor fusion tracker: fuses simulated radar and camera
detections to track and classify multiple moving targets in real time.
"""

import argparse
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from config import DT, SIM_DURATION
from simulator import Simulation
from tracker import MultiTracker
from fusion import SensorFusionEngine
from metrics import PerformanceMetrics
from viz import LiveDisplay


def run_live(seed=42):
    sim = Simulation(seed=seed)
    tracker = MultiTracker()
    engine = SensorFusionEngine(tracker)
    display = LiveDisplay()
    metrics = PerformanceMetrics()

    def update(frame_num):
        frame = sim.step()
        tracks = engine.process(frame)
        metrics.evaluate(tracks, frame["ground_truth"])
        display.draw_frame(frame, tracks, engine)

    num_frames = int(SIM_DURATION / DT)
    anim = FuncAnimation(display.fig, update, frames=num_frames,
                         interval=30, repeat=False)
    plt.tight_layout()
    plt.show()

    print_summary(metrics)


def run_headless(seed=42):
    sim = Simulation(seed=seed)
    tracker = MultiTracker()
    engine = SensorFusionEngine(tracker)
    metrics = PerformanceMetrics()

    num_steps = int(SIM_DURATION / DT)
    for i in range(num_steps):
        frame = sim.step()
        tracks = engine.process(frame)
        metrics.evaluate(tracks, frame["ground_truth"])

        if (i + 1) % 100 == 0:
            confirmed = len(tracks)
            all_tracks = len(tracker.tracks)
            print(f"[t={frame['time']:6.1f}s]  confirmed={confirmed}  total={all_tracks}")

    print_summary(metrics)
    return metrics.summary()


def run_sensor_dropout_test(seed=42):
    print("\n--- Sensor Dropout Scenario ---")
    print("Radar goes offline at t=20s, comes back at t=35s\n")

    sim = Simulation(seed=seed)
    tracker = MultiTracker()
    engine = SensorFusionEngine(tracker)
    metrics = PerformanceMetrics()

    num_steps = int(SIM_DURATION / DT)
    for i in range(num_steps):
        frame = sim.step()

        if 20.0 <= frame["time"] <= 35.0:
            frame["radar"] = None

        tracks = engine.process(frame)
        metrics.evaluate(tracks, frame["ground_truth"])

        health = engine.sensor_health(frame["time"])
        if (i + 1) % 50 == 0:
            radar_st = health.get("radar", "?")
            camera_st = health.get("camera", "?")
            print(f"[t={frame['time']:6.1f}s]  tracks={len(tracks)}  "
                  f"radar={radar_st}  camera={camera_st}")

    print_summary(metrics)


def print_summary(metrics):
    s = metrics.summary()
    if not s:
        return
    print("\n" + "=" * 45)
    print("PERFORMANCE SUMMARY")
    print("=" * 45)
    print(f"  Frames processed:     {s['total_frames']}")
    print(f"  Detection rate:       {s['detection_rate']:.1%}")
    print(f"  Avg FP/frame:         {s['avg_false_positives_per_frame']:.2f}")
    if s['mean_position_error'] is not None:
        print(f"  Mean position error:  {s['mean_position_error']:.2f} m")
        print(f"  Median pos error:     {s['median_position_error']:.2f} m")
    print("=" * 45)


def main():
    parser = argparse.ArgumentParser(description="Multi-Sensor Fusion Tracker")
    parser.add_argument("--mode", choices=["live", "headless", "dropout"],
                        default="live", help="Run mode")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mode == "live":
        run_live(args.seed)
    elif args.mode == "headless":
        run_headless(args.seed)
    elif args.mode == "dropout":
        run_sensor_dropout_test(args.seed)


if __name__ == "__main__":
    main()
