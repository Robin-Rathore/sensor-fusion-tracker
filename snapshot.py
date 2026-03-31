#!/usr/bin/env python3
"""Save a few frames as images so you can see what the tracker does."""

import matplotlib
matplotlib.use('Agg')

from config import DT
from simulator import Simulation
from tracker import MultiTracker
from fusion import SensorFusionEngine
from metrics import PerformanceMetrics
from viz import LiveDisplay


def save_snapshots():
    sim = Simulation(seed=42)
    tracker = MultiTracker()
    engine = SensorFusionEngine(tracker)
    metrics = PerformanceMetrics()
    display = LiveDisplay()

    capture_times = [5.0, 15.0, 25.0, 45.0]
    captured = set()

    num_steps = int(50.0 / DT)
    for i in range(num_steps):
        frame = sim.step()
        tracks = engine.process(frame)
        metrics.evaluate(tracks, frame["ground_truth"])

        for ct in capture_times:
            if ct not in captured and frame["time"] >= ct:
                display.draw_frame(frame, tracks, engine)
                fname = f"frame_t{int(ct)}s.png"
                display.fig.savefig(fname, dpi=150, bbox_inches='tight',
                                    facecolor='#111111')
                print(f"Saved {fname} — {len(tracks)} confirmed tracks")
                captured.add(ct)

    s = metrics.summary()
    print(f"\nDetection rate: {s['detection_rate']:.1%}")
    print(f"Mean position error: {s['mean_position_error']:.1f} m")


if __name__ == "__main__":
    save_snapshots()
