#!/usr/bin/env python3
"""Generate comparison snapshots across scenarios and filters."""

import matplotlib
matplotlib.use('Agg')

from config import DT
from scenarios import ScenarioBuilder
from tracker import MultiTracker
from fusion import SensorFusionEngine
from metrics import PerformanceMetrics
from viz import LiveDisplay


def capture(scenario_fn, filter_type, label, capture_at=20.0, seed=42):
    scenario = scenario_fn(seed=seed)
    MultiTracker.reset_track_ids()
    tracker = MultiTracker(filter_type=filter_type)
    engine = SensorFusionEngine(tracker)
    metrics = PerformanceMetrics()
    display = LiveDisplay()

    display.fig.suptitle(
        f"{label}  |  {filter_type.upper()}",
        fontsize=14, fontweight='bold'
    )

    num_steps = int((capture_at + 0.05) / DT)
    for i in range(num_steps):
        frame = scenario.step()
        tracks = engine.process(frame)
        metrics.evaluate(tracks, frame["ground_truth"])

    display.draw_frame(frame, tracks, engine)
    fname = f"snapshot_{label.lower().replace(' ', '_')}_{filter_type}.png"
    display.fig.savefig(fname, dpi=150, bbox_inches='tight', facecolor='#111111')
    import matplotlib.pyplot as plt
    plt.close(display.fig)

    s = metrics.summary()
    print(f"[{fname}]  det={s['detection_rate']:.1%}  "
          f"err={s['mean_position_error']:.1f}m  tracks={len(tracks)}")


if __name__ == "__main__":
    runs = [
        (ScenarioBuilder.crossing_targets, "ekf", "Crossing Targets", 15.0),
        (ScenarioBuilder.crossing_targets, "ukf", "Crossing Targets", 15.0),
        (ScenarioBuilder.stress_test, "robust_ekf", "Stress Test", 20.0),
        (ScenarioBuilder.non_gaussian, "robust_ekf", "Non-Gaussian", 20.0),
        (ScenarioBuilder.heavy_clutter, "ekf", "Heavy Clutter", 20.0),
    ]

    for scenario_fn, ft, label, t in runs:
        capture(scenario_fn, ft, label, capture_at=t)
