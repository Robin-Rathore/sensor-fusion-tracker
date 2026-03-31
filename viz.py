import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.animation import FuncAnimation
from config import WORLD_BOUNDS, RADAR_MAX_RANGE, CAMERA_MAX_RANGE


CLASS_COLORS = {
    "aircraft": "#e74c3c",
    "drone": "#3498db",
    "bird": "#2ecc71",
    "helicopter": "#f39c12",
    "unknown": "#95a5a6",
}


def covariance_ellipse(cov, pos, n_std=2.0):
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 1e-6)
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    w, h = 2 * n_std * np.sqrt(vals)
    return Ellipse(xy=pos, width=w, height=h, angle=angle,
                   fill=False, linewidth=1.2, edgecolor='yellow', alpha=0.7)


class LiveDisplay:
    def __init__(self):
        plt.style.use('dark_background')
        self.fig, self.axes = plt.subplots(1, 2, figsize=(16, 8),
                                           gridspec_kw={"width_ratios": [2, 1]})
        self.fig.suptitle("Multi-Sensor Fusion Tracker", fontsize=14, fontweight='bold')
        self.ax_main = self.axes[0]
        self.ax_info = self.axes[1]

        self.gt_trails = {}
        self.track_trails = {}
        self.max_trail = 50

    def draw_frame(self, frame, tracks, fusion_engine):
        self.ax_main.clear()
        self.ax_info.clear()

        self.ax_main.set_xlim(WORLD_BOUNDS[0], WORLD_BOUNDS[1])
        self.ax_main.set_ylim(WORLD_BOUNDS[2], WORLD_BOUNDS[3])
        self.ax_main.set_aspect('equal')
        self.ax_main.set_xlabel('X (m)')
        self.ax_main.set_ylabel('Y (m)')
        self.ax_main.set_title(f't = {frame["time"]:.1f}s')
        self.ax_main.grid(True, alpha=0.15)

        radar_circle = plt.Circle((0, 0), RADAR_MAX_RANGE, fill=False,
                                   color='#e74c3c', linestyle='--', alpha=0.3, label='Radar range')
        camera_circle = plt.Circle((0, 0), CAMERA_MAX_RANGE, fill=False,
                                    color='#3498db', linestyle='--', alpha=0.3, label='Camera range')
        self.ax_main.add_patch(radar_circle)
        self.ax_main.add_patch(camera_circle)
        self.ax_main.plot(0, 0, 'w^', markersize=8)

        for tid, pos, vel, cls in frame["ground_truth"]:
            if tid not in self.gt_trails:
                self.gt_trails[tid] = []
            self.gt_trails[tid].append(pos)
            if len(self.gt_trails[tid]) > self.max_trail:
                self.gt_trails[tid].pop(0)

            trail = np.array(self.gt_trails[tid])
            self.ax_main.plot(trail[:, 0], trail[:, 1], '-', color='#555555', alpha=0.4, linewidth=1)
            self.ax_main.plot(pos[0], pos[1], 'o', color='#888888', markersize=4, alpha=0.5)

        if frame["radar"]:
            rx = [d["pos"][0] for d in frame["radar"]]
            ry = [d["pos"][1] for d in frame["radar"]]
            self.ax_main.scatter(rx, ry, marker='x', c='#e74c3c', s=25, alpha=0.6, label='Radar det.')

        if frame["camera"]:
            cx = [d["pos"][0] for d in frame["camera"]]
            cy = [d["pos"][1] for d in frame["camera"]]
            self.ax_main.scatter(cx, cy, marker='+', c='#3498db', s=30, alpha=0.6, label='Camera det.')

        for t in tracks:
            tid = t["track_id"]
            pos = t["position"]
            vel = t["velocity"]
            cls = t["classification"]
            color = CLASS_COLORS.get(cls, CLASS_COLORS["unknown"])

            if tid not in self.track_trails:
                self.track_trails[tid] = []
            self.track_trails[tid].append(pos.copy())
            if len(self.track_trails[tid]) > self.max_trail:
                self.track_trails[tid].pop(0)

            trail = np.array(self.track_trails[tid])
            self.ax_main.plot(trail[:, 0], trail[:, 1], '-', color=color, alpha=0.7, linewidth=1.5)
            self.ax_main.plot(pos[0], pos[1], 's', color=color, markersize=7, markeredgecolor='white',
                             markeredgewidth=0.5)

            speed = np.linalg.norm(vel)
            if speed > 1:
                self.ax_main.annotate('', xy=(pos[0] + vel[0] * 0.8, pos[1] + vel[1] * 0.8),
                                      xytext=(pos[0], pos[1]),
                                      arrowprops=dict(arrowstyle='->', color=color, lw=1.5))

            ell = covariance_ellipse(t["pos_covariance"], pos)
            self.ax_main.add_patch(ell)

            label = f"T{tid} {cls}"
            self.ax_main.annotate(label, xy=(pos[0] + 10, pos[1] + 10),
                                  fontsize=7, color=color, fontweight='bold')

        self.ax_main.legend(loc='upper left', fontsize=7, framealpha=0.5)

        self._draw_info_panel(tracks, fusion_engine, frame["time"])

    def _draw_info_panel(self, tracks, engine, t):
        self.ax_info.axis('off')
        health = engine.sensor_health(t)
        lines = []
        lines.append("SENSOR STATUS")
        lines.append("=" * 30)

        for sensor in ["radar", "camera"]:
            status = health.get(sensor, "n/a")
            indicator = {"ok": "[ACTIVE]", "degraded": "[DEGRADED]", "lost": "[LOST]", "no_data": "[WAITING]"}
            lines.append(f"  {sensor.upper():8s}  {indicator.get(status, status)}")

        lines.append("")
        lines.append(f"ACTIVE TRACKS: {len(tracks)}")
        lines.append("=" * 30)

        for t_info in tracks[:10]:
            pos = t_info["position"]
            vel = t_info["velocity"]
            speed = np.linalg.norm(vel)
            cls = t_info["classification"]
            conf = t_info["class_confidence"]
            lines.append(f"  T{t_info['track_id']:02d}  {cls:12s} ({conf:.0%})")
            lines.append(f"       pos=({pos[0]:+7.1f}, {pos[1]:+7.1f})")
            lines.append(f"       spd={speed:.1f} m/s  hits={t_info['hits']}")
            lines.append("")

        lines.append("")
        lines.append("PIPELINE STATS")
        lines.append("=" * 30)
        lines.append(f"  Radar dets:  {engine.stats['radar_detections']}")
        lines.append(f"  Camera dets: {engine.stats['camera_detections']}")
        lines.append(f"  Updates:     {engine.stats['fused_updates']}")
        lines.append(f"  Dropped:     {engine.stats['dropped_tracks']}")

        text = "\n".join(lines)
        self.ax_info.text(0.05, 0.95, text, transform=self.ax_info.transAxes,
                         fontsize=8, verticalalignment='top', fontfamily='monospace',
                         color='#cccccc',
                         bbox=dict(boxstyle='round,pad=0.5', facecolor='#1a1a2e', alpha=0.8))
