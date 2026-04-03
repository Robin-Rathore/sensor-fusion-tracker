import time
import numpy as np
from config import DT


class SensorFusionEngine:
    def __init__(self, tracker):
        self.tracker = tracker
        self.radar_last = None
        self.camera_last = None
        self.stats = {
            "radar_detections": 0,
            "camera_detections": 0,
            "fused_updates": 0,
            "dropped_tracks": 0,
            "false_alarms_filtered": 0,
        }
        self.timing = {
            "fusion_ms": [],
            "tracking_ms": [],
            "total_ms": [],
        }
        self.budget_ms = None
        self.budget_violations = 0

    def set_budget(self, budget_ms):
        self.budget_ms = budget_ms

    def process(self, frame):
        t_start = time.perf_counter()

        all_detections = []
        any_scan = False

        if frame["radar"] is not None:
            any_scan = True
            self.radar_last = frame["time"]
            self.stats["radar_detections"] += len(frame["radar"])
            all_detections.extend(frame["radar"])

        if frame["camera"] is not None:
            any_scan = True
            self.camera_last = frame["time"]
            self.stats["camera_detections"] += len(frame["camera"])
            all_detections.extend(frame["camera"])

        t_fused = time.perf_counter()

        prev_count = len(self.tracker.tracks)
        if any_scan:
            if self.budget_ms and len(all_detections) > 15:
                all_detections = self._prioritize_detections(all_detections)
            self.tracker.step(all_detections, DT)
        else:
            for t in self.tracker.tracks:
                t.predict(DT)

        t_tracked = time.perf_counter()

        new_count = len(self.tracker.tracks)
        if new_count < prev_count:
            self.stats["dropped_tracks"] += prev_count - new_count
        self.stats["fused_updates"] += 1

        fusion_ms = (t_fused - t_start) * 1000
        tracking_ms = (t_tracked - t_fused) * 1000
        total_ms = (t_tracked - t_start) * 1000

        self.timing["fusion_ms"].append(fusion_ms)
        self.timing["tracking_ms"].append(tracking_ms)
        self.timing["total_ms"].append(total_ms)

        if self.budget_ms and total_ms > self.budget_ms:
            self.budget_violations += 1

        return self.get_tracks()

    def _prioritize_detections(self, detections):
        radar_dets = [d for d in detections if d["source"] == "radar"]
        camera_dets = [d for d in detections if d["source"] == "camera"]
        camera_dets.sort(key=lambda d: np.linalg.norm(d["pos"]))
        max_camera = max(5, 15 - len(radar_dets))
        return radar_dets + camera_dets[:max_camera]

    def get_tracks(self):
        results = []
        for t in self.tracker.confirmed_tracks:
            results.append({
                "track_id": t.id,
                "position": t.filter.pos.copy(),
                "velocity": t.filter.vel.copy(),
                "classification": t.best_class,
                "class_confidence": t.class_confidence,
                "pos_covariance": t.filter.pos_cov.copy(),
                "age": t.age,
                "hits": t.hits,
                "source": t.last_source,
            })
        return results

    def sensor_health(self, current_time):
        status = {}
        if self.radar_last is not None:
            gap = current_time - self.radar_last
            status["radar"] = "ok" if gap < 1.0 else "degraded" if gap < 3.0 else "lost"
            status["radar_gap"] = gap
        else:
            status["radar"] = "no_data"

        if self.camera_last is not None:
            gap = current_time - self.camera_last
            status["camera"] = "ok" if gap < 1.0 else "degraded" if gap < 3.0 else "lost"
            status["camera_gap"] = gap
        else:
            status["camera"] = "no_data"

        return status

    def timing_summary(self):
        if not self.timing["total_ms"]:
            return {}
        total = np.array(self.timing["total_ms"])
        return {
            "mean_ms": float(np.mean(total)),
            "p95_ms": float(np.percentile(total, 95)),
            "p99_ms": float(np.percentile(total, 99)),
            "max_ms": float(np.max(total)),
            "budget_violations": self.budget_violations,
            "budget_ms": self.budget_ms,
        }
