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

    def process(self, frame):
        all_detections = []
        any_scan = False

        if frame["radar"] is not None:
            any_scan = True
            self.radar_last = frame["time"]
            self.stats["radar_detections"] += len(frame["radar"])
            for d in frame["radar"]:
                all_detections.append(d)

        if frame["camera"] is not None:
            any_scan = True
            self.camera_last = frame["time"]
            self.stats["camera_detections"] += len(frame["camera"])
            for d in frame["camera"]:
                all_detections.append(d)

        prev_count = len(self.tracker.tracks)
        if any_scan:
            self.tracker.step(all_detections, DT)
        else:
            for t in self.tracker.tracks:
                t.predict(DT)
        new_count = len(self.tracker.tracks)

        if new_count < prev_count:
            self.stats["dropped_tracks"] += prev_count - new_count
        self.stats["fused_updates"] += 1

        return self.get_tracks()

    def get_tracks(self):
        results = []
        for t in self.tracker.confirmed_tracks:
            results.append({
                "track_id": t.id,
                "position": t.ekf.pos.copy(),
                "velocity": t.ekf.vel.copy(),
                "classification": t.best_class,
                "class_confidence": t.class_confidence,
                "pos_covariance": t.ekf.pos_cov.copy(),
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
