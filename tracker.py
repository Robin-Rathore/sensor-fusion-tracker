import numpy as np
from scipy.optimize import linear_sum_assignment
from filters import EKF, FILTER_REGISTRY
from config import GATE_THRESHOLD, TRACK_INIT_HITS, TRACK_DROP_MISSES, MAX_TRACKS


class Track:
    _next_id = 1

    def __init__(self, detection, filter_type="ekf"):
        self.id = Track._next_id
        Track._next_id += 1

        filter_cls = FILTER_REGISTRY[filter_type]
        self.filter = filter_cls(detection["pos"], detection["cov"])
        self.filter_type = filter_type

        self.hits = 1
        self.misses = 0
        self.confirmed = False
        self.age = 0
        self.classifications = {}
        self.last_source = detection["source"]

        if "classification" in detection:
            cls = detection["classification"]
            conf = detection.get("confidence", 0.7)
            self.classifications[cls] = self.classifications.get(cls, 0) + conf

    def predict(self, dt):
        self.filter.predict(dt)
        self.age += 1

    def update(self, detection):
        self.filter.update(detection["pos"], detection["cov"])
        self.hits += 1
        self.misses = 0
        self.last_source = detection["source"]

        if not self.confirmed and self.hits >= TRACK_INIT_HITS:
            self.confirmed = True

        if "classification" in detection:
            cls = detection["classification"]
            conf = detection.get("confidence", 0.7)
            self.classifications[cls] = self.classifications.get(cls, 0) + conf

    def mark_missed(self):
        self.misses += 1

    @property
    def is_dead(self):
        return self.misses >= TRACK_DROP_MISSES

    @property
    def best_class(self):
        if not self.classifications:
            return "unknown"
        return max(self.classifications, key=self.classifications.get)

    @property
    def class_confidence(self):
        if not self.classifications:
            return 0.0
        total = sum(self.classifications.values())
        best = max(self.classifications.values())
        return best / total if total > 0 else 0.0

    @property
    def state_vector(self):
        return self.filter.x.copy()

    # backward compat aliases
    @property
    def ekf(self):
        return self.filter


class MultiTracker:
    def __init__(self, filter_type="ekf"):
        self.tracks = []
        self.filter_type = filter_type

    def step(self, detections, dt):
        for t in self.tracks:
            t.predict(dt)

        if not detections:
            for t in self.tracks:
                t.mark_missed()
            self._prune()
            return

        cost_matrix = np.full((len(self.tracks), len(detections)), 1e6)

        for i, track in enumerate(self.tracks):
            for j, det in enumerate(detections):
                d2, _ = track.filter.innovation(det["pos"], det["cov"])
                if d2 < GATE_THRESHOLD:
                    cost_matrix[i, j] = d2

        assigned_tracks = set()
        assigned_dets = set()

        if len(self.tracks) > 0 and len(detections) > 0:
            row_idx, col_idx = linear_sum_assignment(cost_matrix)
            for r, c in zip(row_idx, col_idx):
                if cost_matrix[r, c] < GATE_THRESHOLD:
                    self.tracks[r].update(detections[c])
                    assigned_tracks.add(r)
                    assigned_dets.add(c)

        for i, t in enumerate(self.tracks):
            if i not in assigned_tracks:
                t.mark_missed()

        for j, det in enumerate(detections):
            if j not in assigned_dets and len(self.tracks) < MAX_TRACKS:
                self.tracks.append(Track(det, filter_type=self.filter_type))

        self._prune()

    def _prune(self):
        self.tracks = [t for t in self.tracks if not t.is_dead]

    @property
    def confirmed_tracks(self):
        return [t for t in self.tracks if t.confirmed]

    @staticmethod
    def reset_track_ids():
        Track._next_id = 1
