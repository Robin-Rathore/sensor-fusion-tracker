import numpy as np
from scipy.optimize import linear_sum_assignment


class PerformanceMetrics:
    def __init__(self):
        self.history = []

    def evaluate(self, tracks, ground_truth):
        if not ground_truth:
            return {}

        gt_positions = np.array([gt[1] for gt in ground_truth])
        gt_ids = [gt[0] for gt in ground_truth]

        if not tracks:
            self.history.append({
                "time": None,
                "num_gt": len(ground_truth),
                "num_tracks": 0,
                "matched": 0,
                "missed": len(ground_truth),
                "false_positives": 0,
                "avg_error": None,
            })
            return self.history[-1]

        track_positions = np.array([t["position"] for t in tracks])

        dist_matrix = np.linalg.norm(
            gt_positions[:, None, :] - track_positions[None, :, :], axis=2
        )

        row_idx, col_idx = linear_sum_assignment(dist_matrix)

        match_threshold = 50.0
        matched = 0
        errors = []
        for r, c in zip(row_idx, col_idx):
            if dist_matrix[r, c] < match_threshold:
                matched += 1
                errors.append(dist_matrix[r, c])

        result = {
            "num_gt": len(ground_truth),
            "num_tracks": len(tracks),
            "matched": matched,
            "missed": len(ground_truth) - matched,
            "false_positives": max(0, len(tracks) - matched),
            "avg_error": float(np.mean(errors)) if errors else None,
        }

        self.history.append(result)
        return result

    def summary(self):
        if not self.history:
            return {}

        matched = sum(h["matched"] for h in self.history)
        total_gt = sum(h["num_gt"] for h in self.history)
        total_fp = sum(h["false_positives"] for h in self.history)
        errors = [h["avg_error"] for h in self.history if h["avg_error"] is not None]

        return {
            "total_frames": len(self.history),
            "detection_rate": matched / total_gt if total_gt > 0 else 0,
            "avg_false_positives_per_frame": total_fp / len(self.history),
            "mean_position_error": float(np.mean(errors)) if errors else None,
            "median_position_error": float(np.median(errors)) if errors else None,
        }
