import numpy as np
from config import *


class Target:
    def __init__(self, target_id, cls=None):
        self.id = target_id
        self.cls = cls or np.random.choice(TARGET_CLASSES)

        bx = np.random.uniform(-200, 200)
        by = np.random.uniform(-200, 200)
        speed = np.random.uniform(8, 25)
        heading = np.random.uniform(0, 2 * np.pi)
        vx = speed * np.cos(heading)
        vy = speed * np.sin(heading)

        self.state = np.array([bx, by, vx, vy])
        self.alive = True
        self.turn_rate = np.random.uniform(-0.02, 0.02)

    def step(self, dt):
        angle = np.arctan2(self.state[3], self.state[2])
        angle += self.turn_rate * dt
        speed = np.linalg.norm(self.state[2:4])
        self.state[2] = speed * np.cos(angle)
        self.state[3] = speed * np.sin(angle)

        self.state[0] += self.state[2] * dt
        self.state[1] += self.state[3] * dt

        if abs(self.state[0]) > 250 or abs(self.state[1]) > 250:
            toward_center = -np.arctan2(self.state[1], self.state[0])
            current = np.arctan2(self.state[3], self.state[2])
            diff = toward_center - current
            self.turn_rate = np.clip(diff, -0.1, 0.1)

    @property
    def pos(self):
        return self.state[:2].copy()

    @property
    def vel(self):
        return self.state[2:4].copy()


class RadarSensor:
    def __init__(self):
        self.origin = np.array([0.0, 0.0])

    def scan(self, targets, step_num):
        if step_num % RADAR_UPDATE_INTERVAL != 0:
            return None

        detections = []
        for t in targets:
            if not t.alive:
                continue
            diff = t.pos - self.origin
            rng = np.linalg.norm(diff)
            if rng > RADAR_MAX_RANGE:
                continue
            if np.random.rand() > RADAR_DETECTION_PROB:
                continue

            bearing = np.arctan2(diff[1], diff[0])
            rng_meas = rng + np.random.normal(0, RADAR_RANGE_STD)
            bearing_meas = bearing + np.random.normal(0, RADAR_BEARING_STD)

            x_meas = rng_meas * np.cos(bearing_meas)
            y_meas = rng_meas * np.sin(bearing_meas)

            detections.append({
                "pos": np.array([x_meas, y_meas]),
                "range": rng_meas,
                "bearing": bearing_meas,
                "cov": self._measurement_cov(rng_meas, bearing_meas),
                "source": "radar",
            })

        num_false = np.random.poisson(RADAR_FALSE_ALARM_RATE * 10)
        for _ in range(num_false):
            fx = np.random.uniform(WORLD_BOUNDS[0], WORLD_BOUNDS[1])
            fy = np.random.uniform(WORLD_BOUNDS[2], WORLD_BOUNDS[3])
            fr = np.linalg.norm([fx, fy])
            fb = np.arctan2(fy, fx)
            detections.append({
                "pos": np.array([fx, fy]),
                "range": fr,
                "bearing": fb,
                "cov": self._measurement_cov(fr, fb),
                "source": "radar",
            })

        return detections

    def _measurement_cov(self, rng, bearing):
        cr = RADAR_RANGE_STD ** 2
        cb = RADAR_BEARING_STD ** 2
        cos_b, sin_b = np.cos(bearing), np.sin(bearing)
        J = np.array([
            [cos_b, -rng * sin_b],
            [sin_b, rng * cos_b]
        ])
        R_polar = np.diag([cr, cb])
        return J @ R_polar @ J.T


class CameraSensor:
    def __init__(self):
        self.origin = np.array([0.0, 0.0])
        self.buffer = []

    def scan(self, targets, step_num):
        if step_num % CAMERA_UPDATE_INTERVAL != 0:
            return None

        raw = []
        for t in targets:
            if not t.alive:
                continue
            diff = t.pos - self.origin
            dist = np.linalg.norm(diff)
            if dist > CAMERA_MAX_RANGE:
                continue
            if np.random.rand() > CAMERA_DETECTION_PROB:
                continue

            noise = np.random.normal(0, CAMERA_POS_STD, size=2)
            pos_meas = t.pos + noise

            if np.random.rand() < CAMERA_CLASSIFICATION_ACCURACY:
                cls = t.cls
            else:
                cls = np.random.choice([c for c in TARGET_CLASSES if c != t.cls])

            cov = np.eye(2) * CAMERA_POS_STD ** 2

            raw.append({
                "pos": pos_meas,
                "classification": cls,
                "confidence": np.random.uniform(0.5, 0.95),
                "cov": cov,
                "source": "camera",
            })

        num_false = np.random.poisson(CAMERA_FALSE_ALARM_RATE * 10)
        for _ in range(num_false):
            fx = np.random.uniform(WORLD_BOUNDS[0], WORLD_BOUNDS[1])
            fy = np.random.uniform(WORLD_BOUNDS[2], WORLD_BOUNDS[3])
            raw.append({
                "pos": np.array([fx, fy]),
                "classification": np.random.choice(TARGET_CLASSES),
                "confidence": np.random.uniform(0.3, 0.6),
                "cov": np.eye(2) * CAMERA_POS_STD ** 2,
                "source": "camera",
            })

        self.buffer.append(raw)

        if len(self.buffer) > CAMERA_LATENCY_STEPS:
            return self.buffer.pop(0)
        return None


class Simulation:
    def __init__(self, seed=None):
        if seed is not None:
            np.random.seed(seed)
        self.targets = [Target(i) for i in range(NUM_TARGETS)]
        self.radar = RadarSensor()
        self.camera = CameraSensor()
        self.step_num = 0
        self.time = 0.0

    def step(self):
        for t in self.targets:
            t.step(DT)

        radar_dets = self.radar.scan(self.targets, self.step_num)
        camera_dets = self.camera.scan(self.targets, self.step_num)

        self.step_num += 1
        self.time += DT

        return {
            "radar": radar_dets,
            "camera": camera_dets,
            "time": self.time,
            "ground_truth": [(t.id, t.pos.copy(), t.vel.copy(), t.cls) for t in self.targets if t.alive],
        }
