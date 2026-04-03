import numpy as np
from config import *


class Target:
    def __init__(self, target_id, cls=None, pos=None, vel=None):
        self.id = target_id
        self.cls = cls or np.random.choice(TARGET_CLASSES)
        if pos is not None and vel is not None:
            self.state = np.array([pos[0], pos[1], vel[0], vel[1]])
        else:
            bx = np.random.uniform(-200, 200)
            by = np.random.uniform(-200, 200)
            speed = np.random.uniform(8, 25)
            heading = np.random.uniform(0, 2 * np.pi)
            self.state = np.array([bx, by, speed * np.cos(heading), speed * np.sin(heading)])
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
    def __init__(self, noise_model="gaussian"):
        self.origin = np.array([0.0, 0.0])
        self.noise_model = noise_model

    def scan(self, targets, step_num, false_alarm_rate=None, detection_prob=None):
        if step_num % RADAR_UPDATE_INTERVAL != 0:
            return None

        fa_rate = false_alarm_rate if false_alarm_rate is not None else RADAR_FALSE_ALARM_RATE
        det_prob = detection_prob if detection_prob is not None else RADAR_DETECTION_PROB

        detections = []
        for t in targets:
            if not t.alive:
                continue
            diff = t.pos - self.origin
            rng = np.linalg.norm(diff)
            if rng > RADAR_MAX_RANGE or np.random.rand() > det_prob:
                continue

            bearing = np.arctan2(diff[1], diff[0])
            rng_noise = self._sample_noise(RADAR_RANGE_STD)
            bearing_noise = self._sample_noise(RADAR_BEARING_STD)
            rng_meas = rng + rng_noise
            bearing_meas = bearing + bearing_noise

            detections.append({
                "pos": np.array([rng_meas * np.cos(bearing_meas), rng_meas * np.sin(bearing_meas)]),
                "range": rng_meas,
                "bearing": bearing_meas,
                "cov": self._measurement_cov(rng_meas, bearing_meas),
                "source": "radar",
            })

        num_false = np.random.poisson(fa_rate * 10)
        for _ in range(num_false):
            fx = np.random.uniform(WORLD_BOUNDS[0], WORLD_BOUNDS[1])
            fy = np.random.uniform(WORLD_BOUNDS[2], WORLD_BOUNDS[3])
            detections.append({
                "pos": np.array([fx, fy]),
                "range": np.linalg.norm([fx, fy]),
                "bearing": np.arctan2(fy, fx),
                "cov": self._measurement_cov(np.linalg.norm([fx, fy]), np.arctan2(fy, fx)),
                "source": "radar",
            })
        return detections

    def _sample_noise(self, std):
        if self.noise_model == "gaussian":
            return np.random.normal(0, std)
        elif self.noise_model == "heavy_tail":
            if np.random.rand() < 0.05:
                return np.random.normal(0, std * 8)
            return np.random.normal(0, std)
        elif self.noise_model == "student_t":
            return std * np.random.standard_t(df=3)
        return np.random.normal(0, std)

    def _measurement_cov(self, rng, bearing):
        cr, cb = RADAR_RANGE_STD ** 2, RADAR_BEARING_STD ** 2
        cos_b, sin_b = np.cos(bearing), np.sin(bearing)
        J = np.array([[cos_b, -rng * sin_b], [sin_b, rng * cos_b]])
        return J @ np.diag([cr, cb]) @ J.T


class CameraSensor:
    def __init__(self, noise_model="gaussian"):
        self.origin = np.array([0.0, 0.0])
        self.buffer = []
        self.noise_model = noise_model

    def scan(self, targets, step_num, false_alarm_rate=None, detection_prob=None):
        if step_num % CAMERA_UPDATE_INTERVAL != 0:
            return None

        fa_rate = false_alarm_rate if false_alarm_rate is not None else CAMERA_FALSE_ALARM_RATE
        det_prob = detection_prob if detection_prob is not None else CAMERA_DETECTION_PROB

        raw = []
        for t in targets:
            if not t.alive:
                continue
            dist = np.linalg.norm(t.pos - self.origin)
            if dist > CAMERA_MAX_RANGE or np.random.rand() > det_prob:
                continue

            noise = np.array([self._sample_noise(CAMERA_POS_STD),
                              self._sample_noise(CAMERA_POS_STD)])

            if np.random.rand() < CAMERA_CLASSIFICATION_ACCURACY:
                cls = t.cls
            else:
                cls = np.random.choice([c for c in TARGET_CLASSES if c != t.cls])

            raw.append({
                "pos": t.pos + noise,
                "classification": cls,
                "confidence": np.random.uniform(0.5, 0.95),
                "cov": np.eye(2) * CAMERA_POS_STD ** 2,
                "source": "camera",
            })

        num_false = np.random.poisson(fa_rate * 10)
        for _ in range(num_false):
            raw.append({
                "pos": np.array([np.random.uniform(WORLD_BOUNDS[0], WORLD_BOUNDS[1]),
                                 np.random.uniform(WORLD_BOUNDS[2], WORLD_BOUNDS[3])]),
                "classification": np.random.choice(TARGET_CLASSES),
                "confidence": np.random.uniform(0.3, 0.6),
                "cov": np.eye(2) * CAMERA_POS_STD ** 2,
                "source": "camera",
            })

        self.buffer.append(raw)
        if len(self.buffer) > CAMERA_LATENCY_STEPS:
            return self.buffer.pop(0)
        return None

    def _sample_noise(self, std):
        if self.noise_model == "gaussian":
            return np.random.normal(0, std)
        elif self.noise_model == "heavy_tail":
            if np.random.rand() < 0.05:
                return np.random.normal(0, std * 8)
            return np.random.normal(0, std)
        elif self.noise_model == "student_t":
            return std * np.random.standard_t(df=3)
        return np.random.normal(0, std)


class ScenarioBuilder:
    @staticmethod
    def normal(seed=42):
        np.random.seed(seed)
        targets = [Target(i) for i in range(NUM_TARGETS)]
        radar = RadarSensor()
        camera = CameraSensor()
        return Scenario("normal", targets, radar, camera)

    @staticmethod
    def crossing_targets(seed=42):
        np.random.seed(seed)
        targets = [
            Target(0, "drone", pos=[-200, 0], vel=[20, 2]),
            Target(1, "aircraft", pos=[200, 0], vel=[-20, -2]),
            Target(2, "bird", pos=[0, -200], vel=[2, 20]),
            Target(3, "helicopter", pos=[0, 200], vel=[-2, -20]),
            Target(4, "drone", pos=[-150, -150], vel=[15, 15]),
        ]
        radar = RadarSensor()
        camera = CameraSensor()
        return Scenario("crossing_targets", targets, radar, camera)

    @staticmethod
    def heavy_clutter(seed=42):
        np.random.seed(seed)
        targets = [Target(i) for i in range(NUM_TARGETS)]
        radar = RadarSensor()
        camera = CameraSensor()
        return Scenario("heavy_clutter", targets, radar, camera,
                        radar_fa_rate=0.15, camera_fa_rate=0.12)

    @staticmethod
    def non_gaussian(seed=42):
        np.random.seed(seed)
        targets = [Target(i) for i in range(NUM_TARGETS)]
        radar = RadarSensor(noise_model="heavy_tail")
        camera = CameraSensor(noise_model="heavy_tail")
        return Scenario("non_gaussian", targets, radar, camera)

    @staticmethod
    def degraded_sensors(seed=42):
        np.random.seed(seed)
        targets = [Target(i) for i in range(NUM_TARGETS)]
        radar = RadarSensor(noise_model="student_t")
        camera = CameraSensor(noise_model="student_t")
        return Scenario("degraded_sensors", targets, radar, camera,
                        radar_det_prob=0.55, camera_det_prob=0.50)

    @staticmethod
    def stress_test(seed=42):
        np.random.seed(seed)
        targets = [
            Target(0, "drone", pos=[-180, 0], vel=[20, 3]),
            Target(1, "aircraft", pos=[180, 0], vel=[-20, -3]),
            Target(2, "bird", pos=[0, -180], vel=[3, 20]),
            Target(3, "helicopter", pos=[0, 180], vel=[-3, -20]),
            Target(4, "drone", pos=[-100, -100], vel=[12, 12]),
            Target(5, "aircraft", pos=[100, 100], vel=[-12, -12]),
            Target(6, "bird", pos=[-150, 150], vel=[10, -10]),
            Target(7, "helicopter", pos=[150, -150], vel=[-10, 10]),
        ]
        radar = RadarSensor(noise_model="heavy_tail")
        camera = CameraSensor(noise_model="heavy_tail")
        return Scenario("stress_test", targets, radar, camera,
                        radar_fa_rate=0.10, camera_fa_rate=0.08)

    @staticmethod
    def sensor_dropout(seed=42, dropout_start=20.0, dropout_end=35.0):
        np.random.seed(seed)
        targets = [Target(i) for i in range(NUM_TARGETS)]
        radar = RadarSensor()
        camera = CameraSensor()
        return Scenario("sensor_dropout", targets, radar, camera,
                        radar_dropout=(dropout_start, dropout_end))


class Scenario:
    def __init__(self, name, targets, radar, camera,
                 radar_fa_rate=None, camera_fa_rate=None,
                 radar_det_prob=None, camera_det_prob=None,
                 radar_dropout=None):
        self.name = name
        self.targets = targets
        self.radar = radar
        self.camera = camera
        self.radar_fa_rate = radar_fa_rate
        self.camera_fa_rate = camera_fa_rate
        self.radar_det_prob = radar_det_prob
        self.camera_det_prob = camera_det_prob
        self.radar_dropout = radar_dropout
        self.step_num = 0
        self.time = 0.0

    def step(self):
        for t in self.targets:
            t.step(DT)

        radar_offline = False
        if self.radar_dropout:
            if self.radar_dropout[0] <= self.time <= self.radar_dropout[1]:
                radar_offline = True

        if radar_offline:
            radar_dets = None
        else:
            radar_dets = self.radar.scan(self.targets, self.step_num,
                                         false_alarm_rate=self.radar_fa_rate,
                                         detection_prob=self.radar_det_prob)

        camera_dets = self.camera.scan(self.targets, self.step_num,
                                        false_alarm_rate=self.camera_fa_rate,
                                        detection_prob=self.camera_det_prob)

        self.step_num += 1
        self.time += DT

        return {
            "radar": radar_dets,
            "camera": camera_dets,
            "time": self.time,
            "ground_truth": [(t.id, t.pos.copy(), t.vel.copy(), t.cls)
                             for t in self.targets if t.alive],
        }
