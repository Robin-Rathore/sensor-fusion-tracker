import numpy as np
from config import PROCESS_NOISE_STD, DT


def make_F(dt):
    return np.array([
        [1, 0, dt, 0],
        [0, 1, 0, dt],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ])


def make_Q(dt, sigma=PROCESS_NOISE_STD):
    q = sigma ** 2
    dt2 = dt ** 2
    dt3 = dt ** 3 / 2
    dt4 = dt ** 4 / 4
    return q * np.array([
        [dt4, 0, dt3, 0],
        [0, dt4, 0, dt3],
        [dt3, 0, dt2, 0],
        [0, dt3, 0, dt2],
    ])


H = np.array([
    [1, 0, 0, 0],
    [0, 1, 0, 0],
])


class EKF:
    def __init__(self, z, R):
        self.x = np.array([z[0], z[1], 0.0, 0.0])
        self.P = np.block([
            [R, np.zeros((2, 2))],
            [np.zeros((2, 2)), np.eye(2) * 100.0]
        ])

    def predict(self, dt=DT):
        F = make_F(dt)
        Q = make_Q(dt)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, z, R):
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(4)
        self.P = (I - K @ H) @ self.P @ (I - K @ H).T + K @ R @ K.T
        return S

    def innovation(self, z, R):
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        d2 = y.T @ np.linalg.inv(S) @ y
        return float(d2), S

    @property
    def pos(self):
        return self.x[:2]

    @property
    def vel(self):
        return self.x[2:4]

    @property
    def pos_cov(self):
        return self.P[:2, :2]
