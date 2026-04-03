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
    name = "EKF"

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
        I_kh = np.eye(4) - K @ H
        self.P = I_kh @ self.P @ I_kh.T + K @ R @ K.T
        return S

    def innovation(self, z, R):
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        d2 = float(y.T @ np.linalg.inv(S) @ y)
        return d2, S

    @property
    def pos(self):
        return self.x[:2]

    @property
    def vel(self):
        return self.x[2:4]

    @property
    def pos_cov(self):
        return self.P[:2, :2]


class UKF:
    """Unscented Kalman Filter — uses sigma points instead of Jacobian linearization."""
    name = "UKF"

    def __init__(self, z, R, alpha=1e-3, beta=2.0, kappa=0.0):
        self.n = 4
        self.x = np.array([z[0], z[1], 0.0, 0.0])
        self.P = np.block([
            [R, np.zeros((2, 2))],
            [np.zeros((2, 2)), np.eye(2) * 100.0]
        ])

        self.alpha = alpha
        self.beta = beta
        self.kappa = kappa
        self._compute_weights()

    def _compute_weights(self):
        n = self.n
        lam = self.alpha ** 2 * (n + self.kappa) - n
        self.lam = lam

        self.Wm = np.full(2 * n + 1, 1.0 / (2 * (n + lam)))
        self.Wc = np.full(2 * n + 1, 1.0 / (2 * (n + lam)))
        self.Wm[0] = lam / (n + lam)
        self.Wc[0] = lam / (n + lam) + (1 - self.alpha ** 2 + self.beta)

    def _sigma_points(self):
        n = self.n
        sigma_spread = np.sqrt((n + self.lam)) * np.linalg.cholesky(self.P)
        pts = np.zeros((2 * n + 1, n))
        pts[0] = self.x
        for i in range(n):
            pts[i + 1] = self.x + sigma_spread[:, i]
            pts[n + i + 1] = self.x - sigma_spread[:, i]
        return pts

    def predict(self, dt=DT):
        F = make_F(dt)
        Q = make_Q(dt)

        pts = self._sigma_points()
        pts_pred = np.array([F @ p for p in pts])

        self.x = np.sum(self.Wm[:, None] * pts_pred, axis=0)
        self.P = Q.copy()
        for i, p in enumerate(pts_pred):
            d = p - self.x
            self.P += self.Wc[i] * np.outer(d, d)

    def update(self, z, R):
        pts = self._sigma_points()
        z_pts = np.array([H @ p for p in pts])
        z_mean = np.sum(self.Wm[:, None] * z_pts, axis=0)

        S = R.copy()
        Pxz = np.zeros((self.n, 2))
        for i in range(len(pts)):
            dz = z_pts[i] - z_mean
            dx = pts[i] - self.x
            S += self.Wc[i] * np.outer(dz, dz)
            Pxz += self.Wc[i] * np.outer(dx, dz)

        K = Pxz @ np.linalg.inv(S)
        self.x = self.x + K @ (z - z_mean)
        self.P = self.P - K @ S @ K.T
        return S

    def innovation(self, z, R):
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        d2 = float(y.T @ np.linalg.inv(S) @ y)
        return d2, S

    @property
    def pos(self):
        return self.x[:2]

    @property
    def vel(self):
        return self.x[2:4]

    @property
    def pos_cov(self):
        return self.P[:2, :2]


class ParticleFilter:
    """Bootstrap particle filter with systematic resampling."""
    name = "PF"

    def __init__(self, z, R, n_particles=200):
        self.n_particles = n_particles
        self.particles = np.random.multivariate_normal(
            [z[0], z[1], 0.0, 0.0],
            np.block([
                [R, np.zeros((2, 2))],
                [np.zeros((2, 2)), np.eye(2) * 100.0]
            ]),
            size=n_particles,
        )
        self.weights = np.ones(n_particles) / n_particles
        self._update_estimates()

    def predict(self, dt=DT):
        F = make_F(dt)
        Q = make_Q(dt)
        noise = np.random.multivariate_normal(np.zeros(4), Q, size=self.n_particles)
        self.particles = np.array([F @ p for p in self.particles]) + noise
        self._update_estimates()

    def update(self, z, R):
        R_inv = np.linalg.inv(R)
        R_det = np.linalg.det(R)

        for i in range(self.n_particles):
            diff = z - self.particles[i, :2]
            exponent = -0.5 * diff.T @ R_inv @ diff
            self.weights[i] *= np.exp(exponent) / np.sqrt((2 * np.pi) ** 2 * R_det)

        w_sum = np.sum(self.weights)
        if w_sum < 1e-300:
            self.weights = np.ones(self.n_particles) / self.n_particles
        else:
            self.weights /= w_sum

        n_eff = 1.0 / np.sum(self.weights ** 2)
        if n_eff < self.n_particles / 2:
            self._systematic_resample()

        self._update_estimates()
        S = H @ self.P @ H.T + R
        return S

    def _systematic_resample(self):
        N = self.n_particles
        positions = (np.arange(N) + np.random.uniform()) / N
        cumsum = np.cumsum(self.weights)
        indices = np.searchsorted(cumsum, positions)
        indices = np.clip(indices, 0, N - 1)
        self.particles = self.particles[indices].copy()
        self.weights = np.ones(N) / N

    def _update_estimates(self):
        self.x = np.average(self.particles, weights=self.weights, axis=0)
        diff = self.particles - self.x
        self.P = np.zeros((4, 4))
        for i in range(self.n_particles):
            self.P += self.weights[i] * np.outer(diff[i], diff[i])

    def innovation(self, z, R):
        y = z - self.x[:2]
        S = self.P[:2, :2] + R
        d2 = float(y.T @ np.linalg.inv(S) @ y)
        return d2, S

    @property
    def pos(self):
        return self.x[:2]

    @property
    def vel(self):
        return self.x[2:4]

    @property
    def pos_cov(self):
        return self.P[:2, :2]


class RobustEKF(EKF):
    """EKF with outlier rejection based on Mahalanobis gating on the innovation."""
    name = "RobustEKF"

    def __init__(self, z, R, outlier_threshold=7.0):
        super().__init__(z, R)
        self.outlier_threshold = outlier_threshold
        self.outlier_count = 0

    def update(self, z, R):
        d2, S = self.innovation(z, R)
        if d2 > self.outlier_threshold:
            self.outlier_count += 1
            inflated_R = R * (1 + d2)
            return super().update(z, inflated_R)
        return super().update(z, R)


FILTER_REGISTRY = {
    "ekf": EKF,
    "ukf": UKF,
    "pf": ParticleFilter,
    "robust_ekf": RobustEKF,
}
