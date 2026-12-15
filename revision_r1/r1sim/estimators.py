"""Deployable estimation layer: augmented EKF and GP disturbance forecaster.

Information used: CGM samples and the insulin actually commanded to the pump. No meal
announcement, no true state, no true parameter modifiers.
"""
from __future__ import annotations

import numpy as np

from . import model as M

N_X = 13
IDX_D = 13  # lumped disturbance on dQ1/dt (mg/kg/min)


class AugmentedEKF:
    """EKF on z = [x (13 model states), d] with y = Gsc/Vg + v.

    Meals are not announced, so the model is propagated with D = 0 and all unmodelled
    glucose appearance or uptake (meals, stress, activity, parameter mismatch) is absorbed
    by the random-walk state d.
    """

    def __init__(self, p: dict, Ts: float = 5.0, dt: float = 1.0, q_d: float = 0.6,
                 r_cgm: float = 10.0, g0: float | None = None):
        self.p = p
        self.Ts = Ts
        self.dt = dt
        self.nsub = int(round(Ts / dt))
        x0 = np.array(p["x0"], dtype=float)
        if g0 is not None:
            s = g0 / (x0[12] / p["Vg"])
            x0[3] *= s
            x0[4] *= s
            x0[12] *= s
        self.z = np.concatenate([x0, [0.0]])
        sd0 = np.zeros(N_X + 1)
        sd0[3] = sd0[12] = 0.1 * x0[3]
        sd0[4] = 0.1 * x0[4]
        sd0[IDX_D] = 1.0
        self.P = np.diag(sd0 ** 2)
        q = np.zeros(N_X + 1)
        q[3] = 0.5 * Ts
        q[4] = 0.5 * Ts
        q[12] = 0.2 * Ts
        q[6] = 1e-4 * Ts
        q[IDX_D] = q_d
        self.Q = np.diag(q ** 2)
        self.R = r_cgm ** 2
        self._active = [i for i in range(N_X + 1) if i not in (0, 1, 2)]

    def predict(self, u: float):
        z = self.z
        n = N_X + 1
        idx = self._active
        Z = np.repeat(z[:, None], len(idx) + 1, axis=1)
        hs = np.array([1e-4 * max(abs(z[i]), 1.0) for i in idx])
        for j, i in enumerate(idx):
            Z[i, j + 1] += hs[j]
        D = Z[IDX_D]
        X, _ = M.advance(Z[:N_X], np.full(self.nsub, u), np.repeat(D[None, :], self.nsub, axis=0),
                         self.p, self.dt)
        FZ = np.vstack([X, D[None, :]])
        F = np.eye(n)
        for j, i in enumerate(idx):
            F[:, i] = (FZ[:, j + 1] - FZ[:, 0]) / hs[j]
        self.z = FZ[:, 0].copy()
        self.P = F @ self.P @ F.T + self.Q

    def update(self, y: float):
        H = np.zeros(N_X + 1)
        H[12] = 1.0 / self.p["Vg"]
        yhat = self.z[12] / self.p["Vg"]
        S = H @ self.P @ H + self.R
        K = self.P @ H / S
        self.z = self.z + K * (y - yhat)
        self.z[:N_X] = np.maximum(self.z[:N_X], 0.0)
        I_KH = np.eye(N_X + 1) - np.outer(K, H)
        self.P = I_KH @ self.P @ I_KH.T + self.R * np.outer(K, K)

    @property
    def x(self):
        return self.z[:N_X].copy()

    @property
    def d(self):
        return float(self.z[IDX_D])

    @property
    def glucose(self):
        return float(self.z[12] / self.p["Vg"])

    def iob_units(self) -> float:
        """Insulin on board above basal (U), from the estimated subcutaneous depots S1+S2."""
        p = self.p
        s_basal = p["x0"][10] + p["x0"][11]
        return float((self.z[10] + self.z[11] - s_basal) * p["BW"] / 6000.0)


class GPDisturbanceForecaster:
    """GP regression of the EKF disturbance estimate on time (RBF kernel).

    Targets: d_hat(t_j) - m over the most recent window W (min), where m is a slow
    exponentially weighted baseline (time constant tau_m). Input: sample time (min).
    The posterior standard deviation is a model-based credibility measure under the GP
    prior; it is not a guaranteed bound.
    mode: "gp" (GP forecast), "hold" (d_hat held constant), "zero" (nominal model).
    """

    def __init__(self, ell: float = 60.0, sf: float = 1.5, sn: float = 0.3, window: float = 120.0,
                 tau_m: float = 360.0, Ts: float = 5.0, mode: str = "gp"):
        self.ell, self.sf, self.sn = ell, sf, sn
        self.window = window
        self.Ts = Ts
        self.alpha_m = Ts / tau_m if tau_m and tau_m > 0 else 0.0
        self.m = 0.0
        self.t = []
        self.y = []
        self.mode = mode

    def add(self, t: float, d_hat: float):
        self.m = self.m + self.alpha_m * (d_hat - self.m)
        self.t.append(t)
        self.y.append(d_hat)
        while self.t and self.t[0] < t - self.window + 1e-9:
            self.t.pop(0)
            self.y.pop(0)

    def _k(self, a, b):
        return self.sf ** 2 * np.exp(-0.5 * ((a[:, None] - b[None, :]) / self.ell) ** 2)

    def forecast(self, horizon_min: int):
        """(mu, sigma), one value per minute ahead, length horizon_min."""
        tau = np.arange(horizon_min, dtype=float)
        if not self.t or self.mode == "zero":
            return np.zeros(horizon_min), np.zeros(horizon_min)
        if self.mode == "hold":
            return np.full(horizon_min, self.y[-1]), np.zeros(horizon_min)
        t_now = self.t[-1]
        X = np.asarray(self.t) - t_now
        Y = np.asarray(self.y) - self.m
        K = self._k(X, X) + self.sn ** 2 * np.eye(len(X))
        L = np.linalg.cholesky(K)
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, Y))
        Ks = self._k(tau, X)
        mu = self.m + Ks @ alpha
        v = np.linalg.solve(L, Ks.T)
        var = np.maximum(self.sf ** 2 - np.sum(v ** 2, axis=0), 1e-12)
        return mu, np.sqrt(var)

    def log_marginal_likelihood(self) -> float:
        X = np.asarray(self.t)
        Y = np.asarray(self.y) - self.m
        K = self._k(X, X) + self.sn ** 2 * np.eye(len(X))
        L = np.linalg.cholesky(K)
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, Y))
        return float(-0.5 * Y @ alpha - np.sum(np.log(np.diag(L))) - 0.5 * len(X) * np.log(2 * np.pi))
