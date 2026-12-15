"""
Lightweight disturbance inference (stress vs activity) from CGM + actions.

Goal:
- Estimate two time-varying scalar modifiers:
    kp1_mult_hat  ~ "stress" (higher endogenous glucose production / more BG rise)
    Fsnc_mult_hat ~ "activity" (higher utilization / more BG drop)
- Provide uncertainty estimates so controllers can act conservatively.

This is intentionally lightweight:
- Uses a simple "residual" signal: observed BG slope minus model-predicted BG slope.
- Uses two tiny fixed-hyperparameter GPs to smooth pseudo-targets derived from the residual.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Tuple

import numpy as np


def _rbf_kernel(x1: np.ndarray, x2: np.ndarray, *, lengthscale: float, variance: float) -> np.ndarray:
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    if x1.ndim == 1:
        x1 = x1[:, None]
    if x2.ndim == 1:
        x2 = x2[:, None]
    d2 = np.sum((x1[:, None, :] - x2[None, :, :]) ** 2, axis=-1)
    return float(variance) * np.exp(-0.5 * d2 / float(lengthscale) ** 2)


@dataclass
class GPConfig:
    lengthscale: float
    variance: float
    noise: float


class _LiteGP:
    """Tiny RBF GP regressor for small datasets (fixed hyperparameters)."""

    def __init__(self, cfg: GPConfig, *, default_mean: float = 1.0):
        self.cfg = cfg
        self._default_mean = float(default_mean)
        self.X: Optional[np.ndarray] = None
        self.y: Optional[np.ndarray] = None
        self._y_mean: float = float(default_mean)
        self._L: Optional[np.ndarray] = None
        self._alpha: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        if X.ndim == 1:
            X = X[:, None]
        n = X.shape[0]
        if n < 2:
            self.X, self.y, self._L, self._alpha = X, y, None, None
            self._y_mean = float(np.nanmean(y)) if np.isfinite(np.nanmean(y)) else self._default_mean
            return

        ym = float(np.nanmean(y))
        if not np.isfinite(ym):
            ym = self._default_mean
        self._y_mean = ym
        y0 = y - ym

        K = _rbf_kernel(X, X, lengthscale=self.cfg.lengthscale, variance=self.cfg.variance)
        K = K + (float(self.cfg.noise) ** 2) * np.eye(n)
        L = np.linalg.cholesky(K + 1e-10 * np.eye(n))
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, y0))
        self.X, self.y, self._L, self._alpha = X, y, L, alpha

    def predict(self, Xs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Xs = np.asarray(Xs, dtype=float)
        if Xs.ndim == 1:
            Xs = Xs[:, None]
        m = Xs.shape[0]
        if self.X is None or self.y is None or self.X.shape[0] < 2 or self._L is None or self._alpha is None:
            mean = np.full(m, float(self._y_mean), dtype=float)
            std = np.full(m, 0.20, dtype=float)  # loose uncertainty
            return mean, std

        Kxs = _rbf_kernel(self.X, Xs, lengthscale=self.cfg.lengthscale, variance=self.cfg.variance)
        mean = (Kxs.T @ self._alpha) + float(self._y_mean)
        v = np.linalg.solve(self._L, Kxs)
        Kss = _rbf_kernel(Xs, Xs, lengthscale=self.cfg.lengthscale, variance=self.cfg.variance)
        var = np.clip(np.diag(Kss) - np.sum(v * v, axis=0), 1e-8, np.inf)
        std = np.sqrt(var)
        return mean, std


def _tod_features(t: datetime) -> np.ndarray:
    tod_min = t.hour * 60.0 + t.minute + t.second / 60.0
    ang = 2.0 * np.pi * (tod_min / 1440.0)
    return np.array([np.sin(ang), np.cos(ang)], dtype=float)


class DisturbanceEstimator:
    """
    Online estimator that outputs (kp1_mult_hat, Fsnc_mult_hat) with uncertainty.

    We do not attempt full parameter identification. Instead:
    - compute a residual using BG slope mismatch: r = dGdt_obs - dGdt_model
    - convert r into pseudo-targets for stress/activity magnitudes
    - smooth those pseudo-targets via GP regression
    """

    def __init__(
        self,
        *,
        max_points: int = 240,  # ~20h at 5-min control
        kp1_cfg: GPConfig = GPConfig(lengthscale=0.6, variance=0.10, noise=0.03),
        fsnc_cfg: GPConfig = GPConfig(lengthscale=0.6, variance=0.10, noise=0.03),
        kp1_clip: Tuple[float, float] = (0.85, 1.35),
        fsnc_clip: Tuple[float, float] = (0.85, 1.50),
        residual_scale: float = 0.06,  # maps (mg/dL/min) -> multiplier delta
    ):
        self.max_points = int(max_points)
        self.kp1_clip = (float(kp1_clip[0]), float(kp1_clip[1]))
        self.fsnc_clip = (float(fsnc_clip[0]), float(fsnc_clip[1]))
        self.residual_scale = float(residual_scale)

        self._gp_kp1 = _LiteGP(kp1_cfg, default_mean=1.0)
        self._gp_fsnc = _LiteGP(fsnc_cfg, default_mean=1.0)

        self._X: list[np.ndarray] = []
        self._y_kp1: list[float] = []
        self._y_fsnc: list[float] = []

        # last estimate
        self.kp1_mult_hat: float = 1.0
        self.kp1_std: float = 0.20
        self.fsnc_mult_hat: float = 1.0
        self.fsnc_std: float = 0.20

    def update(
        self,
        *,
        t_now: datetime,
        bg_now: float,
        d1_obs: float,
        d1_model: float,
        insulin_u_per_min: float,
        meal_g_per_min: float,
    ) -> None:
        if not isinstance(t_now, datetime):
            return
        if not (np.isfinite(bg_now) and np.isfinite(d1_obs) and np.isfinite(d1_model)):
            return
        r = float(d1_obs - d1_model)  # mg/dL/min

        # Pseudo targets:
        # - positive residual => "stress-like" (BG rising faster than model) -> kp1_mult > 1
        # - negative residual => "activity-like" (BG falling faster than model) -> Fsnc_mult > 1
        kp1_t = 1.0 + self.residual_scale * max(0.0, r)
        fsnc_t = 1.0 + self.residual_scale * max(0.0, -r)
        kp1_t = float(np.clip(kp1_t, *self.kp1_clip))
        fsnc_t = float(np.clip(fsnc_t, *self.fsnc_clip))

        # Feature vector: [tod_sin, tod_cos, bg_norm, d1_obs, insulin, meal]
        tod = _tod_features(t_now)
        X = np.array(
            [
                tod[0],
                tod[1],
                float(bg_now) / 200.0,
                float(d1_obs) / 2.0,
                float(insulin_u_per_min) / 0.1,
                float(meal_g_per_min) / 5.0,
            ],
            dtype=float,
        )

        self._X.append(X)
        self._y_kp1.append(kp1_t)
        self._y_fsnc.append(fsnc_t)

        if len(self._X) > self.max_points:
            extra = len(self._X) - self.max_points
            self._X = self._X[extra:]
            self._y_kp1 = self._y_kp1[extra:]
            self._y_fsnc = self._y_fsnc[extra:]

        X_arr = np.vstack(self._X)
        self._gp_kp1.fit(X_arr, np.asarray(self._y_kp1, dtype=float))
        self._gp_fsnc.fit(X_arr, np.asarray(self._y_fsnc, dtype=float))

        mu_kp1, sd_kp1 = self._gp_kp1.predict(X[None, :])
        mu_fsnc, sd_fsnc = self._gp_fsnc.predict(X[None, :])
        self.kp1_mult_hat = float(np.clip(mu_kp1[0], *self.kp1_clip))
        self.kp1_std = float(sd_kp1[0])
        self.fsnc_mult_hat = float(np.clip(mu_fsnc[0], *self.fsnc_clip))
        self.fsnc_std = float(sd_fsnc[0])

    def get(self) -> Tuple[float, float, float, float]:
        """Return kp1_hat, kp1_std, fsnc_hat, fsnc_std."""
        return self.kp1_mult_hat, self.kp1_std, self.fsnc_mult_hat, self.fsnc_std

