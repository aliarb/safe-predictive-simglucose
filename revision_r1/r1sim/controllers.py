"""Controllers for the revision campaign.

Every controller implements step(t, cgm, ctx) -> insulin rate (U/min) for the next
sample period. ctx carries only deployable information (clinical therapy settings set at
construction) unless a controller is explicitly labelled as using oracle information,
in which case the runner supplies ctx["oracle"].
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict

import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.optimize import minimize

from . import model as M
from .estimators import AugmentedEKF, GPDisturbanceForecaster


# ---------------------------------------------------------------------------
# Proposed controller: EKF + GP disturbance forecast + NMPC + robust CBF filter + shield
# ---------------------------------------------------------------------------
@dataclass
class ProposedConfig:
    Ts: float = 5.0
    Np: int = 120  # prediction horizon for the cost (min)
    block1: int = 30  # first move-blocking interval (min)
    levels: tuple = (0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10)  # x basal
    G_ref: float = 120.0
    w_below: float = 3.0
    r_u: float = 2.0
    r_du: float = 1.0
    # robust discrete-time CBF on G >= G_min with suspension backup
    use_cbf: bool = True
    G_min: float = 70.0
    gamma: float = 0.3  # per Ts
    T_b: int = 240  # backup horizon (min)
    terminal: bool = True  # terminal condition G_lo(T_b) >= G_min + delta_T
    delta_T: float = 20.0  # from scripts/terminal_margin.py (sampled offline check)
    k_sigma: float = 2.0
    d_min: float = -0.5  # assumed excursion bound below baseline (mg/kg/min)
    d_max: float = 8.0
    T_d: int = 120  # assumed maximum duration of a negative excursion (min)
    cbf_bound: str = "gp"  # gp: GP band within the assumed set; set: constant d_min (nested by construction);
    # gp_cap: GP band capped at min(m, 0); gp_tight: GP band capped at d_min, so the GP can only
    # make the envelope more conservative than the constant set
    # GP forecaster
    gp_mode: str = "gp"  # gp | hold | zero
    ell: float = 60.0
    sf: float = 1.5
    sn: float = 0.5
    window: float = 120.0
    tau_m: float = 360.0
    # EKF
    q_d: float = 0.1
    r_cgm: float = 10.0
    # event-triggered shield
    shield: bool = True
    shield_sigma: bool = True  # False: GP-mean-only trigger
    pulse_cbf_gate: bool = True
    LBWC: float = 80.0
    UBWC: float = 180.0
    H_e: int = 30
    T_s: float = 20.0
    T_c: float = 60.0
    slope_min: float = 1.0  # mg/dL/min
    bmax_frac: float = 0.05  # of TDI per pulse
    mode_policy: str = "independent"  # independent | oracle | detected
    act_LBWC: float = 95.0
    stress_UBWC: float = 160.0
    det_theta_a: float = 0.25
    det_theta_s: float = 0.25
    det_meal_cap: float = 2.0
    det_stress_min: float = 60.0
    # failures
    fail_prob: float = 0.0
    seed: int = 0

    def to_dict(self):
        return asdict(self)


class ProposedController:
    name = "proposed"
    uses_oracle = False

    def __init__(self, p_model: dict, clinical: dict, cfg: ProposedConfig, g0: float):
        self.p = p_model
        self.clin = clinical
        self.cfg = cfg
        self.basal = clinical["basal"]
        self.ekf = AugmentedEKF(p_model, Ts=cfg.Ts, q_d=cfg.q_d, r_cgm=cfg.r_cgm, g0=g0)
        self.gp = GPDisturbanceForecaster(cfg.ell, cfg.sf, cfg.sn, cfg.window, cfg.tau_m, cfg.Ts, cfg.gp_mode)
        self.levels = np.asarray(cfg.levels, float) * self.basal
        self.u_prev = self.basal
        self.u_nmpc_prev = self.basal
        self.suspend_until = -1.0
        self.last_pulse = -1e9
        self.rng = np.random.default_rng(cfg.seed + 7919)
        self.first = True
        self._e_hist = []
        self.uses_oracle = cfg.mode_policy == "oracle"

    # -- prediction helpers ------------------------------------------------
    def _profiles(self, d_lo, d_mu, d_hi):
        """Assumed disturbance set: excursions below the slow baseline min(m, 0) are bounded
        by |d_min| and last at most T_d minutes; d never exceeds d_max."""
        c = self.cfg
        if c.cbf_bound == "set":
            lo = np.full_like(d_lo, c.d_min)
            return lo, np.clip(d_mu, c.d_min, c.d_max), np.clip(d_hi, c.d_min, c.d_max)
        base = 0.0 if self.gp.mode == "zero" else min(self.gp.m, 0.0)
        floor = base + c.d_min
        lo = np.clip(d_lo, floor, base if c.cbf_bound == "gp_cap" else c.d_max)
        lo[int(c.T_d):] = np.maximum(lo[int(c.T_d):], base)
        if c.cbf_bound == "gp_tight":
            lo = np.minimum(lo, c.d_min)
        return lo, np.clip(d_mu, floor, c.d_max), np.clip(d_hi, floor, c.d_max)

    def _backup_feasible(self, x, cands, d_lo):
        """Robust discrete CBF along the suspension backup: u=cand for Ts, then 0."""
        c = self.cfg
        T = c.T_b
        U = np.zeros((T, len(cands)))
        U[: int(c.Ts)] = cands[None, :]
        G = M.simulate(x, U, d_lo[:T, None] * np.ones((1, len(cands))), self.p)
        h = G[:: int(c.Ts)] - c.G_min
        ok = np.all(h[1:] >= (1.0 - c.gamma) * h[:-1] - 1e-6, axis=0)
        if c.terminal:
            ok &= h[-1] >= c.delta_T
        return ok, G

    def _u0_max(self, x, d_lo):
        if not self.cfg.use_cbf:
            return self.levels[-1], False
        ok, _ = self._backup_feasible(x, self.levels, d_lo)
        if not ok[0]:
            return 0.0, True
        bad = np.where(~ok)[0]
        if len(bad) == 0:
            return self.levels[-1], False
        i = bad[0] - 1
        lo, hi = self.levels[i], self.levels[i + 1]
        fine = np.linspace(lo, hi, 9)[1:-1]
        okf, _ = self._backup_feasible(x, fine, d_lo)
        best = lo
        for v, o in zip(fine, okf):
            if o:
                best = v
            else:
                break
        return best, False

    def _nmpc(self, x, d_mu, u0_max):
        c = self.cfg
        u0s = self.levels[self.levels <= u0_max + 1e-12]
        if u0_max - u0s[-1] > 1e-9:
            u0s = np.append(u0s, u0_max)
        u1s = self.levels
        U0, U1 = np.meshgrid(u0s, u1s, indexing="ij")
        U0 = U0.ravel()
        U1 = U1.ravel()
        U = np.empty((c.Np, len(U0)))
        U[: c.block1] = U0[None, :]
        U[c.block1:] = U1[None, :]
        G = M.simulate(x, U, d_mu[: c.Np, None] * np.ones((1, len(U0))), self.p)
        Gn = G[int(c.Ts):: int(c.Ts)]
        e = Gn - c.G_ref
        Jg = np.sum(np.where(e > 0, e ** 2, c.w_below * e ** 2), axis=0) / 100.0
        b = self.basal
        Ju = c.r_u * (c.block1 * ((U0 - b) / b) ** 2 + (c.Np - c.block1) * ((U1 - b) / b) ** 2) / c.Np
        Jdu = c.r_du * ((U0 - self.u_nmpc_prev) / b) ** 2
        J = Jg + Ju + Jdu
        k = int(np.argmin(J))
        return U0[k], U1[k], G[:, k]

    def _forecast_band(self, x, u0, u1, d_lo, d_mu, d_hi):
        c = self.cfg
        H = max(c.H_e, 60)
        U = np.where(np.arange(H) < c.block1, u0, u1)[:, None] * np.ones((1, 3))
        D = np.stack([d_lo[:H], d_mu[:H], d_hi[:H]], axis=1)
        G = M.simulate(x, U, D, self.p)
        return G  # (H+1, 3): lo, mu, hi

    def _detect_mode(self, t):
        c = self.cfg
        e = self.ekf.d - self.gp.m
        self._e_hist.append((t, e))
        self._e_hist = [(tt, ee) for tt, ee in self._e_hist if tt > t - max(c.det_stress_min, 15) - 1e-9]
        recent = [ee for tt, ee in self._e_hist if tt > t - 10 - 1e-9]
        if len(recent) >= 2 and all(ee < -c.det_theta_a for ee in recent):
            return "activity"
        span = [ee for tt, ee in self._e_hist]
        if (len(span) >= int(c.det_stress_min / c.Ts) and all(c.det_theta_s < ee < c.det_meal_cap for ee in span)):
            return "stress"
        return "normal"

    # -- main step ---------------------------------------------------------
    def step(self, t: float, cgm: float, ctx: dict) -> tuple:
        c = self.cfg
        t0 = time.perf_counter()
        if not self.first:
            self.ekf.predict(self.u_prev)
        self.first = False
        self.ekf.update(cgm)
        self.gp.add(t, self.ekf.d)
        mu, sig = self.gp.forecast(c.T_b)
        ks = c.k_sigma
        d_lo, d_mu, d_hi = self._profiles(mu - ks * sig, mu, mu + ks * sig)
        x = self.ekf.x
        u0_max, cbf_infeasible = self._u0_max(x, d_lo)
        failed = self.rng.random() < c.fail_prob
        if failed:
            ok_prev, _ = self._backup_feasible(x, np.array([self.u_nmpc_prev]), d_lo) if c.use_cbf else (np.array([True]), None)
            u_nmpc = self.u_nmpc_prev if ok_prev[0] else 0.0
            u1 = u_nmpc
        else:
            u_nmpc, u1, _ = self._nmpc(x, d_mu, u0_max)
        self.u_nmpc_prev = u_nmpc
        u = u_nmpc
        # shield
        trig_s = trig_p = trunc = False
        pulse_U = 0.0
        if c.mode_policy == "oracle":
            mode = ctx.get("oracle", {}).get("zone", "normal")
        elif c.mode_policy == "detected":
            mode = self._detect_mode(t)
        else:
            mode = "normal"
        band = self._forecast_band(x, u_nmpc, u1, d_lo, d_mu, d_hi)
        if c.shield:
            LB = c.act_LBWC if mode == "activity" else c.LBWC
            UB = c.stress_UBWC if mode == "stress" else c.UBWC
            He = c.H_e
            g_lo = band[: He + 1, 0] if c.shield_sigma else band[: He + 1, 1]
            g_hi = band[: He + 1, 2] if c.shield_sigma else band[: He + 1, 1]
            if np.min(g_lo) < LB:
                if t >= self.suspend_until:
                    trig_s = True
                self.suspend_until = max(self.suspend_until, t + c.T_s)
            if t < self.suspend_until:
                u = 0.0
            else:
                slope = float(M.rhs(x, u_nmpc, 0.0, self.p, 0.0, d_mu[0])[12] / self.p["Vg"])
                if (mode != "activity" and np.max(g_hi) > UB and slope > c.slope_min
                        and t - self.last_pulse >= c.T_c):
                    iob = max(self.ekf.iob_units(), 0.0)
                    B = (band[He, 1] - c.G_ref) / self.clin["CF"] - iob
                    B = float(np.clip(B, 0.0, c.bmax_frac * self.clin["TDI"]))
                    if B > 0:
                        u_req = u_nmpc + B / c.Ts
                        if c.pulse_cbf_gate and c.use_cbf and u_req > u0_max:
                            if u0_max < u_req:
                                ok_req, _ = self._backup_feasible(x, np.array([u_req]), d_lo)
                                if not ok_req[0]:
                                    trunc = True
                                    u_req = max(u0_max, u_nmpc)
                        pulse_U = (u_req - u_nmpc) * c.Ts
                        if pulse_U > 1e-9:
                            trig_p = True
                            self.last_pulse = t
                        u = u_req
        u = float(max(u, 0.0))
        self.u_prev = u
        diag = dict(
            g_hat=self.ekf.glucose, d_hat=self.ekf.d, d_mu0=float(mu[0]), d_sig0=float(sig[0]),
            u_nmpc=float(u_nmpc), u0_max=float(u0_max), cbf_infeasible=bool(cbf_infeasible), solver_fail=bool(failed),
            trig_suspend=bool(trig_s), trig_pulse=bool(trig_p), pulse_U=float(pulse_U), pulse_trunc=bool(trunc),
            suspended=bool(t < self.suspend_until), mode=mode, iob=self.ekf.iob_units(),
            f30_lo=float(band[30, 0]), f30_mu=float(band[30, 1]), f30_hi=float(band[30, 2]),
            f60_lo=float(band[60, 0]), f60_mu=float(band[60, 1]), f60_hi=float(band[60, 2]),
            solve_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return u, diag


# ---------------------------------------------------------------------------
# Zone-MPC benchmark (Gondhalekar, Dassau, Doyle, Automatica 2016)
# ---------------------------------------------------------------------------
def _iob_curve(dia_h: float, T: float = 5.0, n: int = 96) -> np.ndarray:
    """Approximation of the 2/4/6/8 h IOB decay curves (published only as a figure).

    Exponential insulin-activity IOB curve (as used in OpenAPS) with duration dia_h and
    peak time tp = min(75 min, 0.4 dia). Labelled as an approximation in the manuscript.
    """
    td = dia_h * 60.0
    tp = min(75.0, 0.4 * td)
    tau = tp * (1 - tp / td) / (1 - 2 * tp / td)
    a = 2 * tau / td
    S = 1 / (1 - a + (1 + a) * np.exp(-td / tau))
    t = np.arange(n) * T
    iob = 1 - S * (1 - a) * ((t ** 2 / (tau * td * (1 - a)) - t / tau - 1) * np.exp(-t / tau) + 1)
    iob[t >= td] = 0.0
    return np.clip(iob, 0.0, 1.0)


class ZoneMPC:
    name = "zone_mpc"
    uses_oracle = False

    def __init__(self, clinical: dict, Ts: float = 5.0):
        assert Ts == 5.0
        self.T = Ts
        self.clin = clinical
        p1, p2, F = 0.98, 0.965, 1.5
        c = -60.0 * (1 - p1) * (1 - p2) ** 2
        self.A = np.array([[p1 + 2 * p2, -2 * p1 * p2 - p2 ** 2, p1 * p2 ** 2], [1, 0, 0], [0, 1, 0]], float)
        self.B = 1800.0 * F * c / clinical["TDI"] * np.array([1.0, 0, 0])
        self.C = np.array([0, 0, 1.0])
        P = solve_discrete_are(self.A.T, self.C[:, None], np.eye(3), np.array([[1000.0]]))
        self.L = P @ self.C / (self.C @ P @ self.C + 1000.0)
        self.ys = 110.0
        self.Ny, self.Nu, self.Rh, self.Rc = 9, 5, 7000.0, 100.0
        self.basalT = clinical["basal"] * Ts  # U per step
        self.x = np.zeros(3)
        self.u_last = 0.0
        self.first = True
        self.hist = np.zeros(96)  # linearized infusion history, most recent first
        self.curves = {h: _iob_curve(h) for h in (2, 4, 6, 8)}
        # prediction matrices
        Phi = np.zeros((self.Ny, 3))
        Gam = np.zeros((self.Ny, self.Nu))
        Ak = np.eye(3)
        for k in range(1, self.Ny + 1):
            Ak = self.A @ Ak
            Phi[k - 1] = self.C @ Ak
            for j in range(min(k, self.Nu)):
                Gam[k - 1, j] = self.C @ np.linalg.matrix_power(self.A, k - 1 - j) @ self.B
        self.Phi, self.Gam = Phi, Gam

    @staticmethod
    def _lam(h):
        t1, t2, t3, t4 = 4.0, 6.0, 22.0, 24.0
        if t1 <= h < t2:
            return 0.5 * np.cos(np.pi * (h - t1) / (t2 - t1)) + 0.5
        if t2 <= h < t3:
            return 0.0
        if t3 <= h < t4:
            return 0.5 * np.cos(np.pi * (1 + (h - t3) / (t4 - t3))) + 0.5
        return 1.0

    def step(self, t: float, cgm: float, ctx: dict) -> tuple:
        t0 = time.perf_counter()
        y = cgm - self.ys
        if self.first:
            self.x = np.full(3, y)
            self.first = False
        else:
            self.x = self.A @ self.x + self.B * self.u_last
        self.x = self.x + self.L * (y - self.C @ self.x)
        hod = lambda k: ((t + k * self.T) / 60.0) % 24.0
        zhi = np.array([140 + self._lam(hod(k)) * 30 for k in range(1, self.Ny + 1)]) - self.ys
        zlo = np.array([80 + self._lam(hod(k)) * 30 for k in range(1, self.Ny + 1)]) - self.ys
        ubar = np.array([25.0 if 4.0 <= hod(k) <= 22.0 else 1.8 * self.basalT for k in range(self.Nu)])
        if cgm > 300:
            th = self.curves[2]
        elif cgm > 200:
            th = self.curves[4]
        elif cgm > 140:
            th = self.curves[6]
        else:
            th = self.curves[8]
        Gamma = (cgm - self.ys) / self.clin["CF"]
        Theta = float(th @ self.hist)
        u_iob = max(Gamma - Theta, 0.0)
        lb = np.full(self.Nu, -self.basalT)
        ub = np.minimum(ubar - self.basalT, u_iob)
        ub = np.maximum(ub, lb)
        yf = self.Phi @ self.x

        def f(u):
            yp = yf + self.Gam @ u
            z = np.where(yp > zhi, yp - zhi, np.where(yp < zlo, yp - zlo, 0.0))
            uh = np.maximum(u, 0)
            uc = np.minimum(u, 0)
            J = z @ z + self.Rh * uh @ uh + self.Rc * uc @ uc
            g = 2 * self.Gam.T @ z + 2 * self.Rh * uh + 2 * self.Rc * uc
            return J, g

        res = minimize(f, np.zeros(self.Nu), jac=True, method="L-BFGS-B", bounds=list(zip(lb, ub)))
        u0 = float(np.clip(res.x[0], lb[0], ub[0]))
        self.u_last = u0
        self.hist = np.roll(self.hist, 1)
        self.hist[0] = u0
        rate = (u0 + self.basalT) / self.T
        diag = dict(u_iob=u_iob, theta=Theta, solver_fail=not res.success, solve_ms=(time.perf_counter() - t0) * 1000)
        return max(rate, 0.0), diag


# ---------------------------------------------------------------------------
# PID with basal feed-forward and TDI-scaled gains
# ---------------------------------------------------------------------------
class PIDBasal:
    name = "pid"
    uses_oracle = False
    TDI_REF = None

    def __init__(self, clinical: dict, tdi_ref: float, Ts: float = 5.0, target: float = 120.0,
                 kp: float = 0.001, ki: float = 1e-5, kd: float = 0.001):
        s = clinical["TDI"] / tdi_ref
        self.kp, self.ki, self.kd = kp * s, ki * s, kd * s
        self.basal = clinical["basal"]
        self.target = target
        self.Ts = Ts
        self.integ = 0.0
        self.prev = None
        self.umax = 30.0 / 60.0

    def step(self, t, cgm, ctx):
        e = cgm - self.target
        de = 0.0 if self.prev is None else (cgm - self.prev) / self.Ts
        self.prev = cgm
        integ_new = self.integ + e * self.Ts
        u = self.basal + self.kp * e + self.ki * integ_new + self.kd * de
        if 0.0 < u < self.umax:
            self.integ = integ_new  # conditional integration (anti-windup)
        return float(np.clip(u, 0.0, self.umax)), {}


# ---------------------------------------------------------------------------
# Basal-bolus with announced meals (oracle reference)
# ---------------------------------------------------------------------------
class BasalBolusAnnounced:
    name = "bb_oracle"
    uses_oracle = True

    def __init__(self, clinical: dict, Ts: float = 5.0, target: float = 140.0):
        self.clin = clinical
        self.Ts = Ts
        self.target = target

    def step(self, t, cgm, ctx):
        cho = ctx.get("oracle", {}).get("meal_g", 0.0)
        u = self.clin["basal"]
        if cho > 0:
            bolus = cho / self.clin["CR"] + (cgm > 150) * (cgm - self.target) / self.clin["CF"]
            u += max(bolus, 0.0) / self.Ts
        return u, {}
