"""Vectorized copy of the simglucose T1D patient ODE (UVA/Padova 2008 structure).

The right-hand side reproduces simglucose.patient.t1dpatient.T1DPatient.model term by
term, but operates on state arrays of shape (13, B) so that B candidate input
sequences can be predicted in one pass. Parameters are plain floats.

Units follow simglucose: masses in mg/kg (glucose) and pmol/kg (insulin), time in
minutes, meal input D in g/min, insulin input in U/min (converted internally to
pmol/kg/min with 1 U = 6000 pmol).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PARAM_FILE = ROOT / "simglucose" / "params" / "vpatient_params.csv"
QUEST_FILE = ROOT / "simglucose" / "params" / "Quest.csv"

PARAM_KEYS = [
    "BW", "kabs", "kmax", "kmin", "b", "d", "Vg", "Vi", "Vmx", "Km0", "k2", "k1", "p2u",
    "m1", "m2", "m4", "m30", "ki", "kp1", "kp2", "kp3", "f", "ke1", "ke2", "Fsnc", "Vm0",
    "kd", "ksc", "ka1", "ka2", "u2ss", "Ib",
]
STATE_NAMES = ["Qsto1", "Qsto2", "Qgut", "Q1", "Q2", "Ip", "X", "I1", "I2", "Il", "S1", "S2", "Gsc"]


def load_params(name: str) -> dict:
    df = pd.read_csv(PARAM_FILE)
    row = df.loc[df.Name == name].squeeze()
    p = {k: float(row[k]) for k in PARAM_KEYS}
    p["name"] = name
    p["x0"] = np.array(row.iloc[2:15].values, dtype=float)
    q = pd.read_csv(QUEST_FILE)
    qr = q.loc[q.Name == name].squeeze()
    p["CR"] = float(qr["CR"])
    p["CF"] = float(qr["CF"])
    p["TDI"] = float(qr["TDI"])
    p["Age"] = float(qr["Age"])
    p["basal"] = p["u2ss"] * p["BW"] / 6000.0  # U/min
    return p


def all_patient_names() -> list:
    return list(pd.read_csv(PARAM_FILE).Name)


def apply_mods(p: dict, mods: dict | None) -> dict:
    if not mods:
        return p
    q = dict(p)
    for k, v in mods.items():
        if k.endswith("_mult"):
            q[k[:-5]] = q[k[:-5]] * float(v)
        elif k.endswith("_add"):
            q[k[:-4]] = q[k[:-4]] + float(v)
        else:
            q[k] = float(v)
    return q


def rhs(x: np.ndarray, insulin_u_per_min, meal_g_per_min, p: dict, Dbar: float = 0.0,
        d_q1=0.0) -> np.ndarray:
    """dx/dt for x of shape (13,) or (13, B). d_q1 adds a lumped disturbance to dQ1/dt (mg/kg/min)."""
    d = np.asarray(meal_g_per_min, dtype=float) * 1000.0
    ins = np.asarray(insulin_u_per_min, dtype=float) * 6000.0 / p["BW"]
    dx = np.zeros_like(x, dtype=float)
    qsto = x[0] + x[1]
    dx[0] = -p["kmax"] * x[0] + d
    if Dbar > 0:
        aa = 5.0 / (2.0 * Dbar * (1.0 - p["b"]))
        cc = 5.0 / (2.0 * Dbar * p["d"])
        kgut = p["kmin"] + (p["kmax"] - p["kmin"]) / 2.0 * (
            np.tanh(aa * (qsto - p["b"] * Dbar)) - np.tanh(cc * (qsto - p["d"] * Dbar)) + 2.0)
    else:
        kgut = p["kmax"]
    dx[1] = p["kmax"] * x[0] - x[1] * kgut
    dx[2] = kgut * x[1] - p["kabs"] * x[2]
    Ra = p["f"] * p["kabs"] * x[2] / p["BW"]
    EGP = p["kp1"] - p["kp2"] * x[3] - p["kp3"] * x[8]
    Et = np.where(x[3] > p["ke2"], p["ke1"] * (x[3] - p["ke2"]), 0.0)
    dq1 = np.maximum(EGP, 0.0) + Ra - p["Fsnc"] - Et - p["k1"] * x[3] + p["k2"] * x[4] + d_q1
    dx[3] = (x[3] >= 0) * dq1
    Vmt = p["Vm0"] + p["Vmx"] * x[6]
    Uid = Vmt * x[4] / (p["Km0"] + x[4])
    dx[4] = (x[4] >= 0) * (-Uid + p["k1"] * x[3] - p["k2"] * x[4])
    dip = -(p["m2"] + p["m4"]) * x[5] + p["m1"] * x[9] + p["ka1"] * x[10] + p["ka2"] * x[11]
    dx[5] = (x[5] >= 0) * dip
    It = x[5] / p["Vi"]
    dx[6] = -p["p2u"] * x[6] + p["p2u"] * (It - p["Ib"])
    dx[7] = -p["ki"] * (x[7] - It)
    dx[8] = -p["ki"] * (x[8] - x[7])
    dx[9] = (x[9] >= 0) * (-(p["m1"] + p["m30"]) * x[9] + p["m2"] * x[5])
    dx[10] = (x[10] >= 0) * (ins - (p["ka1"] + p["kd"]) * x[10])
    dx[11] = (x[11] >= 0) * (p["kd"] * x[10] - p["ka2"] * x[11])
    dx[12] = (x[12] >= 0) * (-p["ksc"] * x[12] + p["ksc"] * x[3])
    return dx


def euler_step(x: np.ndarray, u, p: dict, d_q1, dt: float = 1.0) -> np.ndarray:
    """One prediction step (zero meal input). Explicit Euler, except the fast linear decay
    of liver insulin Il, which is integrated implicitly because (m1 + m30) * dt exceeds 1 for
    some subjects; this keeps the step map order-preserving (monotone)."""
    f = rhs(x, u, 0.0, p, 0.0, d_q1)
    xn = x + dt * f
    a = p["m1"] + p["m30"]
    xn[9] = (x[9] + dt * p["m2"] * x[5]) / (1.0 + dt * a)
    return np.maximum(xn, 0.0)


def glucose(x: np.ndarray, p: dict) -> np.ndarray:
    """CGM-like (subcutaneous) glucose in mg/dL, consistent with simglucose: Gsc / Vg."""
    return x[12] / p["Vg"]


def simulate_reference(x0: np.ndarray, u_profile: np.ndarray, d_profile: np.ndarray, p: dict,
                       dt: float = 1.0) -> np.ndarray:
    """Numpy version of simulate(); kept as the reference for scripts/check_kernel.py."""
    T = u_profile.shape[0]
    B = 1 if u_profile.ndim == 1 else u_profile.shape[1]
    if d_profile.ndim == 2:
        B = max(B, d_profile.shape[1])
    x = np.array(x0, dtype=float)
    if x.ndim == 1:
        x = np.repeat(x[:, None], B, axis=1)
    G = np.empty((T + 1, B))
    G[0] = glucose(x, p)
    for t in range(T):
        x = euler_step(x, u_profile[t], p, d_profile[t], dt)
        G[t + 1] = glucose(x, p)
    return G


# --- compiled prediction kernel (same arithmetic as rhs + euler_step with D = 0) -----------
_PK = ["BW", "kabs", "kmax", "Vg", "Vi", "Vmx", "Km0", "k2", "k1", "p2u", "m1", "m2", "m4", "m30",
       "ki", "kp1", "kp2", "kp3", "f", "ke1", "ke2", "Fsnc", "Vm0", "kd", "ksc", "ka1", "ka2", "Ib"]


def pvec(p: dict) -> np.ndarray:
    return np.array([p[k] for k in _PK], dtype=float)


def _advance_py(X, U, D, P, dt, G):
    (BW, kabs, kmax, Vg, Vi, Vmx, Km0, k2, k1, p2u, m1, m2, m4, m30, ki, kp1, kp2, kp3, f, ke1,
     ke2, Fsnc, Vm0, kd, ksc, ka1, ka2, Ib) = P
    T = U.shape[0]
    B = X.shape[1]
    for b in range(B):
        x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12 = (
            X[0, b], X[1, b], X[2, b], X[3, b], X[4, b], X[5, b], X[6, b], X[7, b], X[8, b],
            X[9, b], X[10, b], X[11, b], X[12, b])
        G[0, b] = x12 / Vg
        for t in range(T):
            ins = U[t, b] * 6000.0 / BW
            dx0 = -kmax * x0
            dx1 = kmax * x0 - x1 * kmax
            dx2 = kmax * x1 - kabs * x2
            Ra = f * kabs * x2 / BW
            EGP = kp1 - kp2 * x3 - kp3 * x8
            Et = ke1 * (x3 - ke2) if x3 > ke2 else 0.0
            dq1 = max(EGP, 0.0) + Ra - Fsnc - Et - k1 * x3 + k2 * x4 + D[t, b]
            dx3 = dq1 if x3 >= 0 else 0.0
            Vmt = Vm0 + Vmx * x6
            Uid = Vmt * x4 / (Km0 + x4)
            dx4 = (-Uid + k1 * x3 - k2 * x4) if x4 >= 0 else 0.0
            dip = -(m2 + m4) * x5 + m1 * x9 + ka1 * x10 + ka2 * x11
            dx5 = dip if x5 >= 0 else 0.0
            It = x5 / Vi
            dx6 = -p2u * x6 + p2u * (It - Ib)
            dx7 = -ki * (x7 - It)
            dx8 = -ki * (x8 - x7)
            dx10 = (ins - (ka1 + kd) * x10) if x10 >= 0 else 0.0
            dx11 = (kd * x10 - ka2 * x11) if x11 >= 0 else 0.0
            dx12 = (-ksc * x12 + ksc * x3) if x12 >= 0 else 0.0
            n9 = (x9 + dt * m2 * x5) / (1.0 + dt * (m1 + m30))
            x0 = max(x0 + dt * dx0, 0.0)
            x1 = max(x1 + dt * dx1, 0.0)
            x2 = max(x2 + dt * dx2, 0.0)
            x3 = max(x3 + dt * dx3, 0.0)
            x4 = max(x4 + dt * dx4, 0.0)
            x5 = max(x5 + dt * dx5, 0.0)
            x6 = max(x6 + dt * dx6, 0.0)
            x7 = max(x7 + dt * dx7, 0.0)
            x8 = max(x8 + dt * dx8, 0.0)
            x9 = max(n9, 0.0)
            x10 = max(x10 + dt * dx10, 0.0)
            x11 = max(x11 + dt * dx11, 0.0)
            x12 = max(x12 + dt * dx12, 0.0)
            G[t + 1, b] = x12 / Vg
        X[0, b], X[1, b], X[2, b], X[3, b], X[4, b], X[5, b], X[6, b] = x0, x1, x2, x3, x4, x5, x6
        X[7, b], X[8, b], X[9, b], X[10, b], X[11, b], X[12, b] = x7, x8, x9, x10, x11, x12


try:
    import numba as _nb
    _advance = _nb.njit(cache=True)(_advance_py)
except ImportError:  # pragma: no cover
    _advance = _advance_py


def advance(x0: np.ndarray, u_profile, d_profile, p: dict, dt: float = 1.0):
    """Propagate (13, B) states over T steps; returns (final states (13, B), glucose (T+1, B))."""
    x = np.array(x0, dtype=float)
    U = np.atleast_1d(np.asarray(u_profile, dtype=float))
    Dd = np.atleast_1d(np.asarray(d_profile, dtype=float))
    T = U.shape[0]
    B = max(1 if x.ndim == 1 else x.shape[1], 1 if U.ndim == 1 else U.shape[1],
            1 if Dd.ndim == 1 else Dd.shape[1])
    if x.ndim == 1:
        x = np.repeat(x[:, None], B, axis=1)
    U = np.ascontiguousarray(np.broadcast_to(U.reshape(T, -1), (T, B)))
    Dd = np.ascontiguousarray(np.broadcast_to(Dd.reshape(T, -1), (T, B)))
    x = np.ascontiguousarray(x)
    G = np.empty((T + 1, B))
    _advance(x, U, Dd, pvec(p), float(dt), G)
    return x, G


def simulate(x0: np.ndarray, u_profile: np.ndarray, d_profile: np.ndarray, p: dict,
             dt: float = 1.0) -> np.ndarray:
    """Explicit-Euler prediction with zero meal input (implicit step for Il, see euler_step).

    x0: (13,) or (13, B); u_profile: (T,) or (T, B) insulin in U/min per minute step;
    d_profile: (T,) or (T, B) lumped disturbance on dQ1 (mg/kg/min).
    Returns glucose (mg/dL) at each minute, shape (T+1, B).
    """
    return advance(x0, u_profile, d_profile, p, dt)[1]
