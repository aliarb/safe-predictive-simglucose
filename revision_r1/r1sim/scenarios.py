"""Randomized scenario generator (fixed before any evaluation run).

A scenario depends only on (kind, seed); the same seed gives the same timing for every
subject, and meal sizes are scaled by age group. Times are minutes from 00:00 of day 1.
"""
from __future__ import annotations

import numpy as np

MEAL_SCALE = {"child": 0.6, "adolescent": 0.85, "adult": 1.0}
ACT_MODS = {"Fsnc_mult": 1.35, "p2u_mult": 1.2, "kp1_mult": 0.95}
STRESS_MODS = {"kp1_mult": 1.2, "p2u_mult": 0.85}
ACT_MODS_OOB = {"Fsnc_mult": 2.0, "p2u_mult": 1.6, "kp1_mult": 0.9}
STRESS_MODS_OOB = {"kp1_mult": 1.5, "p2u_mult": 0.6}


def _r5(x):
    return int(5 * round(x / 5.0))


def age_group(subject: str) -> str:
    return subject.split("#")[0]


def make_scenario(kind: str, seed: int, subject: str, days: int = 3) -> dict:
    """kind: meals | mixed | oob | close_meals | drift."""
    rng = np.random.default_rng(10_000 + seed)
    s = MEAL_SCALE[age_group(subject)]
    meals, windows = [], []
    for d in range(days):
        o = d * 1440
        meals.append((o + _r5(420 + rng.uniform(-30, 30)), s * rng.uniform(40, 60)))
        lunch_t = o + _r5(750 + rng.uniform(-30, 30))
        meals.append((lunch_t, s * rng.uniform(60, 80)))
        if rng.random() < 0.5:
            meals.append((o + _r5(930 + rng.uniform(-30, 30)), s * rng.uniform(10, 20)))
        meals.append((o + _r5(1110 + rng.uniform(-30, 30)), s * rng.uniform(60, 90)))
        if kind in ("mixed", "oob"):
            if rng.random() < 0.5:
                a0 = o + _r5(rng.uniform(540, 660))
            else:
                a0 = o + _r5(rng.uniform(960, 1050))
            a1 = a0 + _r5(rng.uniform(45, 90))
            s0 = o + _r5(rng.uniform(780, 1200))
            s1 = s0 + _r5(rng.uniform(180, 300))
            if s0 < a1 and a0 < s1:
                s0, s1 = a1 + 30, a1 + 30 + (s1 - s0)
            windows.append((a0, a1, "activity", ACT_MODS_OOB if kind == "oob" else ACT_MODS))
            windows.append((s0, s1, "stress", STRESS_MODS_OOB if kind == "oob" else STRESS_MODS))
        if kind == "close_meals":
            meals.append((lunch_t + _r5(rng.uniform(30, 60)), s * rng.uniform(30, 50)))
    if kind == "oob":
        i = min(1 + 3 * int(rng.integers(0, days)), len(meals) - 1)
        meals[i] = (meals[i][0], s * 150.0)
    meals.sort()
    sc = dict(kind=kind, seed=seed, subject=subject, days=days, meals=meals, windows=windows, drift=None)
    if kind == "drift":
        sc["drift"] = {"Vmx_mult": (1.0, 0.7)}  # insulin sensitivity falls linearly by 30%
    return sc


def mods_at(sc: dict, t: float) -> tuple:
    mods = {}
    zone = "normal"
    for a, b, kind, m in sc["windows"]:
        if a <= t < b:
            zone = kind
            for k, v in m.items():
                mods[k] = mods.get(k, 1.0) * v
    if sc.get("drift"):
        T = sc["days"] * 1440.0
        for k, (v0, v1) in sc["drift"].items():
            mods[k] = mods.get(k, 1.0) * (v0 + (v1 - v0) * t / T)
    return mods, zone
