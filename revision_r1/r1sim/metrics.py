"""Outcome metrics. Glucose metrics use the true (noise-free) subcutaneous glucose of the
simulator at 1-min resolution over the evaluation window."""
from __future__ import annotations

import numpy as np


def risk_indices(bg):
    bg = np.clip(bg, 1.0, None)
    f = 1.509 * (np.log(bg) ** 1.084 - 5.381)
    r = 10 * f ** 2
    return float(np.mean(np.where(f < 0, r, 0))), float(np.mean(np.where(f > 0, r, 0)))


def events(bg, thr, min_len=15, end_len=15):
    """Episodes of >= min_len consecutive minutes below thr; an episode ends after
    >= end_len consecutive minutes at or above thr."""
    below = np.asarray(bg) < thr
    n, i, N = 0, 0, len(below)
    while i < N:
        if not below[i]:
            i += 1
            continue
        j = i
        while j < N and below[j]:
            j += 1
        if j - i < min_len:
            i = j
            continue
        n += 1
        k = j
        while k < N:
            run = 0
            while k < N and not below[k] and run < end_len:
                run += 1
                k += 1
            if run >= end_len or k >= N:
                break
            while k < N and below[k]:
                k += 1
        i = k
    return n


def glucose_metrics(bg):
    bg = np.asarray(bg, float)
    lbgi, hbgi = risk_indices(bg)
    days = len(bg) / 1440.0
    return dict(
        TIR=100 * np.mean((bg >= 70) & (bg <= 180)),
        TITR=100 * np.mean((bg >= 70) & (bg <= 140)),
        TBR70=100 * np.mean(bg < 70), TBR54=100 * np.mean(bg < 54),
        TAR180=100 * np.mean(bg > 180), TAR250=100 * np.mean(bg > 250),
        mean=float(np.mean(bg)), SD=float(np.std(bg)), CV=100 * float(np.std(bg) / np.mean(bg)),
        min=float(np.min(bg)), max=float(np.max(bg)), LBGI=lbgi, HBGI=hbgi,
        hypo_L1_per_day=events(bg, 70) / days, hypo_L2_per_day=events(bg, 54) / days,
    )


def control_metrics(steps, t_eval0, Ts=5.0):
    s = steps[steps.t >= t_eval0]
    days = len(s) * Ts / 1440.0
    out = dict(insulin_U_per_day=float(s.delivered_U.sum() / days), max_dose_5min_U=float(s.delivered_U.max()))
    if "trig_pulse" in s:
        tp = s.t[s.trig_pulse.astype(bool)].values
        out.update(
            pulses_per_day=float(len(tp) / days),
            pulse_U_per_day=float(s.pulse_U.sum() / days),
            pulse_stacking=int(np.sum(np.diff(tp) < 120)) if len(tp) > 1 else 0,
            pulses_truncated=int(s.pulse_trunc.sum()),
            suspend_triggers_per_day=float(s.trig_suspend.sum() / days),
            suspended_pct=100 * float(s.suspended.mean()),
            cbf_infeasible_pct=100 * float(s.cbf_infeasible.mean()),
            solver_fail_n=int(s.solver_fail.sum()),
            max_iob_U=float(s.iob.max()),
        )
    if "solve_ms" in s:
        out.update(solve_ms_median=float(s.solve_ms.median()), solve_ms_p95=float(s.solve_ms.quantile(0.95)),
                   solve_ms_max=float(s.solve_ms.max()), deadline_miss_n=int((s.solve_ms > Ts * 60e3).sum()))
    return out


def forecast_metrics(steps, bg_min, t_eval0):
    """Closed-loop 30/60-min forecast error and empirical coverage of the [lo, hi] band."""
    if "f30_mu" not in steps:
        return {}
    s = steps[steps.t >= t_eval0]
    out = {}
    for h in (30, 60):
        idx = (s.t + h).astype(int).values
        ok = idx < len(bg_min)
        y = bg_min[idx[ok]]
        mu, lo, hi = (s[f"f{h}_{k}"].values[ok] for k in ("mu", "lo", "hi"))
        out[f"rmse{h}"] = float(np.sqrt(np.mean((mu - y) ** 2)))
        out[f"cover{h}"] = 100 * float(np.mean((y >= lo) & (y <= hi)))
        out[f"cover_lo{h}"] = 100 * float(np.mean(y >= lo))
        out[f"width{h}"] = float(np.mean(hi - lo))
    return out


def mode_detection_metrics(steps, t_eval0):
    if "mode" not in steps or "zone" not in steps:
        return {}
    s = steps[steps.t >= t_eval0]
    out = {}
    t = s.t.values
    for m in ("activity", "stress"):
        truth = (s.zone == m).values
        pred = (s["mode"] == m).values
        tp = np.sum(truth & pred)
        out[f"{m}_recall"] = 100 * float(tp / max(truth.sum(), 1))
        out[f"{m}_precision"] = 100 * float(tp / pred.sum()) if pred.sum() else float("nan")
        lat = []
        starts = np.where(truth & ~np.r_[False, truth[:-1]])[0]
        for i0 in starts:
            j = i0
            while j < len(truth) and truth[j]:
                if pred[j]:
                    lat.append(t[j] - t[i0])
                    break
                j += 1
        out[f"{m}_windows"] = int(len(starts))
        out[f"{m}_detected_windows"] = int(len(lat))
        out[f"{m}_latency_min"] = float(np.mean(lat)) if lat else float("nan")
    return out
