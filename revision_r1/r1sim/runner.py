"""Closed-loop runner.

Plant: simglucose T1DPatient (original ODE, dopri5, 1-min steps) with time-varying parameter
modifiers. Sensor: simglucose CGMNoise with GuardianRT parameters (5-min sampling).
Pump: 0.05 U resolution with carry-over, optional multiplicative error and occlusion.
Controllers receive CGM and time; ctx["oracle"] is filled only for oracle-labelled ones.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from simglucose.patient.t1dpatient import T1DPatient, Action
from simglucose.sensor.noise_gen import CGMNoise

from . import model as M
from . import scenarios as S
from . import metrics as MT
from .controllers import ProposedConfig, ProposedController, ZoneMPC, PIDBasal, BasalBolusAnnounced

TS = 5.0
WARMUP_MIN = 360  # evaluation starts at 06:00 of day 1
_sp = pd.read_csv(M.ROOT / "simglucose" / "params" / "sensor_params.csv")
SENSOR = _sp.loc[_sp.Name == "GuardianRT"].squeeze()


def clinical_of(p: dict) -> dict:
    return dict(basal=p["basal"], CF=p["CF"], CR=p["CR"], TDI=p["TDI"], BW=p["BW"])


def controller_model(subject: str, kind: str) -> dict:
    """Model inside the proposed controller. 'true': subject's own parameters; 'pop':
    leave-one-out mean of the subject's age group (body weight and basal kept); 'isensXX':
    insulin-action parameters (Vmx, kp3) scaled by XX/100."""
    p = M.load_params(subject)
    if kind == "true":
        return p
    if kind == "pop":
        grp = S.age_group(subject)
        ps = [M.load_params(n) for n in M.all_patient_names() if n.startswith(grp) and n != subject]
        q = dict(p)
        for k in M.PARAM_KEYS:
            if k not in ("BW", "u2ss"):
                q[k] = float(np.mean([pp[k] for pp in ps]))
        q["x0"] = np.mean([pp["x0"] for pp in ps], axis=0)
        return q
    if kind.startswith("isens"):
        f = int(kind[5:]) / 100.0
        q = dict(p)
        q["Vmx"] *= f
        q["kp3"] *= f
        return q
    raise ValueError(kind)


def build_controller(spec: dict, subject: str, g0: float, tdi_ref: float, seed: int):
    p = M.load_params(subject)
    clin = clinical_of(p)
    typ = spec["type"]
    if typ == "proposed":
        cfg = ProposedConfig(**{**spec.get("cfg", {}), "seed": seed})
        return ProposedController(controller_model(subject, spec.get("model", "true")), clin, cfg, g0)
    if typ == "zone_mpc":
        return ZoneMPC(clin)
    if typ == "pid":
        k = spec.get("cfg", {}).get("scale", 1.0)
        return PIDBasal(clin, tdi_ref, kp=0.001 * k, ki=1e-5 * k, kd=0.001 * k)
    if typ == "bb_oracle":
        return BasalBolusAnnounced(clin)
    raise ValueError(typ)


def run(subject: str, scenario: dict, spec: dict, seed: int, perturb: dict | None = None,
        tdi_ref: float | None = None) -> tuple:
    perturb = perturb or {}
    rng = np.random.default_rng(seed * 7 + 13)
    params = pd.read_csv(M.PARAM_FILE)
    prow = params.loc[params.Name == subject].squeeze()
    patient = T1DPatient(prow, random_init_bg=True, seed=seed)
    noise = CGMNoise(SENSOR, seed=seed + 1000)
    T = int(scenario["days"] * 1440)
    meals = {}
    for tm, g in scenario["meals"]:
        meals[int(tm)] = meals.get(int(tm), 0.0) + float(g)
    if tdi_ref is None:
        tdi_ref = M.load_params("adolescent#001")["TDI"]
    drift = perturb.get("cgm_drift", 0.0)
    spike_p = perturb.get("cgm_spike_p", 0.0)
    comp = perturb.get("cgm_compression", [])
    pump_sd = perturb.get("pump_sd", 0.0)
    pump_bias = perturb.get("pump_bias", 0.0)
    occl = perturb.get("occlusion", [])

    bg = np.empty(T + 1)
    rows = []
    ctrl = None
    carry = 0.0
    rate = 0.0
    for t in range(T):
        g_true = float(patient.observation.Gsub)
        bg[t] = g_true
        mods, zone = S.mods_at(scenario, t)
        if t % int(TS) == 0:
            cgm = g_true + float(next(noise))
            cgm *= 1.0 + drift * t / T
            if spike_p and rng.random() < spike_p:
                cgm += rng.choice([-1, 1]) * rng.uniform(40, 80)
            for a, dur, depth in comp:
                if a <= t < a + dur:
                    cgm -= depth
            cgm = float(np.clip(cgm, 39.0, 600.0))
            meal_g = sum(meals.get(tt, 0.0) for tt in range(t, t + int(TS)))
            if ctrl is None:
                ctrl = build_controller(spec, subject, cgm, tdi_ref, seed)
            ctx = {"oracle": {"meal_g": meal_g, "zone": zone}} if getattr(ctrl, "uses_oracle", False) else {}
            w0 = time.perf_counter()
            u_cmd, diag = ctrl.step(float(t), cgm, ctx)
            wall = (time.perf_counter() - w0) * 1000
            amount = min(max(u_cmd, 0.0) * TS, 15.0) + carry
            delivered = 0.05 * np.floor(amount / 0.05 + 1e-9)
            carry = amount - delivered
            if pump_sd or pump_bias:
                delivered *= max(0.0, 1.0 + pump_bias + pump_sd * rng.standard_normal())
            if any(a <= t < a + d for a, d in occl):
                delivered = 0.0
            rate = delivered / TS
            row = dict(t=t, bg=g_true, cgm=cgm, u_cmd=u_cmd, delivered_U=delivered, meal_g=meal_g, zone=zone,
                       wall_ms=wall)
            row.update(diag)
            rows.append(row)
        patient.step(Action(CHO=meals.get(t, 0.0), insulin=rate), param_mods=mods or None)
    bg[T] = float(patient.observation.Gsub)
    steps = pd.DataFrame(rows)
    ev = bg[WARMUP_MIN:T]
    res = dict(subject=subject, scenario=scenario["kind"], seed=seed, controller=spec["name"])
    res.update(MT.glucose_metrics(ev))
    res.update(MT.control_metrics(steps, WARMUP_MIN))
    res.update(MT.forecast_metrics(steps, bg, WARMUP_MIN))
    res.update(MT.mode_detection_metrics(steps, WARMUP_MIN))
    return res, steps, bg


def run_and_save(job: dict, out_root: Path) -> dict:
    out = Path(out_root) / job["id"]
    summ = out / "summary.json"
    if summ.exists():
        return json.loads(summ.read_text())
    out.mkdir(parents=True, exist_ok=True)
    sc = S.make_scenario(job["scenario"], job["seed"], job["subject"], job.get("days", 3))
    t0 = time.time()
    res, steps, bg = run(job["subject"], sc, job["spec"], job["seed"], job.get("perturb"))
    res["wall_s"] = time.time() - t0
    res["job"] = job
    steps.to_csv(out / "steps.csv.gz", index=False, compression="gzip")
    np.save(out / "bg_1min.npy", bg.astype(np.float32))
    (out / "scenario.json").write_text(json.dumps(sc, default=float))
    summ.write_text(json.dumps(res, default=float, indent=1))
    return res
