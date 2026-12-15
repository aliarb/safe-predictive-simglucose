"""Experiment definitions (pre-specified). Tuning uses only TUNE_SUBJ and TUNE_SEEDS;
evaluation uses only EVAL_SUBJ and EVAL_SEEDS."""
from __future__ import annotations

import json
import os
from pathlib import Path

from . import model as M
from .controllers import ProposedConfig

TUNE_SUBJ = ["adolescent#001", "adult#001", "child#001"]
EVAL_SUBJ = [n for n in M.all_patient_names() if n not in TUNE_SUBJ]
SENS_SUBJ = [f"{g}#{i:03d}" for g in ("adolescent", "adult", "child") for i in (2, 5, 8)]
TUNE_SEEDS = [100, 101]
EVAL_SEEDS = [0, 1, 2]
_VER = os.environ.get("R1_VER", "")
SELECTED = Path(__file__).resolve().parents[1] / "configs" / f"selected_config{'_' + _VER if _VER else ''}.json"


def selected_cfg() -> dict:
    return json.loads(SELECTED.read_text()) if SELECTED.exists() else {}


def _job(name, spec, subject, scenario, seed, days=3, perturb=None, tag=""):
    jid = f"{tag or name}/{scenario}/{subject.replace('#', '')}_s{seed}"
    return dict(id=jid, spec=dict(spec, name=name), subject=subject, scenario=scenario, seed=seed, days=days,
                perturb=perturb or {})


def prop(cfg=None, model="true"):
    return dict(type="proposed", cfg={**selected_cfg(), **(cfg or {})}, model=model)


def exp_tune_ekf():
    jobs = []
    for q in (0.05, 0.1, 0.2, 0.4):
        for s in TUNE_SUBJ:
            for sc in ("meals", "mixed"):
                for sd in TUNE_SEEDS:
                    jobs.append(_job(f"qd{q}", dict(type="proposed", cfg={"q_d": q}),
                                     s, sc, sd))
    return jobs


def exp_tune_cbf():
    jobs = []
    for g in (0.1, 0.3, 0.5):
        for dm in (-0.25, -0.5):
            for ks in (1.0, 2.0):
                name = f"g{g}_dmin{dm}_k{ks}"
                for s in TUNE_SUBJ:
                    for sc in ("meals", "mixed"):
                        for sd in TUNE_SEEDS:
                            jobs.append(_job(name, prop({"gamma": g, "d_min": dm, "k_sigma": ks}), s, sc, sd))
    return jobs


def exp_tune_shield():
    jobs = []
    for ub in (160, 180, 200):
        for bf in (0.05, 0.1):
            for sm in (1.0,):
                name = f"ub{ub}_b{bf}_sl{sm}"
                for s in TUNE_SUBJ:
                    for sc in ("meals", "mixed"):
                        for sd in TUNE_SEEDS:
                            jobs.append(_job(name, prop({"UBWC": ub, "bmax_frac": bf, "slope_min": sm}), s, sc, sd))
    return jobs


def exp_tune_pid():
    jobs = []
    for k in (0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 1.0):
        for s in TUNE_SUBJ:
            for sc in ("meals", "mixed"):
                for sd in TUNE_SEEDS:
                    jobs.append(_job(f"pid{k}", dict(type="pid", cfg={"scale": k}), s, sc, sd))
    return jobs


def pid_spec():
    p = Path(__file__).resolve().parents[1] / "configs" / "selected_pid.json"
    return dict(type="pid", cfg=json.loads(p.read_text()) if p.exists() else {"scale": 0.2})


def exp_main():
    ctrls = {"proposed": prop(), "zone_mpc": dict(type="zone_mpc"), "pid": pid_spec(),
             "bb_oracle": dict(type="bb_oracle")}
    return [_job(n, sp, s, sc, sd) for n, sp in ctrls.items() for s in EVAL_SUBJ
            for sc in ("meals", "mixed") for sd in EVAL_SEEDS]


ABLATIONS = {
    "abl_no_cbf": {"use_cbf": False},
    "abl_cbf_set": {"cbf_bound": "set"},
    "abl_cbf_gp": {"cbf_bound": "gp"},
    "abl_gp_zero": {"gp_mode": "zero"},
    "abl_gp_hold": {"gp_mode": "hold"},
    "abl_k0": {"k_sigma": 0.0},
    "abl_no_shield": {"shield": False},
    "abl_shield_mean": {"shield_sigma": False},
    "abl_no_pulse_gate": {"pulse_cbf_gate": False},
    "mode_oracle": {"mode_policy": "oracle"},
    "mode_detected": {"mode_policy": "detected"},
}


def exp_ablation():
    return [_job(n, prop(c), s, sc, 0) for n, c in ABLATIONS.items() for s in EVAL_SUBJ
            for sc in ("meals", "mixed")]


SWEEPS = {
    "ell": [15, 30, 60, 120], "window": [30, 60, 120, 240], "k_sigma": [0.0, 1.0, 2.0, 3.0],
    "T_c": [0, 15, 30, 60, 120], "LBWC": [75, 80, 90], "UBWC": [160, 180, 200], "gamma": [0.1, 0.3, 0.5, 1.0],
}
GRID_KS, GRID_TC = (0.0, 1.0, 2.0, 3.0), (0, 30, 60, 120)


def sens_name(k, v):
    """Settings equal to the selected configuration map to the shared 'sens_default' run."""
    d = ProposedConfig().to_dict() | selected_cfg()
    return "sens_default" if float(d[k]) == float(v) else f"sens_{k}_{v}"


def exp_sensitivity():
    jobs = {}
    for k, vals in SWEEPS.items():
        for v in vals:
            for s in SENS_SUBJ:
                j = _job(sens_name(k, v), prop({k: v}), s, "mixed", 0)
                jobs[j["id"]] = j
    for ks in GRID_KS:
        for tc in GRID_TC:
            if sens_name("k_sigma", ks) != "sens_default" and sens_name("T_c", tc) != "sens_default":
                for s in SENS_SUBJ:
                    j = _job(f"grid_k{ks}_tc{tc}", prop({"k_sigma": ks, "T_c": tc}), s, "mixed", 0)
                    jobs[j["id"]] = j
    return list(jobs.values())


PERTURB = {
    "cgm_spikes": {"cgm_spike_p": 0.01},
    "cgm_drift_up": {"cgm_drift": 0.15},
    "cgm_drift_down": {"cgm_drift": -0.15},
    "cgm_compression": {"cgm_compression": [[1440 + 120, 30, 40.0], [2880 + 180, 30, 40.0]]},
    "pump_error": {"pump_sd": 0.1, "pump_bias": -0.05},
    "pump_occlusion": {"occlusion": [[1440 + 750, 120]]},
}


def exp_robust():
    jobs = []
    ctrls = {"proposed": prop(), "zone_mpc": dict(type="zone_mpc")}
    for pn, pert in PERTURB.items():
        for n, sp in ctrls.items():
            for s in EVAL_SUBJ:
                jobs.append(_job(n, sp, s, "mixed", 0, perturb=pert, tag=f"rob_{pn}_{n}"))
    for scn in ("close_meals", "oob"):
        for n, sp in ctrls.items():
            for s in EVAL_SUBJ:
                jobs.append(_job(n, sp, s, scn, 0, tag=f"rob_{scn}_{n}"))
    for fp in (0.1, 0.3):
        for s in EVAL_SUBJ:
            jobs.append(_job("proposed", prop({"fail_prob": fp}), s, "mixed", 0, tag=f"rob_fail{fp}_proposed"))
    for mdl in ("pop", "isens70", "isens130"):
        for s in EVAL_SUBJ:
            jobs.append(_job("proposed", prop(model=mdl), s, "mixed", 0, tag=f"rob_model_{mdl}_proposed"))
    return jobs  # nominal reference: main-experiment runs (mixed, seed 0)


def exp_diag_env():
    """Post hoc diagnosis of the CBF disturbance envelope (tuning subjects and seeds only)."""
    var = {"env_gp": {}, "env_set": {"cbf_bound": "set"}, "env_gpcap": {"cbf_bound": "gp_cap"},
           "env_gptight": {"cbf_bound": "gp_tight"},
           "env_fixedmean": {"tau_m": 0.0}}
    return [_job(n, prop(c), s, sc, sd) for n, c in var.items() for s in TUNE_SUBJ
            for sc in ("meals", "mixed") for sd in TUNE_SEEDS]


def exp_drift():
    jobs = []
    variants = {"proposed": prop(), "proposed_fixedmean": prop({"tau_m": 0.0}),
                "proposed_W240": prop({"window": 240}), "zone_mpc": dict(type="zone_mpc")}
    for n, sp in variants.items():
        for s in SENS_SUBJ:
            jobs.append(_job(n, sp, s, "drift", 0, days=7, tag=f"drift_{n}"))
    return jobs


EXPERIMENTS = {k[4:]: v for k, v in globals().items() if k.startswith("exp_")}
