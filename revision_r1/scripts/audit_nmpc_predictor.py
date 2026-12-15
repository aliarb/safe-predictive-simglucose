#!/usr/bin/env python3
"""Audit: compare the original NMPC predictor's glucose output with the simulator output.

The original predictor (simglucose/controller/nmpc_ctrller.py) reports glucose as
x[3] * Vg, whereas the simulator defines plasma glucose as Q1 / Vg and the CGM-like
signal as Gsc / Vg. This script quantifies the discrepancy and records how often the
original worst-case safety check declares an action safe.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from simglucose.patient.t1dpatient import T1DPatient  # noqa: E402
from simglucose.controller.nmpc_ctrller import NMPCController  # noqa: E402

out = {}
for name in ["adolescent#001", "adult#001", "child#001"]:
    p = T1DPatient.withName(name)
    x = np.array(p.state, dtype=float)
    vg = float(p._params.Vg)
    c = NMPCController(verbose=False)
    c.patient_params = c._load_patient_params(name)
    basal = c._compute_basal()
    pred = c._predict_glucose_trajectory_transient(
        current_state=x, insulin_rate=basal, meal_rate=0.0, meal_duration=0.0,
        sample_time=3.0, horizon_steps=6,
        other_params={"meal": 0.0, "patient_params": c.patient_params, "patient_name": name,
                      "last_Qsto": x[0] + x[1], "last_foodtaken": 0, "u_prev": basal, "param_mods": {}},
    )
    safe, lo, hi = c._check_worst_case_safety(x, x[3] / vg, basal, 0.0, 3.0, name, {})
    out[name] = {
        "Vg_dL_per_kg": vg,
        "true_plasma_glucose_Q1_over_Vg": x[3] / vg,
        "true_cgm_glucose_Gsc_over_Vg": x[12] / vg,
        "original_predictor_initial_value_Q1_times_Vg": float(pred[0]),
        "ratio_predicted_to_true": float(pred[0] / (x[3] / vg)),
        "original_worst_case_check_at_basal": {"is_safe": bool(safe), "min": float(lo), "max": float(hi)},
    }
print(json.dumps(out, indent=2))
dest = ROOT / "revision_r1" / "tables" / "audit_nmpc_predictor.json"
dest.write_text(json.dumps(out, indent=2))
