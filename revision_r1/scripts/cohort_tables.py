#!/usr/bin/env python3
"""Cohort characteristics and model time constants from the simglucose parameter files."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "revision_r1"))
from r1sim import model as M  # noqa: E402

rows = []
for n in M.all_patient_names():
    p = M.load_params(n)
    rows.append(dict(
        subject=n, group=n.split("#")[0], BW=p["BW"], Age=p["Age"], TDI=p["TDI"], CR=p["CR"], CF=p["CF"],
        basal_U_h=p["basal"] * 60, TDI_per_kg=p["TDI"] / p["BW"], Gb=p["x0"][12] / p["Vg"],
        tau_S1=1 / (p["ka1"] + p["kd"]), tau_S2=1 / p["ka2"], tau_Ip=1 / (p["m2"] + p["m4"]),
        tau_X=1 / p["p2u"], tau_I=1 / p["ki"], tau_sc=1 / p["ksc"], Vg=p["Vg"], Vmx=p["Vmx"], kp3=p["kp3"],
        p2u=p["p2u"], kabs=p["kabs"], kp1=p["kp1"], Fsnc=p["Fsnc"],
    ))
df = pd.DataFrame(rows)
df.to_csv(ROOT / "revision_r1" / "tables" / "cohort_parameters.csv", index=False)


def q(s):
    return f"{np.median(s):.3g} [{np.min(s):.3g}, {np.max(s):.3g}]"


summ = {}
for g, d in list(df.groupby("group")) + [("all", df)]:
    summ[g] = {c: q(d[c]) for c in df.columns if c not in ("subject", "group")}
(ROOT / "revision_r1" / "tables" / "cohort_summary.json").write_text(json.dumps(summ, indent=1))
for g in summ:
    print(g, {k: summ[g][k] for k in ("BW", "Age", "TDI", "TDI_per_kg", "basal_U_h", "CF", "Gb")})
print("time constants (min), all:", {k: summ["all"][k] for k in ("tau_S1", "tau_S2", "tau_Ip", "tau_X", "tau_I", "tau_sc")})
