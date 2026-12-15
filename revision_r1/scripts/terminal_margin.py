#!/usr/bin/env python3
"""Offline check of the terminal condition G(T_b) >= G_min + delta_T for the suspension
backup. For all 30 subjects and sampled initial states (glucose scaled 0.5-2.5x basal,
extra subcutaneous insulin 0-30% of TDI, negative excursion -0.5 or -1.0 mg/kg/min for the
first 120 min, then zero), insulin is suspended for 24 h. Reports the largest further glucose
decrease after T_b = 240 min as a function of G(T_b), and whether G(T_b) >= 90 mg/dL implied
G >= 70 mg/dL until 24 h. Sampled verification only, not a proof."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "revision_r1"))
from r1sim import model as M  # noqa: E402

T, TB = 1440, 240
pts = []
for n in M.all_patient_names():
    p = M.load_params(n)
    X, Dm = [], []
    for bf in (0, 0.05, 0.1, 0.2, 0.3):
        for gs in (0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5):
            for dm in (-0.5, -1.0):
                x = p["x0"].copy()
                x[[3, 4, 12]] *= gs
                x[10] += bf * p["TDI"] * 6000 / p["BW"]
                X.append(x)
                Dm.append(dm)
    X = np.array(X).T
    d = np.zeros((T, X.shape[1]))
    d[:120] = np.array(Dm)[None, :]
    G = M.simulate(X, np.zeros_like(d), d, p)
    for j in range(X.shape[1]):
        pts.append((n, float(G[TB, j]), float(G[TB:, j].min())))
g_tb = np.array([q[1] for q in pts])
g_min_after = np.array([q[2] for q in pts])
res = {"cases": len(pts), "bins": []}
for lo, hi in [(0, 90), (90, 110), (110, 130), (130, 150), (150, 200), (200, 1000)]:
    m = (g_tb >= lo) & (g_tb < hi)
    if m.any():
        res["bins"].append(dict(G_Tb=[lo, hi], n=int(m.sum()), max_further_drop=float(np.max(g_tb[m] - g_min_after[m]))))
ok = g_tb >= 90
res["cases_with_G_Tb_ge_90"] = int(ok.sum())
res["min_glucose_after_Tb_given_G_Tb_ge_90"] = float(g_min_after[ok].min())
print(json.dumps(res, indent=1))
(ROOT / "revision_r1" / "tables" / "terminal_margin.json").write_text(json.dumps(res, indent=1))
