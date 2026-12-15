#!/usr/bin/env python3
"""Fit RBF-GP hyperparameters (ell, sf, sn) by maximizing the summed log marginal
likelihood of sliding windows of the EKF disturbance estimate (tuning subjects only).

Usage: fit_gp.py <tag> [window_min]
"""
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "revision_r1" / "raw" / "campaign"
tag = sys.argv[1]
W = float(sys.argv[2]) if len(sys.argv) > 2 else 120.0
Ts, tau_m = 5.0, 360.0

windows = []
for f in sorted(RAW.glob(f"{tag}/*/*/steps.csv.gz")):
    s = pd.read_csv(f, usecols=["t", "d_hat"])
    t, d = s.t.values.astype(float), s.d_hat.values
    m = np.zeros_like(d)
    a = Ts / tau_m
    for i in range(1, len(d)):
        m[i] = m[i - 1] + a * (d[i] - m[i - 1])
    n = int(W / Ts)
    for end in range(n + 72, len(d), 6):  # skip first 6 h, one window every 30 min
        windows.append((t[end - n + 1:end + 1] - t[end], d[end - n + 1:end + 1] - m[end]))
print("windows", len(windows), flush=True)

grid = dict(ell=[10, 15, 20, 30, 45, 60, 90, 120, 180], sf=[0.25, 0.5, 1.0, 1.5, 2.0, 3.0],
            sn=[0.05, 0.1, 0.2, 0.3, 0.5, 0.8])
X = windows[0][0]
D2 = (X[:, None] - X[None, :]) ** 2
Y = np.stack([w[1] for w in windows], axis=1)  # (n, Nw)
res = []
for ell, sf, sn in product(grid["ell"], grid["sf"], grid["sn"]):
    K = sf ** 2 * np.exp(-0.5 * D2 / ell ** 2) + sn ** 2 * np.eye(len(X))
    L = np.linalg.cholesky(K)
    A = np.linalg.solve(L, Y)
    lml = -0.5 * np.sum(A ** 2, axis=0) - np.sum(np.log(np.diag(L))) - 0.5 * len(X) * np.log(2 * np.pi)
    res.append(dict(ell=ell, sf=sf, sn=sn, lml_mean=float(np.mean(lml))))
df = pd.DataFrame(res).sort_values("lml_mean", ascending=False)
out = ROOT / "revision_r1" / "tables" / f"gp_fit_{tag}_W{int(W)}.csv"
df.to_csv(out, index=False)
print(df.head(10).to_string(index=False))
best = df.iloc[0].to_dict()
print(json.dumps(best))
