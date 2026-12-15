#!/usr/bin/env python3
"""Compiled prediction kernel vs numpy reference (rhs + euler_step), all 30 subjects."""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "revision_r1")]
from r1sim import model as M  # noqa: E402

rng = np.random.default_rng(0)
worst_abs, worst_rel = 0.0, 0.0
for name in M.all_patient_names():
    p = M.load_params(name)
    x0 = p["x0"][:, None] * rng.uniform(0.6, 1.6, size=(13, 40))
    U = p["basal"] * rng.uniform(0, 10, size=(240, 40))
    D = rng.uniform(-1, 4, size=(240, 40))
    Gr = M.simulate_reference(x0, U, D, p)
    Gk = M.simulate(x0, U, D, p)
    worst_abs = max(worst_abs, float(np.max(np.abs(Gr - Gk))))
    worst_rel = max(worst_rel, float(np.max(np.abs(Gr - Gk) / np.maximum(np.abs(Gr), 1e-9))))
p = M.load_params("adult#002")
x0 = np.repeat(p["x0"][:, None], 225, axis=1)
U = np.full((120, 225), p["basal"])
D = np.zeros((120, 225))
t0 = time.perf_counter()
for _ in range(20):
    M.simulate_reference(x0, U, D, p)
t_ref = (time.perf_counter() - t0) / 20
M.simulate(x0, U, D, p)
t0 = time.perf_counter()
for _ in range(20):
    M.simulate(x0, U, D, p)
t_k = (time.perf_counter() - t0) / 20
out = dict(max_abs_diff_mgdl=worst_abs, max_rel_diff=worst_rel, ms_reference=1e3 * t_ref, ms_kernel=1e3 * t_k)
print(out)
(ROOT / "revision_r1" / "tables" / "kernel_equivalence.json").write_text(json.dumps(out, indent=1))
