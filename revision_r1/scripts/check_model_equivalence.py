#!/usr/bin/env python3
"""Verify that r1sim.model.rhs reproduces simglucose's T1DPatient.model term by term."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "revision_r1"))

from simglucose.patient.t1dpatient import T1DPatient, Action  # noqa: E402
from r1sim import model as M  # noqa: E402

rng = np.random.default_rng(0)
worst = {}
for name in M.all_patient_names():
    pt = T1DPatient.withName(name)
    p = M.load_params(name)
    errs = []
    for _ in range(50):
        x = p["x0"] * rng.uniform(0.5, 1.5, 13)
        x[0:3] = rng.uniform(0, 20000, 3)
        u = rng.uniform(0, 0.2)
        cho = rng.choice([0.0, 5.0])
        Dbar = rng.choice([0.0, 50000.0])
        ref = T1DPatient.model(0, x, Action(CHO=cho, insulin=u), pt._params, Dbar, 0)
        new = M.rhs(x, u, cho, p, Dbar)
        errs.append(np.max(np.abs(ref - new) / (np.abs(ref) + 1e-9)))
    worst[name] = float(np.max(errs))
print(json.dumps({"max_relative_error": max(worst.values())}, indent=2))
(ROOT / "revision_r1" / "tables" / "model_equivalence.json").write_text(json.dumps(worst, indent=2))
