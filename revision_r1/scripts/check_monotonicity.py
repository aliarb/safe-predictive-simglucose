#!/usr/bin/env python3
"""Property test: the controller's prediction map is monotone, i.e. predicted glucose is
nonincreasing in the insulin input sequence and nondecreasing in the disturbance sequence.
Random physiological states, random ordered input pairs, all 30 subjects, 240-min horizon."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "revision_r1"))
from r1sim import model as M  # noqa: E402

rng = np.random.default_rng(1)
T, B = 240, 64
viol_u = viol_d = 0
worst_u = worst_d = 0.0
for name in M.all_patient_names():
    p = M.load_params(name)
    x0 = p["x0"][:, None] * rng.uniform(0.6, 1.6, (13, B))
    x0[0:3] = 0.0
    ua = rng.uniform(0, 10 * p["basal"], (T, B))
    ub = ua + rng.uniform(0, 5 * p["basal"], (T, B))
    da = rng.uniform(-1.0, 6.0, (T, B))
    db = da + rng.uniform(0, 1.0, (T, B))
    Ga = M.simulate(x0, ua, da, p)
    Gb = M.simulate(x0, ub, da, p)
    Gc = M.simulate(x0, ua, db, p)
    worst_u = max(worst_u, float(np.max(Gb - Ga)))
    worst_d = max(worst_d, float(np.max(Ga - Gc)))
    viol_u += int(np.sum(Gb - Ga > 1e-9))
    viol_d += int(np.sum(Ga - Gc > 1e-9))
res = dict(cases=30 * B, horizon_min=T, insulin_violations=viol_u, max_increase_with_more_insulin=worst_u,
           disturbance_violations=viol_d, max_decrease_with_larger_d=worst_d)
print(json.dumps(res, indent=1))
(ROOT / "revision_r1" / "tables" / "monotonicity_check.json").write_text(json.dumps(res, indent=1))
