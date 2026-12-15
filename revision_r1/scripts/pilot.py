#!/usr/bin/env python3
"""Pilot: one subject, one scenario, all controllers; prints key metrics and timing."""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "revision_r1"))

from r1sim import runner as R  # noqa: E402
from r1sim import scenarios as S  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--subject", default="adolescent#001")
ap.add_argument("--scenario", default="meals")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--days", type=int, default=1)
ap.add_argument("--controllers", default="proposed,zone_mpc,pid,bb_oracle")
ap.add_argument("--cfg", default="{}")
ap.add_argument("--model", default="true")
ap.add_argument("--save", default="")
a = ap.parse_args()

sc = S.make_scenario(a.scenario, a.seed, a.subject, a.days)
keys = ["TIR", "TBR70", "TBR54", "TAR180", "TAR250", "mean", "min", "max", "insulin_U_per_day",
        "pulses_per_day", "suspend_triggers_per_day", "cbf_infeasible_pct", "rmse30", "cover30", "solve_ms_median", "solve_ms_p95"]
for c in a.controllers.split(","):
    spec = {"name": c, "type": c, "cfg": json.loads(a.cfg), "model": a.model}
    t0 = time.time()
    res, steps, bg = R.run(a.subject, sc, spec, a.seed)
    print(c, f"{time.time() - t0:.1f}s", {k: round(res[k], 2) for k in keys if k in res}, flush=True)
    if a.save:
        out = Path(a.save)
        out.mkdir(parents=True, exist_ok=True)
        steps.to_csv(out / f"{c}_steps.csv", index=False)
