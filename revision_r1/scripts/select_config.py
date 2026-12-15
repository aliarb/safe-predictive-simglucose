#!/usr/bin/env python3
"""Pre-specified tuning rules (tuning subjects and seeds only).

stage ekf   : choose q_d minimizing mean closed-loop 30-min forecast RMSE.
stage gp    : (ell, sf, sn) from fit_gp.py output (maximum mean log marginal likelihood).
stage cbf   : among configs with mean TBR<70 <= 1.0 % and max per-run TBR<54 <= 0.5 %,
              maximize mean TIR 70-180; ties (within 0.1 %) broken by lower mean TBR<70.
stage shield: same rule as cbf.
stage pid   : same rule as cbf; if no config is feasible, minimize mean TBR<70.
Selected values are merged into configs/selected_config.json (or selected_pid.json)
and the full ranking is written to tables/tuning_<stage>.csv.
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "revision_r1" / "raw" / "campaign"
CFG = ROOT / "revision_r1" / "configs"
TAB = ROOT / "revision_r1" / "tables"
stage = sys.argv[1]


def load(pattern):
    rows = []
    for f in RAW.glob("*/*/*/summary.json"):
        tag = f.parts[-4]
        if re.fullmatch(pattern, tag):
            r = json.loads(f.read_text())
            r["tag"] = tag
            r["cfg"] = json.dumps(r["job"]["spec"].get("cfg", {}), sort_keys=True)
            r.pop("job")
            rows.append(r)
    return pd.DataFrame(rows)


def rank_safe(df):
    g = df.groupby("tag").agg(TIR=("TIR", "mean"), TBR70=("TBR70", "mean"), TBR54_max=("TBR54", "max"),
                              TAR180=("TAR180", "mean"), n=("TIR", "size"), cfg=("cfg", "first"))
    g["feasible"] = (g.TBR70 <= 1.0) & (g.TBR54_max <= 0.5)
    g = g.sort_values(["feasible", "TIR"], ascending=[False, False])
    return g


def merge(path, upd):
    cur = json.loads(path.read_text()) if path.exists() else {}
    cur.update(upd)
    path.write_text(json.dumps(cur, indent=1))
    print("selected ->", path.name, cur)


if stage == "ekf":
    df = load(r"qd[0-9.]+")
    g = df.groupby("tag").agg(rmse30=("rmse30", "mean"), TIR=("TIR", "mean"), TBR70=("TBR70", "mean"),
                              n=("TIR", "size"), cfg=("cfg", "first")).sort_values("rmse30")
    g.to_csv(TAB / "tuning_ekf.csv")
    print(g)
    merge(CFG / "selected_config.json", {"q_d": json.loads(g.iloc[0].cfg)["q_d"]})
elif stage == "gp":
    f = sorted(TAB.glob("gp_fit_*.csv"))[-1] if len(sys.argv) < 3 else Path(sys.argv[2])
    best = pd.read_csv(f).iloc[0]
    merge(CFG / "selected_config.json", {"ell": float(best.ell), "sf": float(best.sf), "sn": float(best.sn)})
elif stage in ("cbf", "shield"):
    pat = r"g[0-9.]+_dmin.*" if stage == "cbf" else r"ub.*_b.*_sl.*"
    g = rank_safe(load(pat))
    g.to_csv(TAB / f"tuning_{stage}.csv")
    print(g.head(15).to_string())
    top = g.iloc[0]
    if not top.feasible:
        print("WARNING: no feasible configuration; selecting highest TIR anyway")
    merge(CFG / "selected_config.json", json.loads(top.cfg) | {})
elif stage == "pid":
    g = rank_safe(load(r"pid[0-9.]+"))
    if not g.feasible.any():
        g = g.sort_values("TBR70")
    g.to_csv(TAB / "tuning_pid.csv")
    print(g.to_string())
    merge(CFG / "selected_pid.json", json.loads(g.iloc[0].cfg))
