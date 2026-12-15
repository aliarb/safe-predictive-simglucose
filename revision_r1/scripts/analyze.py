#!/usr/bin/env python3
"""Statistical analysis of the revision campaign (pre-specified).

Unit of analysis: the virtual subject. Seeds are averaged within subject before any
comparison. Paired differences (A - B) are summarized by the mean, a subject-level
(cluster) bootstrap 95% CI (10,000 resamples), the Wilcoxon signed-rank p-value, and the
matched-pairs rank-biserial correlation. Primary outcomes (TBR<70, TIR 70-180) of the main
comparison are Holm-adjusted across comparators and scenarios.

usage: analyze.py {main,ablation,sensitivity,robust,drift,all}
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
VER = os.environ.get("R1_VER", "")
RAW = ROOT / "revision_r1" / "raw" / ("campaign" + (f"_{VER}" if VER else ""))
TAB = ROOT / "revision_r1" / ("tables" + (f"_{VER}" if VER else ""))
TAB.mkdir(exist_ok=True)
sys.path[:0] = [str(ROOT), str(ROOT / "revision_r1")]
from r1sim import experiments as E  # noqa: E402

GLY = ["TIR", "TBR70", "TBR54", "TAR180", "TAR250", "mean", "CV", "LBGI", "HBGI", "hypo_L1_per_day",
       "hypo_L2_per_day"]
CTL = ["insulin_U_per_day", "pulses_per_day", "pulse_stacking", "suspend_triggers_per_day", "suspended_pct",
       "cbf_infeasible_pct", "max_iob_U", "solve_ms_median", "solve_ms_p95", "solve_ms_max", "deadline_miss_n"]
FC = ["rmse30", "rmse60", "cover30", "cover60", "cover_lo30", "cover_lo60", "width30", "width60"]
PRIMARY = ["TBR70", "TIR"]
B_BOOT = 10000


def load(tag_prefix: str | None = None) -> pd.DataFrame:
    rows = []
    for f in RAW.glob("*/*/*/summary.json"):
        tag = f.parts[-4]
        if tag_prefix and not tag.startswith(tag_prefix):
            continue
        d = json.loads(f.read_text())
        d.pop("job", None)
        d["tag"] = tag
        rows.append(d)
    df = pd.DataFrame(rows)
    if len(df):
        df["group"] = df.subject.str.split("#").str[0]
    return df


def per_subject(df: pd.DataFrame, cols) -> pd.DataFrame:
    return df.groupby(["tag", "scenario", "subject", "group"], as_index=False)[cols].mean()


def paired(ps: pd.DataFrame, a: str, b: str, scenario: str, metric: str, rng) -> dict:
    A = ps[(ps.tag == a) & (ps.scenario == scenario)].set_index("subject")[metric]
    Bv = ps[(ps.tag == b) & (ps.scenario == scenario)].set_index("subject")[metric]
    common = A.index.intersection(Bv.index)
    d = (A.loc[common] - Bv.loc[common]).dropna().values
    n = len(d)
    out = dict(A=a, B=b, scenario=scenario, metric=metric, n=n)
    if n == 0:
        return out
    idx = rng.integers(0, n, size=(B_BOOT, n))
    boots = d[idx].mean(axis=1)
    nz = d[d != 0]
    if len(nz) >= 1:
        p = float(wilcoxon(d, zero_method="wilcox").pvalue) if len(nz) > 0 else 1.0
        ranks = pd.Series(np.abs(nz)).rank().values
        rbc = float((ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum())
    else:
        p, rbc = 1.0, 0.0
    out.update(mean_A=float(A.loc[common].mean()), mean_B=float(Bv.loc[common].mean()), diff=float(d.mean()),
               ci_lo=float(np.percentile(boots, 2.5)), ci_hi=float(np.percentile(boots, 97.5)),
               median_diff=float(np.median(d)), p_wilcoxon=p, rank_biserial=rbc,
               n_better_A=int(np.sum(d > 0)), n_worse_A=int(np.sum(d < 0)), n_tie=int(np.sum(d == 0)))
    return out


def holm(p: np.ndarray) -> np.ndarray:
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def describe(ps: pd.DataFrame, cols) -> pd.DataFrame:
    g = ps.groupby(["tag", "scenario"])[cols]
    mean, sd = g.mean(), g.std()
    med, q1, q3 = g.median(), g.quantile(0.25), g.quantile(0.75)
    out = pd.concat({"mean": mean, "sd": sd, "median": med, "q1": q1, "q3": q3}, axis=1)
    return out


def fmt(m, s, nd=1):
    return f"{m:.{nd}f} ({s:.{nd}f})"


def analyze_main(rng):
    df = load()
    df = df[df.tag.isin(["proposed", "zone_mpc", "pid", "bb_oracle"]) & df.subject.isin(E.EVAL_SUBJ)]
    df.to_csv(TAB / "main_runs.csv", index=False)
    ps = per_subject(df, GLY + CTL + FC)
    ps.to_csv(TAB / "main_per_subject.csv", index=False)
    describe(ps, GLY + CTL + FC).to_csv(TAB / "main_describe.csv")
    describe(ps.assign(tag=ps.tag + "|" + ps.group), GLY + ["insulin_U_per_day"]).to_csv(TAB / "main_describe_by_group.csv")
    res = []
    for sc in ("meals", "mixed"):
        for b in ("zone_mpc", "pid", "bb_oracle"):
            for m in GLY + ["insulin_U_per_day"]:
                res.append(paired(ps, "proposed", b, sc, m, rng))
    r = pd.DataFrame(res)
    prim = r.metric.isin(PRIMARY)
    r["p_holm"] = np.nan
    r.loc[prim, "p_holm"] = holm(r.loc[prim, "p_wilcoxon"].values)
    r.to_csv(TAB / "main_paired.csv", index=False)
    run_level = df.groupby(["tag", "scenario"]).agg(runs=("TIR", "size"), runs_TBR54_pos=("TBR54", lambda x: int((x > 0).sum())),
                                                    runs_hypoL1=("hypo_L1_per_day", lambda x: int((x > 0).sum())))
    run_level.to_csv(TAB / "main_run_counts.csv")
    print(r[r.metric.isin(PRIMARY + ["LBGI", "HBGI"])].round(3).to_string())
    return r


def analyze_ablation(rng):
    df = load()
    keep = list(E.ABLATIONS) + ["proposed"]
    df = df[df.tag.isin(keep) & df.subject.isin(E.EVAL_SUBJ) & (df.seed == 0)]
    ps = per_subject(df, GLY + CTL + FC)
    describe(ps, GLY + CTL + FC).to_csv(TAB / "ablation_describe.csv")
    res = [paired(ps, a, "proposed", sc, m, rng) for a in E.ABLATIONS for sc in ("meals", "mixed")
           for m in GLY + CTL + FC]
    r = pd.DataFrame(res)
    r.to_csv(TAB / "ablation_paired.csv", index=False)
    print(r[r.metric.isin(["TIR", "TBR70", "TBR54", "cbf_infeasible_pct"])].round(3).to_string())


def analyze_sensitivity():
    df = load()
    df = df[(df.tag.str.startswith("sens_") | df.tag.str.startswith("grid_")) & df.subject.isin(E.SENS_SUBJ)]
    ps = per_subject(df, GLY + CTL + FC)
    d = describe(ps, GLY + CTL + FC)
    d.to_csv(TAB / "sensitivity_describe.csv")
    print(d.xs("mean", axis=1, level=0)[["TIR", "TBR70", "TBR54", "pulses_per_day", "pulse_stacking",
                                         "suspend_triggers_per_day", "rmse30", "cover30"]].round(2).to_string())


def analyze_robust(rng):
    df = load()
    rob = df[df.tag.str.startswith("rob_") & df.subject.isin(E.EVAL_SUBJ)]
    nom = df[df.tag.isin(["proposed", "zone_mpc"]) & (df.scenario == "mixed") & (df.seed == 0) & df.subject.isin(E.EVAL_SUBJ)]
    nom = nom.assign(tag="rob_nominal_" + nom.tag)
    all_ = pd.concat([rob, nom])
    ps = per_subject(all_, GLY + CTL + FC)
    describe(ps, GLY + CTL + FC).to_csv(TAB / "robust_describe.csv")
    res = []
    for tag in sorted(ps.tag.unique()):
        if tag.startswith("rob_nominal_"):
            continue
        ctrl = "zone_mpc" if tag.endswith("zone_mpc") else "proposed"
        ref = f"rob_nominal_{ctrl}"
        sc_t = ps[ps.tag == tag].scenario.iloc[0]
        for m in ["TIR", "TBR70", "TBR54", "LBGI", "hypo_L1_per_day", "cbf_infeasible_pct", "insulin_U_per_day"]:
            if sc_t == "mixed":
                res.append(paired(ps, tag, ref, "mixed", m, rng))
    pd.DataFrame(res).to_csv(TAB / "robust_paired_vs_nominal.csv", index=False)
    sc_cmp = []
    for scn in ("close_meals", "oob"):
        for m in ["TIR", "TBR70", "TBR54", "LBGI", "hypo_L1_per_day"]:
            sc_cmp.append(paired(ps, f"rob_{scn}_proposed", f"rob_{scn}_zone_mpc", scn, m, rng))
    for pn in E.PERTURB:
        for m in ["TIR", "TBR70", "TBR54", "LBGI", "hypo_L1_per_day"]:
            sc_cmp.append(paired(ps, f"rob_{pn}_proposed", f"rob_{pn}_zone_mpc", "mixed", m, rng))
    pd.DataFrame(sc_cmp).to_csv(TAB / "robust_paired_proposed_vs_zone.csv", index=False)
    m = ps.groupby(["tag", "scenario"])[["TIR", "TBR70", "TBR54", "LBGI", "cbf_infeasible_pct"]].mean()
    print(m.round(2).to_string())


def analyze_drift():
    df = load("drift_")
    ps = per_subject(df, GLY + CTL + FC)
    describe(ps, GLY + CTL + FC).to_csv(TAB / "drift_describe.csv")
    days = []
    for f in RAW.glob("drift_*/*/*/bg_1min.npy"):
        bg = np.load(f)
        tag = f.parts[-4]
        for k in range(1, 7):
            seg = bg[360 + (k - 1) * 1440: 360 + k * 1440]
            if len(seg):
                days.append(dict(tag=tag, subject=f.parts[-2], day=k, TIR=100 * np.mean((seg >= 70) & (seg <= 180)),
                                 TBR70=100 * np.mean(seg < 70)))
    dd = pd.DataFrame(days)
    if len(dd):
        dd.groupby(["tag", "day"])[["TIR", "TBR70"]].mean().to_csv(TAB / "drift_by_day.csv")
        print(dd.groupby(["tag", "day"])[["TIR", "TBR70"]].mean().round(2).unstack(0).to_string())
    fc = ps.groupby("tag")[["rmse30", "rmse60", "cover30", "TIR", "TBR70"]].mean()
    print(fc.round(2).to_string())


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    rng = np.random.default_rng(20261019)
    if what in ("main", "all"):
        analyze_main(rng)
    if what in ("ablation", "all"):
        analyze_ablation(rng)
    if what in ("sensitivity", "all"):
        analyze_sensitivity()
    if what in ("robust", "all"):
        analyze_robust(rng)
    if what in ("drift", "all"):
        analyze_drift()
