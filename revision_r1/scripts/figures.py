"""Paper figures from raw/campaign results (no simulation). Output: revision_r1/figures/*.pdf"""
from __future__ import annotations

import gzip
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
VER = os.environ.get("R1_VER", "")
SFX = f"_{VER}" if VER else ""
RAW = ROOT / "revision_r1" / "raw" / ("campaign" + SFX)
TAB = ROOT / "revision_r1" / ("tables" + SFX)
FIG = ROOT / "revision_r1" / ("figures" + SFX)
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "lines.linewidth": 1.0, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
COL = {"proposed": "#1f4e9a", "zone_mpc": "#c0392b", "pid": "#7f8c8d", "bb_oracle": "#27ae60"}
LBL = {"proposed": "Proposed", "zone_mpc": "Zone-MPC", "pid": "PID", "bb_oracle": "Basal-bolus (oracle)"}
W1 = 3.45


def load_steps(tag, scen, subj, seed):
    d = RAW / tag / scen / f"{subj.replace('#', '')}_s{seed}"
    with gzip.open(d / "steps.csv.gz", "rt") as f:
        st = pd.read_csv(f)
    return st, np.load(d / "bg_1min.npy"), json.loads((d / "scenario.json").read_text())


def fig_traj(subj=None, seed=0):
    ps = pd.read_csv(TAB / "main_per_subject.csv")
    if subj is None:
        p = ps[(ps.tag == "proposed") & (ps.scenario == "mixed")].sort_values("TIR")
        subj = p.iloc[len(p) // 2].subject
    fig, ax = plt.subplots(2, 1, figsize=(W1 * 2, 3.0), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1]))
    sc = None
    for tag in ("proposed", "zone_mpc"):
        st, bg, sc = load_steps(tag, "mixed", subj, seed)
        t = np.arange(len(bg)) / 60.0
        ax[0].plot(t, bg, color=COL[tag], label=LBL[tag])
        ax[1].step(st.t / 60.0, st.delivered_U, where="post", color=COL[tag], lw=0.7)
    for a, b, kind, _ in sc["windows"]:
        ax[0].axvspan(a / 60, b / 60, color="#f39c12" if kind == "activity" else "#8e44ad", alpha=0.12, lw=0)
    for tm, g in sc["meals"]:
        ax[0].annotate("", (tm / 60, 45), (tm / 60, 30), arrowprops=dict(arrowstyle="-|>", lw=0.6, color="k"))
    for y in (70, 180):
        ax[0].axhline(y, ls="--", lw=0.6, color="k")
    ax[0].set_ylim(25, 330)
    ax[0].set_ylabel("Glucose (mg/dL)")
    ax[1].set_ylabel("Insulin (U/5 min)")
    ax[1].set_xlabel("Time (h)")
    ax[1].set_xlim(6, len(bg) / 60)
    from matplotlib.patches import Patch
    h = ax[0].get_legend_handles_labels()[0] + [Patch(color="#f39c12", alpha=0.3), Patch(color="#8e44ad", alpha=0.3)]
    ax[0].legend(h, [LBL["proposed"], LBL["zone_mpc"], "Activity", "Stress"], ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.savefig(FIG / "fig_traj.pdf")
    plt.close(fig)
    return subj


def fig_subjects():
    ps = pd.read_csv(TAB / "main_per_subject.csv")
    tags = ["proposed", "zone_mpc", "pid", "bb_oracle"]
    fig, ax = plt.subplots(1, 3, figsize=(W1 * 2, 2.1))
    for k, (m, lab) in enumerate([("TIR", "TIR 70-180 (%)"), ("TBR70", "TBR <70 (%)"), ("TAR250", "TAR >250 (%)")]):
        for j, scen in enumerate(("meals", "mixed")):
            for i, tg in enumerate(tags):
                v = ps[(ps.tag == tg) & (ps.scenario == scen)][m].values
                x = i + (j - 0.5) * 0.36
                bp = ax[k].boxplot(v, positions=[x], widths=0.3, patch_artist=True, showfliers=False)
                for b in bp["boxes"]:
                    b.set(facecolor=COL[tg], alpha=0.35 if scen == "meals" else 0.8, lw=0.5)
                for e in ("whiskers", "caps", "medians"):
                    for l_ in bp[e]:
                        l_.set(lw=0.6, color="k")
                ax[k].plot(np.full(len(v), x) + np.random.default_rng(0).uniform(-0.06, 0.06, len(v)), v, ".",
                           ms=1.5, color="k")
        ax[k].set_xticks(range(len(tags)))
        ax[k].set_xticklabels(["Prop.", "Zone", "PID", "BB"])
        ax[k].set_ylabel(lab)
    fig.text(0.5, 1.0, "Left box: meals only; right box: mixed (meals, activity, stress)", ha="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig_subjects.pdf")
    plt.close(fig)


def fig_sensitivity():
    df = pd.read_csv(TAB / "sensitivity_per_subject.csv")
    from r1sim import experiments as E  # noqa: E402
    sel = json.loads((ROOT / "revision_r1" / "configs" / f"selected_config{SFX}.json").read_text())
    from r1sim.controllers import ProposedConfig  # noqa: E402
    dflt = ProposedConfig().to_dict() | sel
    keys = list(E.SWEEPS)
    fig, ax = plt.subplots(2, len(keys), figsize=(W1 * 2, 2.6), sharey="row")
    for i, k in enumerate(keys):
        rows = []
        for v in E.SWEEPS[k]:
            s = df[df.tag == E.sens_name(k, v)]
            rows.append((v, s.TIR.mean(), s.TIR.std() / np.sqrt(len(s)), s.TBR70.mean(), s.TBR70.std() / np.sqrt(len(s))))
        r = np.array(rows, float)
        x = np.arange(len(r))
        ax[0, i].errorbar(x, r[:, 1], r[:, 2], marker="o", ms=2.5, color=COL["proposed"], lw=0.8, capsize=1.5)
        ax[1, i].errorbar(x, r[:, 3], r[:, 4], marker="o", ms=2.5, color=COL["zone_mpc"], lw=0.8, capsize=1.5)
        for a in ax[:, i]:
            a.set_xticks(x)
            a.set_xticklabels([f"{v:g}" for v in r[:, 0]], rotation=90)
            j = [n for n, v in enumerate(r[:, 0]) if float(v) == float(dflt[k])]
            if j:
                a.axvline(j[0], color="k", lw=0.4, ls=":")
        ax[1, i].set_xlabel({"ell": r"$\ell$ (min)", "window": "$W$ (min)", "k_sigma": r"$k_\sigma$", "T_c": "$T_c$ (min)",
                             "LBWC": "LBWC", "UBWC": "UBWC", "gamma": r"$\gamma$"}.get(k, k))
    ax[0, 0].set_ylabel("TIR (%)")
    ax[1, 0].set_ylabel("TBR <70 (%)")
    fig.tight_layout(w_pad=0.3)
    fig.savefig(FIG / "fig_sensitivity.pdf")
    plt.close(fig)


def fig_drift():
    dd = pd.read_csv(TAB / "drift_by_day.csv")
    lab = {"drift_proposed": r"Proposed ($\tau_m$=360 min)", "drift_proposed_fixedmean": "Proposed (no forgetting)",
           "drift_proposed_W240": "Proposed ($W$=240 min)", "drift_zone_mpc": "Zone-MPC"}
    sty = {"drift_proposed": ("-", COL["proposed"]), "drift_proposed_fixedmean": ("--", COL["proposed"]),
           "drift_proposed_W240": (":", COL["proposed"]), "drift_zone_mpc": ("-", COL["zone_mpc"])}
    fig, ax = plt.subplots(1, 2, figsize=(W1, 1.6))
    for tg, g in dd.groupby("tag"):
        ls, c = sty.get(tg, ("-", "k"))
        ax[0].plot(g.day, g.TIR, ls, color=c, marker="o", ms=2, label=lab.get(tg, tg))
        ax[1].plot(g.day, g.TBR70, ls, color=c, marker="o", ms=2)
    ax[0].set_ylabel("TIR (%)")
    ax[1].set_ylabel("TBR <70 (%)")
    for a in ax:
        a.set_xlabel("Day")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(FIG / "fig_drift.pdf")
    plt.close(fig)


if __name__ == "__main__":
    sys.path[:0] = [str(ROOT), str(ROOT / "revision_r1")]
    what = sys.argv[1:] or ["traj", "subjects", "sensitivity", "drift"]
    for w in what:
        try:
            out = globals()[f"fig_{w}"]()
            print(w, "ok", out or "")
        except FileNotFoundError as e:
            print(w, "skipped:", e)
