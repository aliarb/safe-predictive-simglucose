#!/usr/bin/env python3
"""
Replot the two 6-panel paper figures from existing CSV results (no re-simulation needed).

Outputs:
  Paper/.../figs/nmpc_multiday_6panel_normal.pdf   (Figure 3 – normal/meals-only scenario)
  Paper/.../figs/nmpc_multiday_6panel.pdf          (Figure 4 – high-disturbance scenario)
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PAPER_FIGS = REPO_ROOT / "Paper" / "648fc7ad4f4fdf8e359ed7e2" / "figs"
NORMAL_CSV_DIR  = REPO_ROOT / "results" / "paper_comparison"
HIGHT_CSV_DIR   = REPO_ROOT / "results" / "paper_comparison_high_disturbance_32h" / "stress_active_gp_est"

BB_LABEL = "Patient (Basal-Bolus)"

CSV_MAP = {
    BB_LABEL:                       "Patient_Basal_Bolus_detailed.csv",
    "PID":                          "PID_detailed.csv",
    "Safe-NMPC":                    "Safe_NMPC_detailed.csv",
    "Safe-NMPC (Event-Triggered)":  "Safe_NMPC_Event_Triggered_detailed.csv",
}

COLORS = {
    BB_LABEL:                       '#2E86AB',
    'PID':                          '#A23B72',
    'Safe-NMPC':                    '#57068C',
    'Safe-NMPC (Event-Triggered)':  '#FF7F0E',
}

DISPLAY_NAME = {
    BB_LABEL:                       "Ideal patient",
    "Safe-NMPC":                    "NMPC",
    "Safe-NMPC (Event-Triggered)":  "Proposed",
}

INCLUDED = [BB_LABEL, "PID", "Safe-NMPC", "Safe-NMPC (Event-Triggered)"]

BASE_MEALS = [(7.0, 45), (12.0, 70), (18.0, 80)]

STRESS_ACTIVE_WINDOWS = [
    {"start_h": 6.0,  "end_h": 8.0,  "kind": "activity"},
    {"start_h": 12.0, "end_h": 14.0, "kind": "activity"},
    {"start_h": 14.0, "end_h": 18.0, "kind": "stress"},
    {"start_h": 24.5, "end_h": 26.5, "kind": "activity"},
    {"start_h": 28.0, "end_h": 31.5, "kind": "stress"},
]


def build_meals(duration_hours: float):
    days = int(np.floor((duration_hours - 1e-9) / 24.0)) + 1
    meals = []
    for d in range(days):
        for t_h, g in BASE_MEALS:
            t = float(t_h + 24.0 * d)
            if t <= duration_hours:
                meals.append((t, int(g)))
    return meals


def load_csvs(csv_dir: Path):
    per_method = {}
    for name in INCLUDED:
        csv_path = csv_dir / CSV_MAP[name]
        if not csv_path.exists():
            print(f"  ⚠  Missing: {csv_path}")
            continue
        df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
        state_cols = [c for c in df.columns if isinstance(c, str) and c.startswith("x") and c[1:].isdigit()]
        state_df = df[state_cols].copy() if state_cols else pd.DataFrame(index=df.index)
        per_method[name] = (df, state_df)
        print(f"  ✓  Loaded {name} ({len(df)} rows)")
    return per_method


def make_6panel(per_method, meals, disturbance_windows, out_path: Path, sim_duration_h: float = 32.0):
    meal_t = [float(t) for t, _ in meals]
    meal_g = [float(g) for _, g in meals]
    meal_amounts = [45, 70, 80]
    meal_colors  = ['orange', 'red', 'darkred']
    # For repeated meals use meal index mod 3 for colour/amount
    first_meal_times = [t for t, _ in meals if t <= sim_duration_h]

    included_present = [n for n in INCLUDED if n in per_method]
    if not included_present:
        print(f"  ⚠  No data to plot for {out_path.name}, skipping.")
        return

    df0 = per_method[included_present[0]][0]
    t0  = df0.index[0]
    if len(df0.index) >= 2:
        dt_min = float(np.median(
            np.diff(df0.index.values).astype("timedelta64[s]").astype(float)
        ) / 60.0)
    else:
        dt_min = 5.0

    fig6 = plt.figure(figsize=(14, 18))
    gs6 = fig6.add_gridspec(6, 1, hspace=0.45, height_ratios=[0.5, 1.25, 0.7, 0.7, 0.7, 0.7])
    axa = fig6.add_subplot(gs6[0, 0])
    axb = fig6.add_subplot(gs6[1, 0], sharex=axa)
    axc = fig6.add_subplot(gs6[2, 0], sharex=axa)
    axd = fig6.add_subplot(gs6[3, 0], sharex=axa)
    axe = fig6.add_subplot(gs6[4, 0], sharex=axa)
    axf = fig6.add_subplot(gs6[5, 0], sharex=axa)

    # (a) Meal / disturbance profile
    axa.stem(meal_t, meal_g, basefmt=" ", linefmt="k--", markerfmt="ko")
    for w in disturbance_windows:
        kind = str(w.get("kind", "disturbance")).lower()
        if kind == "activity":
            color, alpha = "#1f77b4", 0.10
        elif kind == "stress":
            color, alpha = "gray", 0.12
        else:
            color, alpha = "gray", 0.10
        axa.axvspan(float(w["start_h"]), float(w["end_h"]), color=color, alpha=alpha, zorder=0)
    axa.set_title("(a) Meal / Disturbance Profile", fontweight="bold")
    axa.set_ylabel("CHO (g)", fontweight="bold")
    axa.set_xlim(0, sim_duration_h)
    axa.grid(True, alpha=0.3, linestyle="--")

    # (b) BG trajectories
    for name in included_present:
        df_hist, _ = per_method[name]
        th = (df_hist.index - t0).total_seconds() / 3600.0
        ls = "--" if name == "Safe-NMPC (RL-Tuned)" else "-"
        axb.plot(th, df_hist["BG"].to_numpy(), color=COLORS[name], linewidth=2,
                 alpha=0.85, linestyle=ls, label=DISPLAY_NAME.get(name, name))
    axb.axhspan(0,   70,   alpha=0.10, color="red",    label="_nolegend_")
    axb.axhspan(70,  140,  alpha=0.12, color="green",  label="_nolegend_")
    axb.axhspan(140, 180,  alpha=0.12, color="orange", label="_nolegend_")
    axb.axhspan(180, 1000, alpha=0.10, color="red",    label="_nolegend_")
    axb.axhline(140, color="black", linestyle="--", linewidth=1, alpha=0.5, label="_nolegend_")
    for i, mt in enumerate(first_meal_times):
        axb.axvline(mt, color=meal_colors[i % len(meal_colors)], linestyle="--", linewidth=2, alpha=0.7, zorder=0)
    axb.set_title("(b) BG Regulation Under Disturbances", fontweight="bold")
    axb.set_ylabel("BG (mg/dL)", fontweight="bold")
    axb.set_ylim(50, 250)
    axb.grid(True, alpha=0.3, linestyle="--")

    # (c) Insulin delivery rate
    for name in included_present:
        df_hist, _ = per_method[name]
        th = (df_hist.index - t0).total_seconds() / 3600.0
        insulin_rate = pd.to_numeric(df_hist["insulin"], errors="coerce").fillna(0.0).to_numpy()
        ls = "--" if name == "Safe-NMPC (RL-Tuned)" else "-"
        axc.plot(th, insulin_rate, color=COLORS[name], linewidth=2, alpha=0.85,
                 linestyle=ls, label=DISPLAY_NAME.get(name, name))
    for i, (mt, ma) in enumerate(zip(first_meal_times, [meal_amounts[i % 3] for i in range(len(first_meal_times))])):
        mc = meal_colors[i % len(meal_colors)]
        axc.axvline(mt, color=mc, linestyle="--", linewidth=2, alpha=0.7, zorder=0)
        axc.annotate(
            f"Meal\n{ma}g",
            xy=(mt, 1.0), xycoords=("data", "axes fraction"),
            xytext=(0, -2), textcoords="offset points",
            ha="center", va="top", fontsize=8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor=mc, alpha=0.25, edgecolor=mc),
            color="black", clip_on=False,
        )
    axc.set_title("(c) Insulin Delivery Profile", fontweight="bold")
    axc.set_ylabel("Insulin (U/min)", fontweight="bold")
    axc.grid(True, alpha=0.3, linestyle="--")

    # (d) BG deviation from target
    for name in included_present:
        df_hist, _ = per_method[name]
        th = (df_hist.index - t0).total_seconds() / 3600.0
        ls = "--" if name == "Safe-NMPC (RL-Tuned)" else "-"
        bg_dev = df_hist["BG"].to_numpy(dtype=float) - 140.0
        axd.plot(th, bg_dev, color=COLORS[name], linewidth=2, alpha=0.85,
                 linestyle=ls, label=DISPLAY_NAME.get(name, name))
    axd.axhline(0.0, color="black", linestyle="--", linewidth=1, alpha=0.5)
    axd.set_title("(d) BG Deviation from Target", fontweight="bold")
    axd.set_ylabel("BG − 140 (mg/dL)", fontweight="bold")
    axd.grid(True, alpha=0.3, linestyle="--")

    # (e) Internal state x6 (insulin action)
    for name in included_present:
        df_hist, state_df = per_method[name]
        th = (df_hist.index - t0).total_seconds() / 3600.0
        ls = "--" if name == "Safe-NMPC (RL-Tuned)" else "-"
        if "x6" in state_df.columns:
            axe.plot(th, state_df["x6"].to_numpy(), color=COLORS[name], linewidth=2,
                     alpha=0.85, linestyle=ls, label=DISPLAY_NAME.get(name, name))
    axe.set_title(r"(e) Internal State: Insulin Action $X$", fontweight="bold")
    axe.set_ylabel("$X$ (a.u.)", fontweight="bold")
    axe.grid(True, alpha=0.3, linestyle="--")

    # (f) Cumulative insulin
    for name in included_present:
        df_hist, _ = per_method[name]
        th = (df_hist.index - t0).total_seconds() / 3600.0
        insulin_rate = pd.to_numeric(df_hist["insulin"], errors="coerce").fillna(0.0).to_numpy()
        cum_insulin = np.cumsum(insulin_rate * dt_min)
        ls = "--" if name == "Safe-NMPC (RL-Tuned)" else "-"
        axf.plot(th, cum_insulin, color=COLORS[name], linewidth=2, alpha=0.85,
                 linestyle=ls, label=DISPLAY_NAME.get(name, name))
    axf.set_title("(f) Injected Insulin (Cumulative)", fontweight="bold")
    axf.set_ylabel("Cumulative insulin (U)", fontweight="bold")
    axf.set_xlabel("Time (hours)", fontweight="bold")
    axf.grid(True, alpha=0.3, linestyle="--")

    # Shared legend above panel (b)
    handles, labels = axb.get_legend_handles_labels()
    if handles:
        ncol = max(1, int(np.ceil(len(labels) / 2.0)))
        ctrl_leg = axb.legend(handles, labels, loc="upper left",
                              bbox_to_anchor=(0.01, 0.99), ncol=ncol,
                              frameon=True, fancybox=True, shadow=False,
                              borderaxespad=0.2, fontsize=10)
        axb.add_artist(ctrl_leg)

    # Disturbance legend in panel (b)
    if disturbance_windows:
        kinds = {str(w.get("kind", "disturbance")).lower() for w in disturbance_windows}
        dist_handles = [Patch(facecolor="white", edgecolor="gray", linewidth=1.0, label="Normal")]
        if "stress" in kinds:
            dist_handles.append(Patch(facecolor="gray", alpha=0.12, edgecolor="gray",
                                      linewidth=1.0, label="Stress"))
        if "activity" in kinds:
            dist_handles.append(Patch(facecolor="#1f77b4", alpha=0.10, edgecolor="#1f77b4",
                                      linewidth=1.0, label="Activity"))
        dist_leg = axb.legend(handles=dist_handles, loc="upper left",
                              bbox_to_anchor=(0.01, 0.80), ncol=len(dist_handles),
                              frameon=True, fancybox=True, fontsize=9, borderaxespad=0.2)
        axb.add_artist(dist_leg)

    fig6.subplots_adjust(left=0.10, right=0.97, top=0.97, bottom=0.05)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig6.savefig(out_path, bbox_inches="tight", facecolor="white", edgecolor="none")
    print(f"  ✓  Saved: {out_path}")
    plt.close(fig6)


# ---------------------------------------------------------------------------
# Figure 3 – normal (meals only)
# ---------------------------------------------------------------------------
print("\n=== Figure 3: normal (meals only) ===")
per_method_normal = load_csvs(NORMAL_CSV_DIR)
meals_normal = build_meals(32.0)
make_6panel(
    per_method_normal,
    meals_normal,
    disturbance_windows=[],
    out_path=PAPER_FIGS / "nmpc_multiday_6panel_normal.pdf",
    sim_duration_h=32.0,
)

# ---------------------------------------------------------------------------
# Figure 4 – high disturbance (stress + activity)
# ---------------------------------------------------------------------------
print("\n=== Figure 4: high-disturbance (stress + activity) ===")
per_method_hd = load_csvs(HIGHT_CSV_DIR)
meals_hd = build_meals(32.0)
make_6panel(
    per_method_hd,
    meals_hd,
    disturbance_windows=STRESS_ACTIVE_WINDOWS,
    out_path=PAPER_FIGS / "nmpc_multiday_6panel.pdf",
    sim_duration_h=32.0,
)

print("\nDone.")
