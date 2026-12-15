#!/usr/bin/env python3
"""
Generate a compact paper figure showing zone detection:
- True zone (from scenario modifiers saved by the env)
- Estimated zone (from GP-based disturbance estimator: kp1_mult_hat / Fsnc_mult_hat)

Outputs a PDF suitable for inclusion in the paper.
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _zone_from_mult(kp1: float, fsnc: float) -> int:
    # 0=normal, 1=activity, 2=stress
    if fsnc > 1.05:
        return 1
    if kp1 > 1.05:
        return 2
    return 0


def _change_times(t: np.ndarray, z: np.ndarray) -> np.ndarray:
    if len(z) < 2:
        return np.array([], dtype=float)
    idx = np.where(z[1:] != z[:-1])[0] + 1
    return t[idx]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to sim history CSV (joined with controller debug columns).")
    ap.add_argument("--out", required=True, help="Output PDF path.")
    args = ap.parse_args()

    df = pd.read_csv(args.csv, parse_dates=["Time"]).set_index("Time")
    t0 = df.index[0]
    th = (df.index - t0).total_seconds().to_numpy() / 3600.0

    # True zone
    kp1_true = pd.to_numeric(df.get("kp1_mult_true", 1.0), errors="coerce").fillna(1.0).to_numpy()
    fsnc_true = pd.to_numeric(df.get("Fsnc_mult_true", 1.0), errors="coerce").fillna(1.0).to_numpy()
    z_true = np.array([_zone_from_mult(a, b) for a, b in zip(kp1_true, fsnc_true)], dtype=int)

    # Estimated zone (from controller debug columns)
    kp1_hat = pd.to_numeric(df.get("kp1_mult_hat", 1.0), errors="coerce").fillna(1.0).to_numpy()
    fsnc_hat = pd.to_numeric(df.get("Fsnc_mult_hat", 1.0), errors="coerce").fillna(1.0).to_numpy()
    z_hat = np.array([_zone_from_mult(a, b) for a, b in zip(kp1_hat, fsnc_hat)], dtype=int)

    t_true_chg = _change_times(th, z_true)
    t_hat_chg = _change_times(th, z_hat)

    fig, ax = plt.subplots(figsize=(6.8, 1.4))

    # Background shading = true zones
    colors = {0: "white", 1: "#1f77b4", 2: "gray"}
    alpha = {0: 0.0, 1: 0.10, 2: 0.12}
    # Draw spans per contiguous segment
    start = 0
    for i in range(1, len(z_true) + 1):
        if i == len(z_true) or z_true[i] != z_true[i - 1]:
            z = int(z_true[i - 1])
            ax.axvspan(th[start], th[i - 1], color=colors[z], alpha=alpha[z], zorder=0)
            start = i

    # Step plots: true vs estimated (slight vertical offset for readability)
    ax.step(th, z_true, where="post", color="black", linewidth=2.0, label="True zone", zorder=3)
    ax.step(th, z_hat + 0.06, where="post", color="crimson", linestyle="--", linewidth=1.6, label="Estimated zone", zorder=4)

    # Change markers
    for x in t_true_chg:
        ax.axvline(x, color="black", linewidth=0.8, alpha=0.35, zorder=2)
    for x in t_hat_chg:
        ax.axvline(x, color="crimson", linewidth=0.8, alpha=0.25, linestyle="--", zorder=2)

    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["Normal", "Activity", "Stress"])
    ax.set_ylim(-0.35, 2.55)
    ax.set_xlim(th.min(), th.max())
    ax.set_xlabel("Time (hours)")
    ax.set_title("Zone detection: estimated vs true (activity/stress/normal)", fontsize=10, fontweight="bold", pad=2)
    ax.grid(True, axis="x", alpha=0.2, linestyle="--")

    ax.legend(loc="upper left", ncol=2, frameon=True, fontsize=8, borderaxespad=0.2)
    fig.tight_layout(pad=0.2)

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)


if __name__ == "__main__":
    main()

