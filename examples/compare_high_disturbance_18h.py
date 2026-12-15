"""
Run two 18-hour high-disturbance comparison experiments for the paper:
  (1) stress_day: high food intake + stress-like physiology modifiers
  (2) active_day: lower food intake + activity-like physiology modifiers

This script calls compare_nmpc_for_paper.py twice (reusing the exact same
subfigure layout + metrics pipeline) and then writes a combined summary table.
"""

import json
import os
import subprocess
from datetime import datetime

import pandas as pd


def _run(profile: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    cmd = [
        os.path.join(".venv", "bin", "python"),
        os.path.join("examples", "compare_nmpc_for_paper.py"),
        "--fast",
        "--include-event-triggered",
        "--duration-hours",
        "18",
        "--disturbance-profile",
        profile,
        "--out-dir",
        out_dir,
    ]
    print(f"\n=== Running {profile} → {out_dir} ===")
    subprocess.check_call(cmd, env=dict(os.environ, MPLCONFIGDIR="/tmp/mpl"))


def main() -> None:
    base = os.path.join("results", "paper_comparison_high_disturbance_18h")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_root = os.path.join(base, ts)
    stress_dir = os.path.join(run_root, "stress_day")
    active_dir = os.path.join(run_root, "active_day")

    _run("stress_day", stress_dir)
    _run("active_day", active_dir)

    # Combine JSON summaries into one table
    rows = []
    for scenario_name, folder in [("stress_day", stress_dir), ("active_day", active_dir)]:
        summ_path = os.path.join(folder, "controller_comparison_summary.json")
        with open(summ_path, "r") as f:
            summ = json.load(f)
        # 'metrics_table' is written by compare_nmpc_for_paper.py
        metrics_table = summ.get("metrics_table", {})
        for controller_name, metrics in metrics_table.items():
            row = {"Scenario": scenario_name, "Controller": controller_name}
            row.update(metrics)
            rows.append(row)

    df = pd.DataFrame(rows)
    # Put key columns first if present
    preferred = [
        "Scenario",
        "Controller",
        "RMSE to 140 (mg/dL)",
        "Time in Range 70-180 (%)",
        "Time Below 70 (%)",
        "Time Above 180 (%)",
        "Constraint Violation Rate (%)",
        "Mean Risk Index",
        "Mean Insulin (U/min)",
        "Insulin per Day (U/day)",
    ]
    cols = [c for c in preferred if c in df.columns] + [c for c in df.columns if c not in preferred]
    df = df[cols]

    out_csv = os.path.join(run_root, "high_disturbance_comparison_table.csv")
    df.to_csv(out_csv, index=False)
    print(f"\n✓ Saved combined CSV table: {out_csv}")


if __name__ == "__main__":
    main()

