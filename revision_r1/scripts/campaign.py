#!/usr/bin/env python3
"""Run a named experiment in parallel. Finished jobs (summary.json present) are skipped, so
raw outputs are never overwritten.

Usage: python revision_r1/scripts/campaign.py --exp main --workers 7
"""
import argparse
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "revision_r1"))

VER = os.environ.get("R1_VER", "")
RAW = ROOT / "revision_r1" / "raw" / ("campaign" + (f"_{VER}" if VER else ""))


def _work(job):
    from r1sim.runner import run_and_save
    try:
        r = run_and_save(job, RAW)
        return job["id"], r.get("wall_s", 0.0), None
    except Exception:
        return job["id"], 0.0, traceback.format_exc()


def main():
    from r1sim.experiments import EXPERIMENTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=sorted(EXPERIMENTS))
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    jobs = EXPERIMENTS[a.exp]()
    if a.limit:
        jobs = jobs[: a.limit]
    todo = [j for j in jobs if not (RAW / j["id"] / "summary.json").exists()]
    cfg_dir = ROOT / "revision_r1" / "configs" / ("jobs" + (f"_{VER}" if VER else ""))
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / f"{a.exp}.json").write_text(json.dumps(jobs, indent=1))
    print(f"{a.exp}: {len(jobs)} jobs, {len(todo)} to run", flush=True)
    t0 = time.time()
    n = 0
    with Pool(a.workers) as pool:
        for jid, wall, err in pool.imap_unordered(_work, todo):
            n += 1
            if err:
                print(f"FAIL {jid}\n{err}", flush=True)
            elif n % 10 == 0 or n == len(todo):
                print(f"[{n}/{len(todo)}] {time.time() - t0:.0f}s last={jid} ({wall:.0f}s)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
