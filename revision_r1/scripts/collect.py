#!/usr/bin/env python3
"""Collect summary.json files into one CSV per experiment prefix."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "revision_r1" / "raw" / "campaign"
OUT = ROOT / "revision_r1" / "tables"


def collect(prefixes=None):
    rows = []
    for f in RAW.glob("*/*/*/summary.json"):
        r = json.loads(f.read_text())
        job = r.pop("job", {})
        r["tag"] = job.get("id", "").split("/")[0]
        rows.append(r)
    df = pd.DataFrame(rows)
    if prefixes:
        df = df[df.tag.str.match("|".join(prefixes))]
    return df


if __name__ == "__main__":
    df = collect(sys.argv[1:] or None)
    out = OUT / ("summary_" + ("_".join(sys.argv[1:]) or "all") + ".csv")
    df.to_csv(out, index=False)
    print(out, len(df))
