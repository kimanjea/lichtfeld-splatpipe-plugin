"""Trim a scene job's starting splat (base/base.ply) to its N most visible splats, so every LichtFeld moment trains
fewer splats. The original is kept as base/base_<count>.ply.

usage (SplatPipe's Python): python trim_base.py <scene job> [--keep 200000]
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

__import__("sys").path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import _paths  # noqa: E402,F401  (tool paths, vendored helpers on sys.path)
from gsplat_moments import read_ply, write_ply  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("job")
ap.add_argument("--keep", type=int, default=200_000)
a = ap.parse_args()
base = Path(a.job) / "base" / "base.ply"
props, rows = read_ply(base)
n = len(rows)
if n <= a.keep:
    sys.exit(f"[trim] {base} has {n:,} splats, already <= {a.keep:,}")
ix = {p: i for i, p in enumerate(props)}
opac = 1 / (1 + np.exp(-rows[:, ix["opacity"]]))
area = np.exp(2 * rows[:, [ix[f"scale_{i}"] for i in range(3)]].mean(1))     # how much screen a splat covers
keep = np.argsort(-(opac * area))[:a.keep]
orig = base.with_name(f"base_{n}.ply")
if not orig.exists():
    shutil.copy(base, orig)
write_ply(base, props, rows[np.sort(keep)])
print(f"[trim] {base}: {n:,} -> {a.keep:,} splats (original kept as {orig.name})")
