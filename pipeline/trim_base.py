"""Trim a scene job's starting splat (base/base.ply) to N splats, so every LichtFeld moment trains fewer splats.
With --boxes, every splat inside the focus boxes stays (the subject's splats are small, and "most visible" alone
would drop them); the rest are filled with the most visible splats. Always trims from the original, which is kept as
base/base_<count>.ply, and records what it did in base/trim.json.

usage (SplatPipe's Python): python trim_base.py <scene job> [--keep 200000] [--boxes focus_boxes.json]
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

__import__("sys").path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import _paths  # noqa: E402,F401  (tool paths, vendored helpers on sys.path)
from gsplat_moments import read_ply, write_ply  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("job")
ap.add_argument("--keep", type=int, default=200_000)
ap.add_argument("--boxes", default="", help="focus_boxes.json: splats inside these boxes are always kept")
a = ap.parse_args()
folder = Path(a.job) / "base"
base = folder / "base.ply"
originals = sorted(folder.glob("base_*.ply"), key=lambda p: int(p.stem.split("_")[-1]) if p.stem.split("_")[-1].isdigit() else 0)
src = originals[-1] if originals else base
props, rows = read_ply(src)
n = len(rows)
boxes = json.loads(Path(a.boxes).read_text()).get("boxes", []) if a.boxes else []
stamp = {"keep": a.keep, "boxes": boxes}
if n <= a.keep:
    if src != base:
        shutil.copy(src, base)
    (folder / "trim.json").write_text(json.dumps(stamp))
    print(f"[trim] {src.name} has {n:,} splats, already <= {a.keep:,}")
    raise SystemExit(0)
ix = {p: i for i, p in enumerate(props)}
opac = 1 / (1 + np.exp(-rows[:, ix["opacity"]]))
area = np.exp(2 * rows[:, [ix[f"scale_{i}"] for i in range(3)]].mean(1))     # how much screen a splat covers
score = opac * area
xyz = rows[:, [ix["x"], ix["y"], ix["z"]]].astype(np.float64)
inside = np.zeros(n, bool)
for b in boxes:                                       # oriented box: centre + 3 half-axis vectors
    loc = (xyz - np.array(b["center"])) @ np.linalg.inv(np.array(b["axes"], np.float64))
    inside |= (np.abs(loc) <= 1).all(1)
score = np.where(inside, score + score.max() + 1, score)   # inside a box ranks above everything else
keep = np.argsort(-score)[:a.keep]
if src == base:
    shutil.copy(base, folder / f"base_{n}.ply")
write_ply(base, props, rows[np.sort(keep)])
(folder / "trim.json").write_text(json.dumps(stamp))
print(f"[trim] {src.name}: {n:,} -> {a.keep:,} splats, keeping all {min(int(inside.sum()), a.keep):,} inside "
      f"the focus boxes")
