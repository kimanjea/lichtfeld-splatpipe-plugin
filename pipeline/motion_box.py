"""The box around where a 4D clip moves the most: one upright 3D box around the moving splats over the whole clip,
for SplatPipe focus boxes (train_4d focus_boxes / spacetime_scratch.py --focus-boxes).

usage (SplatPipe's Python): python motion_box.py <run or moments folder> <out.json> [--move-min 0.01] [--keep 0.98]
                                               [--pad 0.1]
  run folder:     uses its spacetime.pt (splats whose travel over their life > move-min of the scene)
  moments folder: uses sequence_packable/ frames (splats that stray > 2x their size and > move-min of the scene)
--keep: share of the moving splats inside the box (the rest are strays); --pad: margin as a share of the box size.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
__import__("sys").path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import _paths  # noqa: E402,F401  (tool paths, vendored helpers on sys.path)

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("out")
ap.add_argument("--move-min", type=float, default=0.01)
ap.add_argument("--keep", type=float, default=0.98)
ap.add_argument("--pad", type=float, default=0.1)
ap.add_argument("--max-boxes", type=int, default=3, help="most separate moving things to box (actor, a dog, ...)")
ap.add_argument("--by", choices=["auto", "cameras", "splats"], default="auto",
                help="cameras: splats that sit where the real videos change, in nearly every camera (robust for "
                     "side-by-side rigs like N3DV, whose far background drifts more than the subject moves); splats: "
                     "splats that travel in the LichtFeld moments. auto = cameras when the moments' rig.json has images")
ap.add_argument("--agree", type=float, default=0.9, help="cameras: share of cameras that must see motion there")
ap.add_argument("--min-share", type=float, default=0.15,
                help="a further box only for a cluster with at least this share of the first box's moving points")
a = ap.parse_args()
src = Path(a.src)


def extent_of(x):
    return float(np.linalg.norm(np.percentile(x, 95, 0) - np.percentile(x, 5, 0)))


if (src / "spacetime.pt").exists():
    import torch
    d = torch.load(src / "spacetime.pt", map_location="cpu", weights_only=False)
    p = {k: v.float().numpy() for k, v in d.items()}
    rig = json.loads((src / "rig.json").read_text()) if (src / "rig.json").exists() else {}
    T = int(round(rig.get("seconds", 10) * rig.get("fps", 30)))
    ext = extent_of(p["means"])
    opac = 1 / (1 + np.exp(-p["opac"]))
    dur = np.exp(p["log_dur"])
    span = np.minimum(2.0 * dur, T)
    mv = (np.linalg.norm(p["vel"], axis=1) * span > a.move_min * ext) & (opac > 0.05)
    # each moving splat's path: where it is at the middle and both ends of its life
    pts = np.concatenate([p["means"][mv] + p["vel"][mv] * (s * dur[mv])[:, None] for s in (-1.0, 0.0, 1.0)])
    how = f"spacetime.pt: {int(mv.sum()):,} of {len(mv):,} splats move > {a.move_min:.1%} of the scene"
else:
    from gsplat_moments import read_ply
    frames = sorted((src / "sequence_packable").glob("frame_*.ply")) or sorted((src / "sequence").glob("frame_*.ply"))
    if not frames:
        raise SystemExit(f"{src} has neither spacetime.pt nor sequence frames")
    props, rows = read_ply(frames[len(frames) // 2])
    ix = {q: i for i, q in enumerate(props)}
    XYZ = [ix["x"], ix["y"], ix["z"]]
    rig = json.loads((src / "rig.json").read_text()) if (src / "rig.json").exists() else {}
    by = a.by
    if by == "auto":
        by = "cameras" if rig.get("images") and Path(rig["images"]).is_dir() and Path(rig.get("model", "")).is_dir()             else "splats"
    if by == "cameras":
        import struct
        from PIL import Image
        __import__("sys").path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
        import _paths  # noqa: E402,F401  (tool paths, vendored helpers on sys.path)
        from colmap_io import _qvec_to_rot, read_images_raw
        images, model, cams = Path(rig["images"]), Path(rig["model"]), rig["cams"]
        raw = read_images_raw(model)
        camd = {}
        with open(model / "cameras.bin", "rb") as f:
            (nc,) = struct.unpack("<Q", f.read(8))
            for _ in range(nc):
                cid, mdl, w, h = struct.unpack("<iiQQ", f.read(24))
                npar = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8}[mdl]
                camd[cid] = (mdl, w, h, struct.unpack(f"<{npar}d", f.read(8 * npar)))
        X = rows[:, XYZ]
        opac = 1 / (1 + np.exp(-rows[:, ix["opacity"]]))
        T = len(frames)
        votes = np.zeros(len(X), np.int32)
        seen = np.zeros(len(X), np.int32)
        for cam in cams:
            # where this camera's video changes over the clip (1/8 size, top 3% of pixels by change)
            ims = [np.asarray(Image.open(images / cam / f"{k:05d}.jpg").convert("L").reduce(8), np.float32)
                   for k in range(0, T, max(1, T // 30)) if (images / cam / f"{k:05d}.jpg").exists()]
            st = np.stack(ims).std(0)
            m = st > max(np.percentile(st, 97), 6)
            _, q, t, cid = raw[f"{cam}/00000.jpg"]
            R = _qvec_to_rot(q)
            mdl, w, h, prm = camd[cid]
            fx, fy, cx, cy = (prm[0], prm[1], prm[2], prm[3]) if mdl in (1, 4) else (prm[0], prm[0], prm[1], prm[2])
            pc = X @ R.T + np.array(t)
            z = np.maximum(pc[:, 2], 1e-6)
            sc = m.shape[1] / w
            u = ((fx * pc[:, 0] / z + cx) * sc).astype(np.int64)
            v = ((fy * pc[:, 1] / z + cy) * sc).astype(np.int64)
            ok = (pc[:, 2] > 0.05) & (u >= 0) & (u < m.shape[1]) & (v >= 0) & (v < m.shape[0])
            seen += ok
            hit = np.zeros(len(X), bool)
            hit[ok] = m[v[ok], u[ok]]
            votes += hit
        sel = (votes >= a.agree * np.maximum(seen, 1)) & (seen >= 0.7 * len(cams)) & (opac > 0.05)
        pts = X[sel]
        ext = float(np.linalg.norm(np.quantile(pts, 0.98, 0) - np.quantile(pts, 0.02, 0))) / 0.35 if len(pts) else 1.0
        how = (f"cameras: {int(sel.sum()):,} of {len(X):,} splats sit where the video changes in >= {a.agree:.0%} of "
               f"{len(cams)} cameras")
    else:
        pick = frames[::max(1, len(frames) // 30)]
        P = np.stack([read_ply(f)[1][:, XYZ] for f in pick])                    # (moments, n, 3)
        ext = extent_of(P[len(P) // 2])
        own = np.exp(rows[:, [ix[f"scale_{i}"] for i in range(3)]]).max(1)
        dev = np.linalg.norm(P - P.mean(0), axis=2).max(0)
        mv = (dev > 2.0 * own) & (dev > a.move_min * ext)
        pts = P[:, mv].reshape(-1, 3)
        how = f"{len(pick)} moments: {int(mv.sum()):,} of {len(mv):,} splats move > {a.move_min:.1%} of the scene"

if len(pts) < 50:
    raise SystemExit(f"only {len(pts)} moving points: nothing to box ({how})")


def densest_cluster(x, v=0.25, frac=0.03, peak=0):
    """Moving splats are not only the character (shadows on walls, jitter): keep the connected block of v-sized
    cells grown from the busiest cell, through cells holding at least frac of the peak count (the first cluster's
    peak for later clusters, so the leftover jitter can't flood the scene). Returns (mask, seed cell count)."""
    from collections import deque
    key = np.floor(x / v).astype(np.int64)
    u, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    thr = max(5, frac * (peak or cnt.max()))
    index = {tuple(k): i for i, k in enumerate(u)}
    seed = int(np.argmax(cnt))
    seen, todo = {seed}, deque([seed])
    while todo:
        k = u[todo.popleft()]
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    j = index.get((k[0] + dx, k[1] + dy, k[2] + dz))
                    if j is not None and j not in seen and cnt[j] >= thr:
                        seen.add(j)
                        todo.append(j)
    return np.isin(inv, np.fromiter(seen, np.int64)), int(cnt[seed])


by_cameras = "by" in dir() and by == "cameras"
cell = 0.035 * ext                                  # ~0.25 on a 7-unit scene
# one box per separate moving thing (the main actor with what he handles, a dog, ...): the busiest cluster first,
# then the next ones while they hold at least --min-share of the first one's moving points
boxes, rest, first_n, first_peak = [], pts, 0, 0
q = (1 - a.keep) / 2
while len(boxes) < a.max_boxes and len(rest) >= 50:
    if by_cameras:                                 # cameras agree on one subject region: one box around all of it
        keep, seed_count = np.ones(len(rest), bool), 1
    else:
        keep, seed_count = densest_cluster(rest, cell, peak=first_peak)
    n = int(keep.sum())
    if boxes and (n < a.min_share * first_n or seed_count < 0.25 * first_peak):
        break                                     # what's left is thin jitter, not another subject
    c_pts = rest[keep]
    lo, hi = np.quantile(c_pts, q, axis=0), np.quantile(c_pts, 1 - q, axis=0)
    size = hi - lo
    if boxes and np.linalg.norm(size) > 0.35 * ext:
        print(f"[motion box] skipped a {np.round(size, 2).tolist()} cluster: too big to be one subject")
        break
    first_n, first_peak = first_n or n, first_peak or seed_count
    rest = rest[~keep]
    lo, hi = lo - a.pad * size, hi + a.pad * size
    ctr, half = (lo + hi) / 2, (hi - lo) / 2
    boxes.append({"name": f"Focus {len(boxes) + 1}", "center": ctr.tolist(), "axes": np.diag(half).tolist(),
                  "moving_points": n})
    how += f"; box {len(boxes)}: {n:,} moving points"
    print(f"[motion box] box {len(boxes)}: centre {np.round(ctr, 3).tolist()} size {np.round(hi - lo, 3).tolist()} "
          f"({n:,} moving points)")
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps({"boxes": boxes, "reference": "motion_box.py", "source": str(src), "how": how},
                                  indent=1))
print(f"[motion box] {how} -> {a.out}")
