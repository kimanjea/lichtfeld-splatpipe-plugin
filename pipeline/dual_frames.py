"""Paired frames from a SplatKing dual capture (wide.mov + ultra.mov, recorded in lockstep) for a 2-camera rig solve.

Both videos are decoded side by side, frame n with frame n (SplatKing records them in sync: same frame count, start
offset ~12 ms). In every window of `--window` frames (10 = a third of a second at 30 fps) the instant where BOTH
cameras are sharpest (highest min of the two sharpness scores, variance of the Laplacian) is kept, so every kept
moment is one wide + one ultra photo taken together.

Output (COLMAP rig layout): <out>/images/wide/NNNNN.jpg and <out>/images/ultra/NNNNN.jpg (same name = same instant),
plus frames.json (source frame per name, sharpness, timecodes).

usage: python dual_frames.py <capture folder> <out folder> [--window 10] [--width 1080]
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

__import__("sys").path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import _paths  # noqa: E402,F401  (tool paths, vendored helpers on sys.path)
FF = _paths.FFMPEG
ap = argparse.ArgumentParser()
ap.add_argument("capture")
ap.add_argument("out")
ap.add_argument("--window", type=int, default=10)
ap.add_argument("--width", type=int, default=1080, help="output width (portrait 4K -> 1080x1920)")
a = ap.parse_args()
cap, out = Path(a.capture), Path(a.out)
meta = json.loads((cap / "splatpack.json").read_text())
W, H = a.width, a.width * 16 // 9


def reader(name):
    cmd = [FF, "-hide_banner", "-loglevel", "error", "-hwaccel", "cuda", "-i", str(cap / f"{name}.mov"),
           "-vf", f"scale={W}:{H}:flags=area", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=W * H * 3 * 4)


def sharp(rgb):
    g = rgb[::2, ::2].astype(np.float32).mean(2)
    lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(lap.var())


cams = ["wide", "ultra"]
for c in cams:
    (out / "images" / c).mkdir(parents=True, exist_ok=True)
procs = {c: reader(c) for c in cams}
size = W * H * 3
n, kept, best, t0 = 0, [], None, time.time()
while True:
    frames = {}
    for c in cams:
        buf = procs[c].stdout.read(size)
        if len(buf) < size:
            frames = None
            break
        frames[c] = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
    if frames is None:
        break
    s = {c: sharp(frames[c]) for c in cams}
    score = min(s.values())
    if best is None or score > best[0]:
        best = (score, n, s, {c: frames[c].copy() for c in cams})
    n += 1
    if n % a.window == 0:
        name = f"{len(kept):05d}"
        for c in cams:
            Image.fromarray(best[3][c]).save(out / "images" / c / f"{name}.jpg", quality=95)
        kept.append({"name": name, "frame": best[1], "seconds": round(best[1] / 30, 3),
                     "sharpness": {c: round(v, 1) for c, v in best[2].items()}})
        best = None
        if len(kept) % 100 == 0:
            el = time.time() - t0
            print(f"[frames] {len(kept)} pairs, source frame {n}, {el / 60:.1f} min", flush=True)
if best is not None:
    name = f"{len(kept):05d}"
    for c in cams:
        Image.fromarray(best[3][c]).save(out / "images" / c / f"{name}.jpg", quality=95)
    kept.append({"name": name, "frame": best[1], "seconds": round(best[1] / 30, 3),
                 "sharpness": {c: round(v, 1) for c, v in best[2].items()}})
for p in procs.values():
    p.wait()
info = {"capture": str(cap), "source_frames": n, "window": a.window, "pairs": len(kept), "size": [W, H],
        "minutes": round((time.time() - t0) / 60, 1), "frames": kept}
(out / "frames.json").write_text(json.dumps(info, indent=1))
print(f"[frames] DONE {len(kept)} pairs ({2 * len(kept)} photos) from {n} source frames in {info['minutes']} min", flush=True)
