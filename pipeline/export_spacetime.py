"""Export a spacetime 4DGS (spacetime.pt from spacetime_train.py / spacetime_scratch.py) for the web player (F4ST).

Every splat is stored once with its centre time, lifetime and velocity; the player works out any moment itself
(position = mean + velocity * (t - centre), opacity faded by the lifetime), so playback is continuous in time: any
speed, any frame rate, no per-moment data. Nearly invisible splats are dropped (--min-opacity).

File: "F4ST" + u32 header length + JSON header + gzip(planar arrays): x y z as float32, everything else float16, in
header["props"] order.

usage: python export_spacetime.py <spacetime run dir> <scene.json to copy views/rotation/fov from> <out folder>
         [--name n3dv_10s_spacetime] [--min-opacity 0.02] [--sh 3]
"""
import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("scene_from")
ap.add_argument("out")
ap.add_argument("--name", default="")
ap.add_argument("--min-opacity", type=float, default=0.02)
ap.add_argument("--sh", type=int, default=3, help="colour detail kept: 0, 1, 2 or 3 (SH degree)")
ap.add_argument("--part-mb", type=float, default=45, help="split the file into parts (GitHub limits file size)")
a = ap.parse_args()
run, out = Path(a.run), Path(a.out)
name = a.name or run.name
d = {k: v.float().numpy() for k, v in torch.load(run / "spacetime.pt").items()}
train = json.loads((run / "sequence" / "train.json").read_text())
T, fps = int(train["time_steps"]), float(train["fps"])
op = 1 / (1 + np.exp(-d["opac"]))
keep = op >= a.min_opacity
dur = np.exp(d["log_dur"])
keep &= (d["tau"] + 3.4 * dur >= 0) & (d["tau"] - 3.4 * dur <= T - 1)       # alive at some moment of the clip
n = int(keep.sum())
k_sh = (a.sh + 1) ** 2 - 1
cols = {"x": d["means"][keep, 0], "y": d["means"][keep, 1], "z": d["means"][keep, 2],
        "vx": d["vel"][keep, 0], "vy": d["vel"][keep, 1], "vz": d["vel"][keep, 2],
        "tau": d["tau"][keep], "dur": dur[keep], "opacity": d["opac"][keep],
        **{f"scale_{i}": d["scales"][keep, i] for i in range(3)},
        **{f"rot_{i}": d["quats"][keep, i] for i in range(4)},
        **{f"f_dc_{i}": d["sh0"][keep, 0, i] for i in range(3)}}
# PLY order for the colour detail: channel-major (all R coefficients, then G, then B)
for c in range(3):
    for j in range(k_sh):
        cols[f"f_rest_{c * k_sh + j}"] = d["shN"][keep, j, c]
props = list(cols)
payload = b"".join(np.ascontiguousarray(cols[p], dtype="<f4" if p in ("x", "y", "z") else "<f2").tobytes() for p in props)
z = gzip.compress(payload, 9)
scene = json.loads(Path(a.scene_from).read_text())
head = {"version": 1, "splats": n, "frames": T, "fps": fps, "props": props, "sh_degree": a.sh,
        "f32": ["x", "y", "z"], "raw_bytes": len(payload)}
hb = json.dumps(head).encode()
blob = b"F4ST" + len(hb).to_bytes(4, "little") + hb + z
folder = out / name
folder.mkdir(parents=True, exist_ok=True)
for old in folder.glob(f"{name}.f4st.*"):
    old.unlink()
step = int(a.part_mb * 2**20)
parts = []
for i in range(0, len(blob), step):
    pth = folder / f"{name}.f4st.{i // step + 1:02d}"
    pth.write_bytes(blob[i:i + step])
    parts.append(pth.name)
new_scene = {k: v for k, v in scene.items() if k not in ("base", "parts", "bytes", "download_bytes", "format")}
new_scene.update(title=scene.get("title", name), format="f4st", parts=parts, bytes=len(blob), download_bytes=len(blob),
                 frames=T, fps=fps, seconds=T / fps, splats=n, sh_degree=a.sh)
(folder / "scene.json").write_text(json.dumps(new_scene, indent=1))
src_poster = Path(a.scene_from).with_name("poster.jpg")
if src_poster.exists():
    (folder / "poster.jpg").write_bytes(src_poster.read_bytes())
alive = [int((np.abs(t - cols["tau"]) < 3.33 * cols["dur"]).sum()) for t in range(0, T, max(1, T // 30))]
print(json.dumps({"splats": n, "dropped": int((~keep).sum()), "MB": round(len(blob) / 2**20, 1), "parts": parts,
                  "alive_per_moment_mean": int(np.mean(alive)), "sh_degree": a.sh, "folder": str(folder)}, indent=1))
