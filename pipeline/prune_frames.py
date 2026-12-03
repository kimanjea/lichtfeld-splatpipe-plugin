"""Make a frame-by-frame 4D result lighter by dropping, in every frame, the splats that add least to the picture.

Contribution = a splat's total blend weight in renders from every camera of the scene (the gradient of the summed
image with respect to its colour), so a splat hidden behind others, almost transparent or off-screen scores ~0.
On a flame steak frame: dropping the weakest 40% changes the renders by 40 dB PSNR (invisible), 50% by 36 dB.

Each pruned frame_NNNNN.ply gets a frame_NNNNN.ids.npy: which row of the original frame every kept splat was. That
keeps each splat's identity across frames, which frames_to_trigsbin.py needs to fit its path (it reads the ids).

usage: python prune_frames.py <scene job (rig_model/)> <frames folder> <out folder> [--drop 0.5] [--width 640]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import _paths  # noqa: E402,F401
from colmap_bin import read_cameras, read_images  # noqa: E402
from gsplat_moments import load_gsplat, read_ply, write_ply  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("job")
ap.add_argument("frames")
ap.add_argument("out")
ap.add_argument("--drop", type=float, default=0.5, help="share of each frame's splats to drop (weakest first)")
ap.add_argument("--keep", type=int, default=0, help="keep exactly this many splats per frame instead (overrides --drop)")
ap.add_argument("--width", type=int, default=640, help="render width used to score the splats")
ap.add_argument("--sh-degree", type=int, default=-1,
                help="also cut colour detail to this SH degree (1 = 'light': 72 bytes a splat instead of 236)")
a = ap.parse_args()

dev = "cuda"
R = load_gsplat()
job = Path(a.job)
cams = read_cameras(job / "rig_model" / "cameras.bin")
seen, Vs, Ks = set(), [], []
for r in read_images(job / "rig_model" / "images.bin"):
    cam = r["name"].split("/")[0]
    if cam in seen:  # one view per camera (the model holds one image per camera per rig frame)
        continue
    seen.add(cam)
    c = cams[r["camera_id"]]
    s = a.width / c["width"]
    V = torch.eye(4)
    V[:3, :3] = torch.tensor(r["R"])
    V[:3, 3] = torch.tensor(r["t"])
    fx, fy, cx, cy = c["params"][:4]
    Vs.append(V)
    Ks.append(torch.tensor([[fx * s, 0, cx * s], [0, fy * s, cy * s], [0, 0, 1]]))
    H = round(c["height"] * s)
Vs, Ks = torch.stack(Vs).to(dev).float(), torch.stack(Ks).to(dev).float()
W = a.width

files = sorted(Path(a.frames).glob("frame_*.ply"))
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
t0, kept_total, total = time.time(), 0, 0
for f in files:
    props, rows = read_ply(f)
    c = {p: i for i, p in enumerate(props)}
    keep_props = [p for p in props if p not in ("nx", "ny", "nz")]  # normals are always 0 in our frames
    rest = sorted((p for p in keep_props if p.startswith("f_rest_")), key=lambda p: int(p[7:]))
    per = len(rest) // 3
    if 0 <= a.sh_degree and (a.sh_degree + 1) ** 2 - 1 < per:
        # f_rest is channel-major (all R coefficients, then G, then B): keep the first `want` of each channel
        want = (a.sh_degree + 1) ** 2 - 1
        src = [rest[ch * per + j] for ch in range(3) for j in range(want)]
        keep_props = [p for p in keep_props if not p.startswith("f_rest_")]
        at = keep_props.index("opacity")
        keep_props[at:at] = src
    T = lambda n: torch.tensor(rows[:, [c[x] for x in n]], device=dev, dtype=torch.float32)  # noqa: E731
    means = T(["x", "y", "z"])
    quats = torch.nn.functional.normalize(T(["rot_0", "rot_1", "rot_2", "rot_3"]), dim=1)
    scales = torch.exp(T(["scale_0", "scale_1", "scale_2"]))
    opac = torch.sigmoid(T(["opacity"])[:, 0])
    n = len(rows)
    contrib = torch.zeros(n, device=dev)
    for i in range(len(Vs)):
        col = torch.ones(n, 3, device=dev, requires_grad=True)
        img, _, _ = R(means, quats, scales, opac, col, Vs[i:i + 1], Ks[i:i + 1], W, H, sh_degree=None,
                      near_plane=0.01, far_plane=1e10)
        img.sum().backward()
        contrib += col.grad.sum(1)
    k = min(n, a.keep) if a.keep else n - int(a.drop * n)
    ids = torch.sort(torch.topk(contrib, k).indices).values.cpu().numpy()
    names = [p if not p.startswith("f_rest_") else f"f_rest_{i}" for i, p in
             enumerate(keep_props, start=-[q.startswith("f_rest_") for q in keep_props].index(True))]
    write_ply(out / f.name, names, rows[ids][:, [c[p] for p in keep_props]])
    np.save(out / (f.stem + ".ids.npy"), ids.astype(np.int32))
    kept_total += k
    total += n
    if len(list(out.glob("frame_*.ply"))) % 25 == 0:
        print(f"[prune] {f.name}: kept {k} of {n} ({time.time() - t0:.0f}s)", flush=True)
info = {"source": str(Path(a.frames).resolve()), "drop": a.drop, "frames": len(files), "source_splats": total // len(files),
        "kept_splats": kept_total // len(files), "cameras": len(Vs), "sh_degree": a.sh_degree}
(out / "prune_info.json").write_text(json.dumps(info, indent=1))
print(f"[prune] {len(files)} frames -> {out} in {time.time() - t0:.0f}s, {json.dumps(info)}", flush=True)
