"""Sample a .trigsbin (as written by frames_to_trigsbin.py: no rotation motion) back into static PLY frames, the way
LichtFeld plays it (clip by active frame range, position = mean + e * L(tau), opacity x Gaussian visibility).
For checking a conversion against the original frames without LichtFeld.

usage: python trigsbin_to_frames.py <clip.trigsbin> <out folder> [--frames 0,15,29,...]
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("clip")
ap.add_argument("out")
ap.add_argument("--frames", default="")
a = ap.parse_args()

raw = Path(a.clip).read_bytes()
assert raw[:8] == b"TRIGSBIN"
_, _, _, mlen, poff, plen, _, _ = struct.unpack("<II6Q", raw[8:64])
man = json.loads(raw[64:64 + mlen])
fps, T = man["timeline"]["frameRate"], man["timeline"]["totalFrames"]


def group(g):
    out = {}
    for name, d in g["tensors"].items():
        n = int(np.prod(d["shape"]))
        out[name] = np.frombuffer(raw, "<f4", n, poff + d["byteOffset"]).reshape(d["shape"])
    return out


static = group(man["static"])
clips = [(c["global"]["activeFrameStart"], c["global"]["activeFrameEndExclusive"], group(c["dynamic"]))
         for c in man["clips"]]
K = man["static"]["shCoeffCount"]
names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", *[f"f_rest_{i}" for i in range(3 * K)], "opacity",
         "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]


def rows(g, xyz, logit):
    n = len(xyz)
    q = g["quats"]
    return np.concatenate([xyz, g["sh0"].reshape(n, 3), g["shN"].transpose(0, 2, 1).reshape(n, 3 * K),
                           logit[:, None], g["scales"], q[:, 3:4], q[:, :3]], 1).astype("<f4")


frames = [int(x) for x in a.frames.split(",")] if a.frames else range(T)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
for t in frames:
    sec = t / fps
    parts = [rows(static, static["means"], static["opacities"])]
    for s, e, g in clips:
        if not s <= t < e:
            continue
        el = (sec - g["times"])[:, None]
        d = np.exp(g["log_durations"])[:, None]
        tau = np.clip(0.5 + 0.25 * el / d, 0, 1)
        u = 1 - tau
        L = g["zeta_base_t"] + u * u * g["zeta_c0_t"] + 2 * u * tau * g["zeta_c1_t"] + tau * tau * g["zeta_c2_t"]
        vis = np.exp(-0.5 * (el[:, 0] / d[:, 0]) ** 2)
        o = np.clip(1 / (1 + np.exp(-g["opacities"])) * vis, 1e-6, 1 - 1e-6)
        parts.append(rows(g, g["means"] + el * L, np.log(o / (1 - o))))
    r = np.concatenate(parts)
    with open(out / f"frame_{t:05d}.ply", "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(r)
                 + "".join(f"property float {k}\n" for k in names) + "end_header\n").encode())
        f.write(r.tobytes())
print(f"[decode] {len(list(frames))} frames -> {out}")
