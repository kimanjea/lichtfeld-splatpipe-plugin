"""Turn a web 4D clip (F4ST, from export_spacetime.py) into one PLY per frame, for LichtFeld's sequencer
(Sequencer > load PLY sequence, or MCP sequencer.load_ply_sequence).

Each frame is worked out exactly as the website player does it (player.js setSTLive): a splat is in the frame while
|t - tau| <= 3.33 * dur, sits at mean + velocity * (t - tau), and its opacity is faded by exp(-0.5 ((t - tau) / dur)^2).
Frames are standard 3DGS PLYs (same SH degree as the clip).

Next to every frame_NNNN.ply goes frame_NNNN.ids.npy: which clip splat each PLY row came from. That is what lets an
edit made in LichtFeld (deleted splats, a crop) be carried back into the clip (f4st_apply_edits.py).

usage: python f4st_to_ply_sequence.py <clip folder or first .f4st part> <out folder> [--every 1] [--min-life 0.0]
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

def read_f4st(clip):
    clip = Path(clip)
    parts = sorted(clip.glob("*.f4st.*")) if clip.is_dir() else sorted(clip.parent.glob(clip.name.rsplit(".", 1)[0] + ".*"))
    blob = b"".join(p.read_bytes() for p in parts)
    assert blob[:4] == b"F4ST", "not an F4ST clip"
    hl = int.from_bytes(blob[4:8], "little")
    head = json.loads(blob[8:8 + hl])
    raw = gzip.decompress(blob[8 + hl:])
    n, cols, off = head["splats"], {}, 0
    for p in head["props"]:
        dt = "<f4" if p in head["f32"] else "<f2"
        size = n * np.dtype(dt).itemsize
        cols[p] = np.frombuffer(raw, dtype=dt, count=n, offset=off).astype(np.float32)
        off += size
    return head, cols


def frame_cols(c, t):
    dt = t - c["tau"]
    alive = np.abs(dt) <= 3.33 * c["dur"]
    ids = np.nonzero(alive)[0]
    d = dt[ids]
    life = np.exp(-0.5 * (d / c["dur"][ids]) ** 2)
    sig = 1 / (1 + np.exp(-c["opacity"][ids]))
    op = np.clip(sig * life, 1e-6, 1 - 1e-6)
    out = {"x": c["x"][ids] + c["vx"][ids] * d, "y": c["y"][ids] + c["vy"][ids] * d, "z": c["z"][ids] + c["vz"][ids] * d}
    return ids, out, np.log(op / (1 - op))


def write_ply(path, cols, names):
    n = len(cols["x"])
    head = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n
    head += "".join(f"property float {k}\n" for k in names) + "end_header\n"
    arr = np.stack([cols[k].astype("<f4") for k in names], 1)
    with open(path, "wb") as f:
        f.write(head.encode())
        f.write(np.ascontiguousarray(arr).tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("out")
    ap.add_argument("--every", type=int, default=1, help="keep every Nth frame")
    ap.add_argument("--first", type=int, default=0, help="first frame to write")
    ap.add_argument("--last", type=int, default=-1, help="last frame to write (default: the clip's last)")
    a = ap.parse_args()
    head, c = read_f4st(a.clip)
    T = head["frames"]
    T_end = T if a.last < 0 else min(T, a.last + 1)
    rest = sorted((p for p in head["props"] if p.startswith("f_rest_")), key=lambda p: int(p.rsplit("_", 1)[1]))
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", *rest, "opacity",
             "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    counts = []
    for t in range(a.first, T_end, a.every):
        ids, pos, opac = frame_cols(c, t)
        cols = {k: c[k][ids] for k in names if k not in ("x", "y", "z", "opacity")}
        cols.update(pos, opacity=opac)
        write_ply(out / f"frame_{t:04d}.ply", cols, names)
        np.save(out / f"frame_{t:04d}.ids.npy", ids.astype(np.int32))
        counts.append(len(ids))
    info = {"clip": str(Path(a.clip).resolve()), "frames": len(counts), "every": a.every, "fps": head["fps"] / a.every,
            "clip_frames": T, "clip_splats": head["splats"], "sh_degree": head.get("sh_degree"),
            "splats_per_frame": {"min": min(counts), "mean": int(np.mean(counts)), "max": max(counts)}}
    (out / "sequence_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
