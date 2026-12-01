"""4DGS with LichtFeld Studio as the trainer: SplatPipe's moment-by-moment method.

Every moment (time step) is a short training run on that moment's fixed-camera frames, started from the previous
moment's splat (LichtFeld --init), so detail carries over and the scene stays stable. Moment 0 starts from the job's
base splat. Cameras, frames and the base come from an existing SplatPipe 4D job, so the result can be scored
against that job's Brush moments on N3DV's held-out cam00.

usage: python lfs_4d.py <splatpipe 4D job dir> <out run dir> [--seconds 1] [--iters 500] [--max-cap 0]
output: <out>/sequence/frame_00000.ply ..., <out>/sequence/train.json, <out>/rig.json, <out>/_cam00, log
"""
import argparse
import json
import shutil
import subprocess
import sys
import time

import numpy as np
from pathlib import Path

__import__("sys").path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import _paths  # noqa: E402,F401  (tool paths, vendored helpers on sys.path)
from colmap_io import read_images_raw, write_images  # noqa: E402

LFS = _paths.LICHTFELD

ap = argparse.ArgumentParser()
ap.add_argument("job")
ap.add_argument("out")
ap.add_argument("--seconds", type=float, default=1.0)
ap.add_argument("--iters", type=int, default=500)
ap.add_argument("--max-cap", type=int, default=0, help="splat budget per moment; 0 = the base splat's count")
ap.add_argument("--strategy", default="mrnf")
ap.add_argument("--config", default="", help="LichtFeld settings file for every moment (e.g. lfs_moment_config.json)")
ap.add_argument("--gentle", action="store_true", help="also turn off LichtFeld's per-photo calibration correction")
ap.add_argument("--still-from-base", action="store_true",
                help="Brush-style chain: only the moving splats carry over; still splats restart from the base every "
                     "moment, and a safety rail caps moving splats at 2x base size / 0.25x scene reach")
a = ap.parse_args()

job, out = Path(a.job), Path(a.out)
rig = json.loads((job / "rig.json").read_text())
model, images = Path(rig["model"]), Path(rig["images"])
fixed = rig["cams"]
steps = int(round(a.seconds * rig["fps"]))
raw = read_images_raw(model)
base = job / "base" / "base.ply"
head = base.read_bytes()[:4096].split(b"end_header")[0].decode("ascii", "replace")
n_base = int(head.split("element vertex ")[1].split()[0])
cap = a.max_cap or n_base


def ply_fields(path):
    raw = Path(path).read_bytes()
    end = raw.index(b"end_header") + len(b"end_header")
    end += 2 if raw[end:end + 2] == b"\r\n" else 1
    head = raw[:end].decode("ascii", "replace")
    n = int(head.split("element vertex ")[1].split()[0])
    names = [ln.split()[-1] for ln in head.splitlines() if ln.startswith("property float")]
    return names, np.frombuffer(raw[end:end + n * 4 * len(names)], "<f4").reshape(n, len(names))


def write_layout(dst, names, data, fields):
    cols = np.stack([data[:, names.index(f)] if f in names else np.zeros(len(data), "<f4") for f in fields], 1).astype("<f4")
    head = ("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(cols)
            + "".join(f"property float {f}\n" for f in fields) + "end_header\n")
    Path(dst).write_bytes(head.encode() + cols.tobytes())


def to_layout(src, dst, fields):
    names, data = ply_fields(src)
    write_layout(dst, names, data, fields)


# LichtFeld's own PLY layout (numeric f_rest order, normals). Every start file is written in it, so LichtFeld never
# reads a Brush-ordered (alphabetical f_rest) file.
LFS_FIELDS = (["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"] + [f"f_rest_{i}" for i in range(45)]
              + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"])


BASE_FIELDS, BASE_DATA = ply_fields(base)

# live view in LichtFeld (External training tab): each finished moment is shown as it lands
sys.path.insert(0, str(Path(__file__).parent))
from live_view import LiveView  # noqa: E402
LV = LiveView(f"SplatPipe 4D moments (LichtFeld): {out.name}", iterations=steps, dataset=str(job))


def show_moment(path, k):
    if not LV.watching:
        LV.progress(k + 1, state="training")
        return
    names, d = ply_fields(path)
    c = lambda fs: d[:, [names.index(f) for f in fs]]  # noqa: E731
    rest = sorted((f for f in names if f.startswith("f_rest_")), key=lambda f: int(f.split("_")[-1]))
    kk = len(rest) // 3
    sh = np.concatenate([c(["f_dc_0", "f_dc_1", "f_dc_2"])[:, None, :],
                         c(rest).reshape(len(d), 3, kk).transpose(0, 2, 1)], 1) if kk else c(["f_dc_0", "f_dc_1", "f_dc_2"])[:, None, :]
    LV.publish(c(["x", "y", "z"]), c(["scale_0", "scale_1", "scale_2"]), c(["rot_0", "rot_1", "rot_2", "rot_3"]),
               d[:, names.index("opacity")], sh, k + 1, moment=k)
(out / "sequence").mkdir(parents=True, exist_ok=True)
(out / "moments").mkdir(exist_ok=True)
base_lfs = out / "moments" / "base_lfs.ply"
write_layout(base_lfs, BASE_FIELDS, BASE_DATA, LFS_FIELDS)
_, BASE_LFS = ply_fields(base_lfs)
moving = None
if a.still_from_base:
    # same moving-splat selection SplatPipe's Brush chain and Pack 4D ('locked') use
    sp = Path(__file__).parent / "sp"
    if not (sp / "faithful4d.py").exists():
        raise SystemExit("run score4d.py --locked once first (it builds pipeline/sp)")
    sys.path.insert(0, str(Path(__file__).parent))
    from sp.faithful4d import moving_splats  # noqa: E402
    moving = moving_splats(base, model, images, fixed)
    ix = {f: i for i, f in enumerate(LFS_FIELDS)}
    SC = [ix[f"scale_{i}"] for i in range(3)]
    lo, hi = np.percentile(BASE_LFS[:, :3], 5, 0), np.percentile(BASE_LFS[:, :3], 95, 0)
    REACH = 0.25 * float(np.linalg.norm(hi - lo))
    rail_hits = 0


def rail(rows):
    """SplatPipe's chained-moment safety rail: moving splats at most 2x their base size and 0.25x scene away."""
    out_ = rows.copy()
    sub, b = out_[moving], BASE_LFS[moving]
    cap_ = b[:, SC] + np.log(2.0)
    big = (sub[:, SC] > cap_).any(1)
    sub[:, SC] = np.minimum(sub[:, SC], cap_)
    d = sub[:, :3] - b[:, :3]
    dist = np.linalg.norm(d, axis=1)
    far = dist > REACH
    sub[far, :3] = b[far, :3] + d[far] * (REACH / dist[far])[:, None]
    out_[moving] = sub
    return out_, int((big | far).sum())

(out / "moments").mkdir(exist_ok=True)
log = open(out / "lfs_4d.log", "a", encoding="utf-8")


def say(s):
    print(s, flush=True)
    log.write(s + "\n")
    log.flush()


if moving is not None:
    say(f"[4d] still-from-base chain: {int(moving.sum()):,} of {len(moving):,} splats move, rail reach {REACH:.3f}")
say(f"[4d] {job.name}: {steps} moments ({a.seconds} s at {rig['fps']} fps), {len(fixed)} cameras, "
    f"{a.iters} iterations per moment, {cap:,} splat budget, start from {base.name} ({n_base:,} splats)")
prev, t_all, times = base_lfs, time.time(), []
for k in range(steps):
    t0 = time.time()
    ds = out / "moments" / f"m{k:05d}"
    shutil.rmtree(ds, ignore_errors=True)
    (ds / "sparse" / "0").mkdir(parents=True)
    (ds / "images").mkdir()
    entries = []
    for i, c in enumerate(fixed):
        _, q, t, cid = raw[f"{c}/00000.jpg"]
        entries.append((i + 1, q, t, cid, f"{c}.jpg"))
        src = images / c / f"{k:05d}.jpg"
        try:
            (ds / "images" / f"{c}.jpg").hardlink_to(src)
        except OSError:
            shutil.copy(src, ds / "images" / f"{c}.jpg")
    write_images(ds / "sparse" / "0" / "images.bin", entries)
    shutil.copy(model / "cameras.bin", ds / "sparse" / "0" / "cameras.bin")
    shutil.copy(model / "points3D.bin", ds / "sparse" / "0" / "points3D.bin")
    res = out / "moments" / f"r{k:05d}"
    shutil.rmtree(res, ignore_errors=True)
    cmd = [str(LFS), "--headless", "--no-splash", "-d", str(ds), "-o", str(res), "--init", str(prev),
           "--iter", str(a.iters), "--max-cap", str(cap), "--strategy", a.strategy, "--export", "ply",
           "--output-name", "moment"]
    if a.config:
        cmd += ["--config", a.config]
    if a.gentle:
        cmd += ["--no-calibration-correction", "--no-exposure-correction"]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    plys = sorted(res.rglob("*.ply"), key=lambda f: f.stat().st_mtime)
    if p.returncode != 0 or not plys:
        say(p.stdout[-3000:] + p.stderr[-2000:])
        raise SystemExit(f"[4d] moment {k} failed (exit {p.returncode})")
    frame = out / "sequence" / f"frame_{k:05d}.ply"
    # The chain stays in LichtFeld's own layout: the next moment starts from this file, and a Brush-ordered file
    # (f_rest_0, f_rest_1, f_rest_10, ...) as the start scrambled the colour detail (3 s run 2026-11-28: -2.6 dB by
    # moment 30). SplatPipe's 4D packer reads moments in the base's field order, so a copy in that order goes to
    # sequence_packable/ for packing only.
    if moving is not None:
        # what plays and what the next moment starts from agree: still splats back to the base, rail on moving ones
        names, got = ply_fields(plys[-1])
        got = np.stack([got[:, names.index(f)] if f in names else np.zeros(len(got), "<f4") for f in LFS_FIELDS], 1)
        got, hit = rail(got)
        got[~moving] = BASE_LFS[~moving]
        rail_hits += hit
        write_layout(frame, LFS_FIELDS, got, LFS_FIELDS)
    else:
        shutil.copy(plys[-1], frame)
    (out / "sequence_packable").mkdir(exist_ok=True)
    to_layout(frame, out / "sequence_packable" / frame.name, BASE_FIELDS)
    for f in res.glob("*.licht"):                # project files aren't needed per moment
        f.unlink()
    prev = frame
    show_moment(frame, k)
    dt = time.time() - t0
    times.append(dt)
    say(f"[4d] moment {k + 1}/{steps}: {dt:.1f} s (eta {(steps - k - 1) * sum(times) / len(times) / 60:.1f} min)")

shutil.copytree(job / "_cam00", out / "_cam00", dirs_exist_ok=True)
# the moments cover only what was trained (e.g. 3 s of a 10 s scene): the spacetime trainer reads its length here
(out / "rig.json").write_text(json.dumps(dict(rig, seconds=steps / rig["fps"], steps=steps), indent=1))
(out / "base").mkdir(exist_ok=True)
shutil.copy(base, out / "base" / "base.ply")
train = {"time_steps": steps, "fps": rig["fps"], "base_steps": 3000, "frame_steps": a.iters,
         "seconds_per_step": round(sum(times) / len(times), 2), "total_minutes": round((time.time() - t_all) / 60, 2),
         "splats": cap, "moment_trainer": f"lichtfeld {a.strategy}", "cameras": len(fixed),
         "config": a.config, "gentle": a.gentle,
         "still_from_base": a.still_from_base, "rail_corrections": rail_hits if moving is not None else 0}
(out / "sequence" / "train.json").write_text(json.dumps(train, indent=1))
LV.finish("completed", iteration=steps)
say(f"[4d] DONE {steps} moments in {train['total_minutes']} min ({train['seconds_per_step']} s per moment)")
