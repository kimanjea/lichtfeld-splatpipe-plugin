"""4DGS with LichtFeld Studio as the trainer: SplatPipe's moment-by-moment method.

Every moment (time step) is a short training run on that moment's fixed-camera frames, started from the previous
moment's splat (LichtFeld --init), so detail carries over and the scene stays stable. Moment 0 starts from the job's
base splat. Cameras, frames and the base come from an existing SplatPipe 4D job, so the result can be scored
against that job's Brush moments on N3DV's held-out cam00.

Recommended (tested 2026-12-02 on N3DV flame steak, 10 s, RTX 4060 Ti): 10,000 splats, 200 steps per moment, the
travel + recycle-every-25 settings (lfs_moment_config_travel_re25.json), --gentle, and --flow-dir when the clip has a
focus box. These are the defaults below, except --gentle and --flow-dir, which you pass. A 10 s clip then trains in
about 7.5 min and its light frames + Animated SOG (prune_frames.py --drop 0 --sh-degree 1, frames_to_trigsbin.py) come
to about 0.28 GB and 23 MB. Sizes tried: 200k/200 steps 455 MB ASOG, 100k/100 226 MB, 30k/100 68 MB, 20k/150 45 MB,
10k/100 22 MB, 5k/50 11 MB (5k is where the actor itself smears).

usage: python lfs_4d.py <splatpipe 4D job dir> <out run dir> [--seconds 1] [--iters 200] [--splats 10000]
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
ap.add_argument("--iters", type=int, default=200, help="LichtFeld steps per moment")
ap.add_argument("--max-cap", type=int, default=0, help="splat budget per moment; 0 = the base splat's count")
ap.add_argument("--splats", type=int, default=10000,
                help="train with this many splats: the job's base splat is first cut to its strongest N (prune_frames.py, "
                     "scored over every camera) and N is the budget. 0 = the base splat's own count. Ignored with "
                     "--base or --max-cap")
ap.add_argument("--base", default="", help="start from this splat instead of <job>/base/base.ply (e.g. a pruned copy)")
ap.add_argument("--strategy", default="mrnf")
ap.add_argument("--config", default=str(Path(__file__).parent / "lfs_moment_config_travel_re25.json"),
                help="LichtFeld settings file for every moment ('' = LichtFeld's own defaults)")
ap.add_argument("--gentle", action="store_true", help="also turn off LichtFeld's per-photo calibration correction")
ap.add_argument("--still-from-base", action="store_true",
                help="Brush-style chain: only the moving splats carry over; still splats restart from the base every "
                     "moment, and a safety rail caps moving splats at 2x base size / 0.25x scene reach")
ap.add_argument("--adaptive", action="store_true",
                help="motion-adaptive moments: calm moments train --calm-iters at --calm-cap splats; when a moment's "
                     "splats move fast, the next moments (and that moment again) train --fast-iters with a splat bank "
                     "up to --fast-cap (splats in the moving area split, 3DGS-style). Motion is read from each finished "
                     "moment (one moment late); the moment that showed it is trained again with the bank")
ap.add_argument("--calm-iters", type=int, default=200)
ap.add_argument("--fast-iters", type=int, default=400)
ap.add_argument("--calm-cap", type=int, default=150000)
ap.add_argument("--fast-cap", type=int, default=300000)
ap.add_argument("--fast-ratio", type=float, default=2.0,
                help="a moment is fast when its motion is this many times the running median of calm moments")
ap.add_argument("--fast-hold", type=int, default=2, help="moments the bank stays on after the pictures calm down")
ap.add_argument("--resume-from", type=int, default=0, help="continue a stopped clip at this moment (0-based)")
ap.add_argument("--flow-dir", default="",
                help="flow-guided head start: before each moment trains, move the splats in the focus box by the "
                     "optical flow in this folder (flow_precompute.py), fitted to one 3D move across the cameras")
ap.add_argument("--focus-box", default="", help="focus boxes for --flow-dir (default: <job>/focus_boxes.json)")
ap.add_argument("--flow-voxel", type=float, default=0.03,
                help="--flow-dir: splats inside one block this size (m) share one averaged move")
ap.add_argument("--actor-lr-box", action="store_true",
                help="faster splats on the actor only: pass the first focus box to LichtFeld as --cropbox, and "
                     "scale every learning rate outside it by --outside-lr-scale (raise means_lr in the config)")
ap.add_argument("--outside-lr-scale", type=float, default=0.4)
ap.add_argument("--outside-loss-weight", type=float, default=1.0,
                help="--actor-lr-box: weight of pixels outside the box in the loss (LichtFeld's own default is 0.1)")
ap.add_argument("--freeze-outside", action="store_true",
                help="the actor box owns the splat budget: each moment, splats outside the first focus box go to "
                     "LichtFeld as a frozen --add-splat (never pruned, never grown from), so all recycling and growth "
                     "happens on the actor. means_lr is rescaled so the actor-only start keeps the full scene's speed")
ap.add_argument("--freeze-lr-scale", type=float, default=0.1, help="--freeze-outside: learning-rate scale outside")
a = ap.parse_args()
if a.adaptive and a.still_from_base:
    raise SystemExit("--adaptive and --still-from-base can't be combined")

job, out = Path(a.job), Path(a.out)
rig = json.loads((job / "rig.json").read_text())
model, images = Path(rig["model"]), Path(rig["images"])
fixed = rig["cams"]
steps = int(round(a.seconds * rig["fps"]))
raw = read_images_raw(model)
base = Path(a.base) if a.base else job / "base" / "base.ply"
head = base.read_bytes()[:4096].split(b"end_header")[0].decode("ascii", "replace")
n_base = int(head.split("element vertex ")[1].split()[0])
if not a.base and not a.max_cap and a.splats and n_base > a.splats:
    # the recommended small budget: start from the base's strongest a.splats splats
    trimmed = out / "base" / f"base_{a.splats}.ply"
    if not trimmed.exists():
        tmp_in, tmp_out = out / "base" / "_trim_in", out / "base" / "_trim_out"
        tmp_in.mkdir(parents=True, exist_ok=True)
        shutil.copy(base, tmp_in / "frame_00000.ply")
        subprocess.run([sys.executable, str(Path(__file__).parent / "prune_frames.py"), str(job), str(tmp_in),
                        str(tmp_out), "--keep", str(a.splats)], check=True)
        shutil.move(str(tmp_out / "frame_00000.ply"), str(trimmed))
        shutil.rmtree(tmp_in, ignore_errors=True)
        shutil.rmtree(tmp_out, ignore_errors=True)
    print(f"[4d] starting splat cut from {n_base:,} to its strongest {a.splats:,} ({trimmed})", flush=True)
    base, n_base = trimmed, a.splats
ACTOR_BOX, BOX_LO, BOX_HI = "", None, None
if a.actor_lr_box or a.freeze_outside:
    _b = json.loads(Path(a.focus_box or job / "focus_boxes.json").read_text())["boxes"][0]
    _c, _h = _b["center"], [abs(_b["axes"][i][i]) for i in range(3)]
    BOX_LO = np.array([_c[i] - _h[i] for i in range(3)], np.float32)
    BOX_HI = np.array([_c[i] + _h[i] for i in range(3)], np.float32)
    ACTOR_BOX = ",".join(f"{v:.4f}" for v in list(BOX_LO) + list(BOX_HI))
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
    + (f"{a.iters} iterations per moment, {cap:,} splat budget" if not a.adaptive else "adaptive (below)") + f", start from {base.name} ({n_base:,} splats)")
LOSS = __import__("re").compile(r"Loss: ([0-9.]+)")
IX = {f: i for i, f in enumerate(LFS_FIELDS)}
XYZ, OPA = [IX["x"], IX["y"], IX["z"]], IX["opacity"]
SCL = [IX[f"scale_{i}"] for i in range(3)]
_lo, _hi = np.percentile(BASE_LFS[:, :3], 5, 0), np.percentile(BASE_LFS[:, :3], 95, 0)
SCENE = float(np.linalg.norm(_hi - _lo))
rng = np.random.default_rng(0)


def lfs_rows(path):
    names, d = ply_fields(path)
    return np.stack([d[:, names.index(f)] if f in names else np.zeros(len(d), "<f4") for f in LFS_FIELDS], 1)


def motion(before, after):
    """Visible splats that moved further than their own size (and 5x the background jitter) between two files of
    one chain. Only the first --calm-cap slots are compared: they are the same splats in both (LichtFeld keeps slots;
    the bank's extra splats are appended after them). Returns (travel in thousandths of the scene width, their
    indices), or None when the two files don't share slots (the moment the bank was trimmed away)."""
    if len(before) != len(after) and not (len(before) == a.calm_cap < len(after)):
        return None
    n = min(len(before), len(after), a.calm_cap)
    b, c = before[:n], after[:n]
    d = np.linalg.norm(c[:, XYZ] - b[:, XYZ], axis=1)
    v = 1 / (1 + np.exp(-np.minimum(b[:, OPA], c[:, OPA])))
    size = np.exp(b[:, SCL].max(1))
    mov = (d > np.maximum(size, 5 * np.median(d))) & (v > 0.3) & (d < 0.05 * SCENE)
    return float((d[mov] * v[mov]).sum() / SCENE * 1000), np.flatnonzero(mov)


def bank(rows, region, target):
    """The splat bank: split splats inside the moving area (3DGS split: two children at 1/1.6 the size, placed
    within the parent) until the moment has `target` splats. Children go after every existing slot."""
    lo_, hi_ = region
    inside = np.flatnonzero(((rows[:, XYZ] >= lo_) & (rows[:, XYZ] <= hi_)).all(1))
    extra = []
    for _ in range(4):
        need = target - len(rows) - sum(map(len, extra))
        if need <= 0 or not len(inside):
            break
        pick = inside[np.argsort(-rows[inside][:, SCL].max(1))[:need]]
        kid = rows[pick].copy()
        off = rng.standard_normal((len(pick), 3)).astype(np.float32) * np.exp(rows[pick][:, SCL])
        rows[pick, 0:3] -= off * 0.5
        kid[:, 0:3] += off * 0.5
        rows[np.ix_(pick, SCL)] -= np.log(1.6)
        kid[:, SCL] -= np.log(1.6)
        extra.append(kid)
        inside = np.concatenate([inside, len(rows) + sum(map(len, extra[:-1])) + np.arange(len(kid))])
        rows_all = np.concatenate([rows] + extra)
        rows, extra = rows_all, []
    return np.concatenate([rows] + extra) if extra else rows


def in_box(rows):
    return ((rows[:, :3] >= BOX_LO) & (rows[:, :3] <= BOX_HI)).all(1)


SCALE_RE = __import__("re").compile(r"Computed init scene scale from [^:]+: [0-9.eE+-]+ -> ([0-9.eE+-]+)")
FREEZE_CFG = None


def train_moment(k, init, iters, cap_, frozen=None, config=None):
    ds = out / "moments" / f"m{k:05d}"
    if not ds.exists():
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
    cmd = [str(LFS), "--headless", "--no-splash", "-d", str(ds), "-o", str(res), "--init", str(init),
           "--iter", str(iters), "--max-cap", str(cap_), "--strategy", a.strategy, "--export", "ply",
           "--output-name", "moment"]
    if config or a.config:
        cmd += ["--config", str(config or a.config)]
    if frozen is not None:
        cmd += ["--add-splat", str(frozen), "--freeze", "--freeze-lr-scale", str(a.freeze_lr_scale)]
    if a.gentle:
        cmd += ["--no-calibration-correction", "--no-exposure-correction"]
    if a.actor_lr_box:
        cmd += ["--cropbox", ACTOR_BOX, "--cropbox-lr-scale", str(a.outside_lr_scale),
                "--cropbox-loss-weight", str(a.outside_loss_weight)]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    plys = sorted(res.rglob("*.ply"), key=lambda f: f.stat().st_mtime)
    if p.returncode != 0 or not plys:
        say(p.stdout[-3000:] + p.stderr[-2000:])
        raise SystemExit(f"[4d] moment {k} failed (exit {p.returncode})")
    losses = LOSS.findall(p.stdout)
    train_moment.scale = (SCALE_RE.findall(p.stdout + p.stderr) or [None])[-1]
    return plys[-1], (float(losses[-1]) if losses else None)


def photo_motion(k, cache={}):
    """How much the cameras' pictures change from moment k-1 to k: the share of pixels (quarter size, grey) that
    changed by more than 12 grey levels, averaged over the cameras, x1000. Known before the moment trains and free of
    splat bookkeeping (actor1 20 s: 0.08 s per moment; fast stretches 9.4-9.9, 10.9-11.8, 12.7-13.3, 18.7-19.5 s)."""
    from PIL import Image

    def gray(c, j):
        im = Image.open(images / c / f"{j:05d}.jpg")
        im.draft("L", (im.width // 4, im.height // 4))
        return np.asarray(im.convert("L"), np.float32)
    if k == 0:
        return None
    before = cache.get(k - 1) or {c: gray(c, k - 1) for c in fixed}
    now = {c: gray(c, k) for c in fixed}
    cache.clear()
    cache[k] = now
    return float(np.mean([(np.abs(now[c] - before[c]) > 12).mean() for c in fixed])) * 1000


def note_region(pts):
    """Where the bank goes: the moving splats of the last 30 clean calm moments, 2nd-98th percentile box, padded."""
    moving_pts.append(pts)
    del moving_pts[:-30]
    allp = np.concatenate(moving_pts)
    if len(allp) < 20:
        return None
    lo_, hi_ = np.percentile(allp, 2, 0), np.percentile(allp, 98, 0)
    pad = np.maximum(0.25 * (hi_ - lo_), 0.03 * SCENE)
    return lo_ - pad, hi_ + pad


if a.adaptive:
    say(f"[4d] adaptive: calm {a.calm_iters} steps at {a.calm_cap:,} splats; fast {a.fast_iters} steps with a bank "
        f"up to {a.fast_cap:,}; fast = the pictures change > {a.fast_ratio}x their median so far (decided before "
        f"the moment trains), held {a.fast_hold} more moments; the bank goes where calm moments' splats moved")
FW = None
if a.flow_dir:
    if a.adaptive:
        raise SystemExit("--flow-dir works with fixed moments only (not --adaptive)")
    from flow_warp import FlowWarp  # noqa: E402
    FW = FlowWarp(model, a.flow_dir, a.focus_box or job / "focus_boxes.json", LFS_FIELDS,
                  voxel=a.flow_voxel)
    say(f"[4d] flow head start: {len(FW.cams)} cameras' flow from {a.flow_dir}, "
        f"{a.flow_voxel * 100:g} cm blocks")
prev, t_all, times = base_lfs, time.time(), []
prev_rows = BASE_LFS if a.adaptive else None
photo_hist, moving_pts, hold, region, card, since_fast = [], [], 0, None, [], 99
bank_init = out / "moments" / "bank_init.ply"
if a.resume_from:
    # carry on a stopped clip: its frames before --resume-from stay; the chain continues from the last one
    prev = out / "sequence" / f"frame_{a.resume_from - 1:05d}.ply"
    if not prev.exists():
        raise SystemExit(f"[4d] can't resume: {prev} is missing")
    if a.adaptive:
        prev_rows = lfs_rows(prev)
        photo_hist = [v for v in (photo_motion(j) for j in range(1, a.resume_from)) if v is not None]
        last = None
        for j in range(max(3, a.resume_from - 40), a.resume_from):
            f = out / "sequence" / f"frame_{j:05d}.ply"
            n_j = int(f.open("rb").read(4096).split(b"element vertex ")[1].split()[0])
            cur = lfs_rows(f) if n_j == a.calm_cap else None
            if cur is not None and last is not None:
                region = note_region(cur[motion(last, cur)[1]][:, XYZ]) or region
            last = cur
        if region is None:  # no clean calm pair near the end: use the first stretch of the clip
            last = None
            for j in range(3, min(a.resume_from, 60)):
                cur = lfs_rows(out / "sequence" / f"frame_{j:05d}.ply")
                if last is not None and len(cur) == len(last) == a.calm_cap:
                    region = note_region(cur[motion(last, cur)[1]][:, XYZ]) or region
                last = cur
    say(f"[4d] resuming at moment {a.resume_from + 1} from {prev.name}")
for k in range(a.resume_from, steps):
    t0 = time.time()
    frame = out / "sequence" / f"frame_{k:05d}.ply"
    if not a.adaptive:
        start, flow_note = prev, ""
        if FW is not None:
            moved, st = FW(lfs_rows(prev), k)
            start = out / "moments" / "flow_init.ply"
            write_layout(start, LFS_FIELDS, moved, LFS_FIELDS)
            flow_note = (f", flow moved {st['moved']:,} of {st.get('actor', 0):,} actor splats"
                         f" (median {st.get('median_cm', 0):.1f} cm)")
        if a.freeze_outside:
            rows_k = moved if FW is not None else lfs_rows(prev)
            ins = in_box(rows_k)
            actor_init, wall_frozen = out / "moments" / "actor_init.ply", out / "moments" / "wall_frozen.ply"
            write_layout(actor_init, LFS_FIELDS, rows_k[ins], LFS_FIELDS)
            write_layout(wall_frozen, LFS_FIELDS, rows_k[~ins], LFS_FIELDS)
            if FREEZE_CFG is None:
                # LichtFeld sets the position speed from the start splats' spread (median distance to the scene
                # centre): measure it once for the full scene and for the actor alone (1-step runs), keep the ratio
                full_start = out / "moments" / "full_init.ply"
                write_layout(full_start, LFS_FIELDS, rows_k, LFS_FIELDS)
                train_moment(k, full_start, 1, cap)
                s_full = train_moment.scale
                train_moment(k, actor_init, 1, cap, frozen=wall_frozen)
                s_act = train_moment.scale
                if not (s_full and s_act):
                    raise SystemExit("[4d] --freeze-outside: LichtFeld did not report its init scene scale")
                ratio = float(s_full) / float(s_act)
                cfg = json.loads(Path(a.config).read_text()) if a.config else {}
                for key in ("means_lr", "means_lr_end"):
                    if key in cfg:
                        cfg[key] = cfg[key] * ratio
                FREEZE_CFG = out / "moments" / "freeze_config.json"
                FREEZE_CFG.write_text(json.dumps(cfg, indent=1))
                say(f"[4d] freeze outside the actor box: scene scale full {float(s_full):.4f} / actor {float(s_act):.4f}"
                    f" -> means_lr x{ratio:.3f}; outside lr x{a.freeze_lr_scale}")
            got_ply, loss = train_moment(k, actor_init, a.iters, cap, frozen=wall_frozen, config=FREEZE_CFG)
            flow_note += f", actor {int(ins.sum()):,} -> {int(in_box(lfs_rows(got_ply)).sum()):,} splats"
        else:
            got_ply, loss = train_moment(k, start, a.iters, cap)
        if moving is not None:
            # what plays and what the next moment starts from agree: still splats back to the base, rail on moving ones
            got = lfs_rows(got_ply)
            got, hit = rail(got)
            got[~moving] = BASE_LFS[~moving]
            rail_hits += hit
            write_layout(got_ply, LFS_FIELDS, got, LFS_FIELDS)
        mode, iters_k, n_k, travel = "fixed", a.iters, cap, None
    else:
        # Fast or calm is decided from the pictures, before the moment trains. (Reading it from the splats failed:
        # with the bank, LichtFeld re-uses slots, so "motion" kept climbing and a fast stretch never ended.)
        travel = photo_motion(k)
        if travel is not None:
            photo_hist.append(travel)
        ref = np.median(photo_hist) if len(photo_hist) >= 10 else None
        if ref is not None and travel > a.fast_ratio * ref and region is not None:
            hold = a.fast_hold + 1
        fast = hold > 0
        hold = max(0, hold - 1)
        if fast:
            write_layout(bank_init, LFS_FIELDS, bank(prev_rows.copy(), region, a.fast_cap), LFS_FIELDS)
            got_ply, loss = train_moment(k, bank_init, a.fast_iters, a.fast_cap)
        else:
            got_ply, loss = train_moment(k, prev, a.calm_iters, a.calm_cap)
        rows = lfs_rows(got_ply)
        since_fast = 0 if fast else since_fast + 1
        # where the moving splats are: only from clean calm pairs (two calm moments, at least 2 after a bank)
        if not fast and since_fast >= 3 and k >= 3 and len(prev_rows) == len(rows) == a.calm_cap:
            region = note_region(rows[motion(prev_rows, rows)[1]][:, XYZ]) or region
        mode = "fast" if fast else "calm"
        iters_k, n_k = (a.fast_iters if fast else a.calm_iters), len(rows)
        prev_rows = rows
    # The chain stays in LichtFeld's own layout: the next moment starts from this file, and a Brush-ordered file
    # (f_rest_0, f_rest_1, f_rest_10, ...) as the start scrambled the colour detail (3 s run 2026-11-28: -2.6 dB by
    # moment 30). Readers look fields up by name, so no second copy in the base's field order is written any more
    # (it doubled a clip's disk use: 28 GB per 20 s at 200k splats); make_packable.py writes one if a packer needs it.
    shutil.move(got_ply, frame)  # same drive: a rename, not a 50-75 MB copy (r<k> is deleted just below anyway)
    card.append((k, mode, iters_k, n_k, travel, loss, round(time.time() - t0, 2)))
    # this moment's scratch (its pictures and LichtFeld's own result) is never read again: the frame is in sequence/.
    shutil.rmtree(out / "moments" / f"m{k:05d}", ignore_errors=True)
    shutil.rmtree(out / "moments" / f"r{k:05d}", ignore_errors=True)
    prev = frame
    show_moment(frame, k)
    dt = time.time() - t0
    times.append(dt)
    extra = f" {mode} {n_k:,} splats, loss {loss}" if a.adaptive else (f" loss {loss}{flow_note}" if (FW or a.freeze_outside) else "")
    say(f"[4d] moment {k + 1}/{steps}: {dt:.1f} s{extra} (eta {(steps - k - 1) * sum(times) / len(times) / 60:.1f} min)")

# the scorecard: LichtFeld's own final loss per moment (read from its output, so it costs nothing)
(out / "moments.csv").write_text("moment,mode,steps,splats,picture_change,loss,seconds\n" + "".join(
    f"{k},{md},{it},{n},{'' if tr is None else f'{tr:.2f}'},{'' if ls is None else ls},{sec}\n"
    for k, md, it, n, tr, ls, sec in card))
if a.adaptive:
    nf = sum(1 for c in card if c[1] == "fast")
    say(f"[4d] adaptive: {nf} fast moments, {len(card) - nf} calm (of the {len(card)} trained in this run)")

shutil.copytree(job / "_cam00", out / "_cam00", dirs_exist_ok=True)
# the moments cover only what was trained (e.g. 3 s of a 10 s scene): the spacetime trainer reads its length here
(out / "rig.json").write_text(json.dumps(dict(rig, seconds=steps / rig["fps"], steps=steps), indent=1))
(out / "base").mkdir(exist_ok=True)
shutil.copy(base, out / "base" / "base.ply")
train = {"time_steps": steps, "fps": rig["fps"], "base_steps": 3000,
         "frame_steps": f"{a.calm_iters} calm / {a.fast_iters} fast" if a.adaptive else a.iters,
         "seconds_per_step": round(sum(times) / len(times), 2), "total_minutes": round((time.time() - t_all) / 60, 2),
         "splats": f"{a.calm_cap} calm / bank to {a.fast_cap}" if a.adaptive else cap, "moment_trainer": f"lichtfeld {a.strategy}", "cameras": len(fixed),
         "config": a.config, "gentle": a.gentle,
         "still_from_base": a.still_from_base, "rail_corrections": rail_hits if moving is not None else 0}
(out / "sequence" / "train.json").write_text(json.dumps(train, indent=1))
LV.finish("completed", iteration=steps)
say(f"[4d] DONE {steps} moments in {train['total_minutes']} min ({train['seconds_per_step']} s per moment)")
