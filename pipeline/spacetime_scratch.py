"""Spacetime 4DGS trained from scratch (FreeTimeGS-style), on gsplat. Test trainer, compared against the LichtFeld
moment-by-moment clips.

Every splat has a centre time, a lifetime and a velocity:
  position at t = mean + velocity * (t - centre)
  opacity at t  = opacity * exp(-0.5 * ((t - centre) / lifetime)^2)
It starts from the base splat only (the same starting point the moment-by-moment trainers get): every splat alive the
whole clip, not moving. The trainer learns what moves and when:
  - velocity, centre time and lifetime are learned per splat; a small velocity cost keeps the still scene still,
    so it is shared by every moment instead of being re-learned per moment
  - densify (every --densify-every steps): splats the pictures keep pulling on get more detail. A long-lived splat
    pulled mostly around one moment (the flame, a passing hand) gets a SHORT-LIVED copy centred on that moment
    instead of a permanent one; otherwise it is cloned (small) or split (large) as in 3DGS
  - prune: near-transparent splats, splats whose lifetime fell outside the clip
Each render only draws splats alive at that moment.
v2 options (FreeTimeGS): --relocate-every 100 moves dead splats onto busy ones instead of deleting them, so the
count stays at --max-splats; --opac-reg 0.01 lets unneeded splats fade so they get relocated.

usage: python spacetime_scratch.py <run dir: base/, rig.json, images/, _cam00/> <out dir> [--seconds 3] [--iters 30000]
writes <out>/sequence/frame_*.ply (each moment, only the splats alive then) for score4d.py, spacetime.pt, log.
"""
import argparse
import json
import math
import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
__import__("sys").path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import _paths  # noqa: E402,F401  (tool paths, vendored helpers on sys.path)
from gsplat_moments import gauss_window, load_gsplat, read_ply, ssim, write_ply  # noqa: E402
from colmap_io import _qvec_to_rot, read_images_raw  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("out")
ap.add_argument("--seconds", type=float, default=0, help="0 = the run's whole clip")
ap.add_argument("--iters", type=int, default=30000)
ap.add_argument("--max-splats", type=int, default=300_000)
ap.add_argument("--densify-every", type=int, default=300)
ap.add_argument("--grad-thresh", type=float, default=0.0002)
ap.add_argument("--vel-cost", type=float, default=0.002, help="cost on moving, so still things stay still")
ap.add_argument("--short-life", type=float, default=2.0, help="lifetime (moments) of a spawned short-lived copy")
# FreeTimeGS tricks (off by default, so v1 runs stay reproducible)
ap.add_argument("--relocate-every", type=int, default=0,
                help="every N steps, move dead splats (faint or outside the clip) onto busy ones instead of deleting "
                     "them; score = 0.5 * pull + 0.5 * opacity. Keeps the splat count fixed at --max-splats")
ap.add_argument("--init-warm", default="",
                help="hybrid: start from this LichtFeld moment-by-moment run (its sequence_packable/) like the "
                     "website clip, instead of the still base")
ap.add_argument("--warm-slice", type=int, default=6, help="hybrid: moving splats copied every N moments")
ap.add_argument("--warm-life", type=float, default=0.42,
                help="hybrid: each moving copy's lifetime (Gaussian sigma) as a share of the gap between copies; 0.42 "
                     "leaves two copies at ~half opacity halfway between them (fast limbs look see-through there), "
                     "0.6 overlaps them more")
ap.add_argument("--move-min", type=float, default=0.0,
                help="hybrid: a splat counts as moving only if it also strays more than this share of the scene "
                     "(0.01 = 1%%); keeps background jitter in big moments from passing as motion")
ap.add_argument("--warm-budget", type=int, default=0,
                help="hybrid: most splats the warm start may make (moving copies get sparser to fit); "
                     "0 = max(--max-splats, 2x the still splats)")
ap.add_argument("--warm-lr", type=float, default=0.1,
                help="hybrid: position/velocity learning rate x this, so the warm start's placement isn't thrown away")
ap.add_argument("--no-overshoot", action="store_true",
                help="penalize renders brighter than white / darker than black (the loss otherwise clamps them away)")
ap.add_argument("--clock", action="store_true",
                help="v7 (4EVER): every splat has its own optimizer clock: updated only when it gets a gradient, with a "
                     "bigger step the more rarely that happens, so short-lived splats don't fade between their moments")
ap.add_argument("--min-life", type=float, default=0.5,
                help="shortest lifetime (time std, in moments); v7 uses 1.0 so nothing flickers between frames")
ap.add_argument("--footprint-min", action="store_true",
                help="v7 (4EVER): no splat smaller than a pixel at its closest training camera (tiny ones die unseen)")
ap.add_argument("--near-rule", action="store_true",
                help="v7 (4EVER): relocate splats that come close to a training camera (floaters the training views "
                     "can't see but a new view can)")
ap.add_argument("--motion-weight", type=float, default=0.0,
                help="extra weight on pixels that move in the video (hands, flame): 4 = they count 5x")
ap.add_argument("--max-travel", type=float, default=0.0,
                help="a splat may travel at most this many times its own size over its visible life (0 = no limit)")
ap.add_argument("--still-snap", type=float, default=0.0,
                help="after growth ends, splats travelling less than this many times their size become exactly still")
ap.add_argument("--opac-reg", type=float, default=0.0,
                help="opacity cost 'opacity x stopgrad(opacity now)': splats that aren't needed fade, then relocate")
# v8 (ideas from TRiGS / Open4DGS, own implementation; all off by default)
ap.add_argument("--motion-warmup", type=int, default=0,
                help="first N steps train motion only: opacity, centre time and lifetime are frozen, so the trainer "
                     "has to explain the video by moving splats instead of cutting them into short-lived pieces. "
                     "Growth/relocation start after it; frozen groups restart their optimizer memory when released")
ap.add_argument("--fast-frames", type=float, default=1.0,
                help="moments with fast action are picked up to this many times as often (4 = TRiGS's ~4x top-up); "
                     "how fast = share of pixels that change to the next moment, over all cameras")
ap.add_argument("--time-offsets", action="store_true",
                help="learn a small timing correction per camera (at most half a moment, centred, pulled toward 0); "
                     "starts after 25%% of the run. For captures whose cameras are not hardware-synced")
ap.add_argument("--chunk-seconds", type=float, default=0.0,
                help="train in time windows of this length (0.5 s overlap), visiting them in shuffled order; only "
                     "the current window's pictures are held in memory (RAM for long clips)")
ap.add_argument("--chunk-visit", type=int, default=1000, help="steps per window visit")
ap.add_argument("--cams-per-step", type=int, default=1,
                help="render this many cameras of the same moment per step (TRiGS uses 20): one optimizer update per "
                     "batch, so ~1/B of the steps see the same pictures; growth/relocation intervals scale with it")
ap.add_argument("--coarse", type=float, default=0.0,
                help="train at half resolution (1/4 of the pixels) for this share of the steps, then full size "
                     "(coarse-to-fine); e.g. 0.6")
ap.add_argument("--focus-share", type=float, default=0.0,
                help="share of the (full-resolution) steps that render only a box around what moves in the pictures "
                     "(actor, hands) instead of the whole frame: same step count, the effort goes where the motion "
                     "is; e.g. 0.5")
ap.add_argument("--focus-coarse", action="store_true",
                help="focus steps from step 1: also during the half-size (--coarse) first part, cropping the same box "
                     "at half size (default: focus steps only in the full-size part)")
ap.add_argument("--focus-pad", type=int, default=48, help="margin (pixels) around the moving area in a focus step")
ap.add_argument("--focus-min", type=int, default=256, help="smallest focus box side (pixels)")
ap.add_argument("--focus-boxes", default="",
                help="JSON of 3D boxes the user drew in LichtFeld (SplatPipe 'focus boxes'): focus steps render one of "
                     "these boxes (picked at random) instead of the automatic moving area; inside the boxes every "
                     "moving splat is kept in the warm start (no --move-min cut) and relocation sends splats there "
                     "--box-boost times as often. Splat count and steps are unchanged. The file is read again "
                     "whenever it changes during training (Save boxes in LichtFeld): boxes can be added or moved "
                     "mid-run, and each version is kept in <out>/focus_boxes/")
ap.add_argument("--box-solid", action="store_true",
                help="with --focus-boxes: no opacity penalty (--opac-reg) for splats inside the boxes, so the subject's "
                     "moving splats can stay solid instead of fading toward see-through")
ap.add_argument("--box-boost", type=float, default=4.0, help="with --focus-boxes: relocation preference for splats "
                                                               "inside the boxes (1 = none)")
ap.add_argument("--hard-cap", action="store_true",
                help="--max-splats is a hard limit from the start: the warm start's moving copies get at most half of "
                     "it, and the still splats keep only their most visible ones (inside the focus boxes counted "
                     "--box-boost times). Without it the cap only limits growth and the start may be larger")
ap.add_argument("--save-every", type=int, default=0,
                help="also save the clip every N steps (e.g. 10000) to <out>/snapshots/step_N/ (spacetime.pt + "
                     "sequence/frame_*.ply, playable like the final result); 0 = only the final result")
ap.add_argument("--frames-every", type=int, default=1,
                help="write only every Nth moment to sequence/ (a 10 s clip at 800k splats is ~58 GB of frames; "
                     "spacetime.pt, which the web export reads, always holds the whole clip)")
ap.add_argument("--ssim-half", action="store_true", help="compute the SSIM term on half-size pictures (cheaper)")
ap.add_argument("--no-live", action="store_true", help="don't offer a live view to LichtFeld's External training tab")
ap.add_argument("--label", default="", help="name shown in LichtFeld's External training list")
a = ap.parse_args()
dev = "cuda"
torch.manual_seed(0)
np.random.seed(0)
run, out = Path(a.run), Path(a.out)
shutil.rmtree(out, ignore_errors=True)
(out / "sequence").mkdir(parents=True)
log = open(out / "spacetime.log", "w", encoding="utf-8")


def say(s):
    print(s, flush=True)
    log.write(s + "\n")
    log.flush()


rasterization = load_gsplat()
rig = json.loads((run / "rig.json").read_text())
cams = rig["cams"]
T = int(round((a.seconds or rig["seconds"]) * rig["fps"]))

# ---------------------------------------------------------------- start: the base splat, still, alive the whole clip
props, base = read_ply(run / "base" / "base.ply")
ix = {p: i for i, p in enumerate(props)}
XYZ = [ix["x"], ix["y"], ix["z"]]
rest = sorted((p for p in props if p.startswith("f_rest_")), key=lambda p: int(p.split("_")[-1]))
k_rest = len(rest) // 3
sh_degree = int(round(math.sqrt(k_rest + 1))) - 1
n0 = len(base)
extent = float(np.linalg.norm(np.percentile(base[:, XYZ], 95, 0) - np.percentile(base[:, XYZ], 5, 0)))
# user focus boxes (oriented 3D boxes: centre + three half-extent axes, in the training splats' coordinates)
BOX_C = BOX_A = None
BOX_MTIME = 0.0
BOX_HISTORY = []                                                          # (step, boxes) each time the file changed


def read_boxes(path):
    """The boxes in a focus-box file as (centres (nb, 3), axes (nb, 3, 3)), or None if it is missing, empty or
    half-written (the file can change while training runs)."""
    try:
        bx = json.loads(Path(path).read_text(encoding="utf-8"))["boxes"]
        c = np.array([b["center"] for b in bx], np.float64).reshape(-1, 3)
        ax = np.array([b["axes"] for b in bx], np.float64).reshape(-1, 3, 3)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return (c, ax) if len(c) else None


def keep_boxes(step):
    """Keep a copy of the boxes the run uses from this step on."""
    (out / "focus_boxes").mkdir(exist_ok=True)
    shutil.copyfile(a.focus_boxes, out / "focus_boxes" / f"step_{step:06d}.json")
    BOX_HISTORY.append({"step": step, "boxes": len(BOX_C)})


if a.focus_boxes:
    _b = read_boxes(a.focus_boxes)
    if _b is None:
        raise SystemExit(f"{a.focus_boxes} has no boxes")
    BOX_C, BOX_A = _b                                                     # (nb, 3), (nb, 3 axes, 3)
    BOX_MTIME = Path(a.focus_boxes).stat().st_mtime
    keep_boxes(0)


def in_boxes(X):
    """X (n, 3) numpy or torch -> bool mask: inside any user focus box."""
    if BOX_C is None:
        return None
    if torch.is_tensor(X):
        C = torch.tensor(BOX_C, device=X.device, dtype=X.dtype)
        A = torch.tensor(BOX_A, device=X.device, dtype=X.dtype)
        inside = torch.zeros(len(X), dtype=torch.bool, device=X.device)
        for c, ax in zip(C, A):
            u = ((X - c) @ ax.T) / (ax * ax).sum(1)
            inside |= (u.abs() <= 1).all(1)
        return inside
    inside = np.zeros(len(X), bool)
    for c, ax in zip(BOX_C, BOX_A):
        u = ((X - c) @ ax.T) / (ax * ax).sum(1)
        inside |= (np.abs(u) <= 1).all(1)
    return inside


if BOX_C is not None:
    say(f"[sts] focus boxes: {len(BOX_C)} from {Path(a.focus_boxes).name}; {int(in_boxes(base[:, XYZ]).sum()):,} of "
        f"{len(base):,} starting splats inside")
p0 = {"means": base[:, XYZ], "quats": base[:, [ix[f"rot_{i}"] for i in range(4)]],
      "scales": base[:, [ix[f"scale_{i}"] for i in range(3)]], "opac": base[:, ix["opacity"]],
      "sh0": base[:, [ix[f"f_dc_{i}"] for i in range(3)]][:, None, :],
      "shN": base[:, [ix[p] for p in rest]].reshape(n0, 3, k_rest).transpose(0, 2, 1),
      "vel": np.zeros((n0, 3)), "tau": np.full(n0, (T - 1) / 2), "log_dur": np.full(n0, math.log(2.0 * T))}
if a.init_warm:
    # hybrid (v6): start like the website clip, from a LichtFeld moment-by-moment clip. Still splats sit at their
    # average place, alive the whole clip; splats that stray more than 2x their own size are copied every
    # --warm-slice moments, each alive around its moment and moving as the clip did there.
    wf = (sorted((Path(a.init_warm) / "sequence_packable").glob("frame_*.ply"))
          or sorted((Path(a.init_warm) / "sequence").glob("frame_*.ply")))[:T]
    wprops, _ = read_ply(wf[0])
    wix = {p: i for i, p in enumerate(wprops)}
    if not set(props) <= set(wprops):  # LichtFeld's own layout adds normals; fields are read by name
        sys.exit("the warm-start clip's splats have different properties from the base")
    # one moment at a time (300 moments of 500k splats would be ~35 GB at once): positions of every moment, full
    # rows only for the middle moment and, for moving splats, the slice moments
    WX = [wix["x"], wix["y"], wix["z"]]
    P = None
    for k, f in enumerate(wf):
        rows = read_ply(f)[1]
        if P is None:
            P = np.empty((len(wf), len(rows), 3), np.float32)
        P[k] = rows[:, WX]
        if k == T // 2:
            mid = rows.copy()
        del rows
    own = np.exp(mid[:, [wix[f"scale_{i}"] for i in range(3)]]).max(1)
    Pm = P.mean(0)
    dev_max = np.zeros(P.shape[1], np.float32)
    for k in range(len(P)):
        np.maximum(dev_max, np.linalg.norm(P[k] - Pm, axis=1), out=dev_max)
    far = dev_max > a.move_min * extent
    inb = in_boxes(Pm)
    if inb is not None:
        far = far | inb                         # inside the user's boxes, small motion (fingers, a face) counts too
    mov = (dev_max > 2.0 * own) & far
    if a.move_min:
        say(f"[sts] moving = strays > 2x its size and > {a.move_min:.1%} of the scene: {int(mov.sum()):,} of {len(mov):,}"
            + (f" ({int((mov & inb).sum()):,} inside the focus boxes, where the {a.move_min:.1%} cut is off)"
               if inb is not None else ""))
    ns, nm = int((~mov).sum()), int(mov.sum())
    keep_still = ~mov
    if a.hard_cap:
        # light by design: the moving copies (the subject) get at most half of the cap, the still scene the rest,
        # keeping its most visible splats (those inside the focus boxes count box_boost times)
        cap = a.max_splats
        sc = mid[:, [wix[f"scale_{i}"] for i in range(3)]].astype(np.float64)
        score = (1 / (1 + np.exp(-mid[:, wix["opacity"]].astype(np.float64)))) * np.exp(2 * sc.mean(1))
        if inb is not None:
            score = np.where(inb, score * max(1.0, a.box_boost), score)
        move_budget = cap // 2
        if nm > move_budget:                    # not even one copy each fits: keep the most visible movers moving
            keep_m = np.zeros(len(mov), bool)
            keep_m[np.argsort(-np.where(mov, score, -np.inf))[:move_budget]] = True
            mov = mov & keep_m
            nm = int(mov.sum())
        while nm and nm * len(range(0, T, a.warm_slice)) > move_budget:
            a.warm_slice += 1
        still_budget = cap - nm * len(range(0, T, a.warm_slice))
        keep_still = ~mov
        if int(keep_still.sum()) > still_budget:
            ks = np.zeros(len(mov), bool)
            ks[np.argsort(-np.where(keep_still, score, -np.inf))[:still_budget]] = True
            keep_still = ks & ~mov
        say(f"[sts] hard cap {cap:,}: {nm:,} moving splats copied every {a.warm_slice} moments, "
            f"{int(keep_still.sum()):,} of {int((~mov).sum()):,} still splats kept (the most visible)")
        ns = int(keep_still.sum())
    else:
        budget = a.warm_budget or max(a.max_splats, 2 * ns)             # keep the moving copies from swamping the GPU on big moments
        if nm and ns + nm * len(range(0, T, a.warm_slice)) > budget:
            a.warm_slice = max(a.warm_slice, math.ceil(nm * T / max(1, budget - ns)))
            say(f"[sts] {nm:,} moving splats per moment: copied every {a.warm_slice} moments to stay near {budget:,}")

    class _Moments:                                     # Sw[k] -> that moment's rows (read on demand, cached)
        def __init__(self):
            self.c = {T // 2: mid}

        def __getitem__(self, k):
            if k not in self.c:
                self.c = {T // 2: mid, k: read_ply(wf[k])[1]}
            return self.c[k]

    Sw = _Moments()

    def wsplit(rows):
        n = len(rows)
        return {"means": rows[:, WX], "quats": rows[:, [wix[f"rot_{i}"] for i in range(4)]],
                "scales": rows[:, [wix[f"scale_{i}"] for i in range(3)]], "opac": rows[:, wix["opacity"]],
                "sh0": rows[:, [wix[f"f_dc_{i}"] for i in range(3)]][:, None, :],
                "shN": rows[:, [wix[p] for p in rest]].reshape(n, 3, k_rest).transpose(0, 2, 1)}

    still = mid[keep_still].copy()
    still[:, WX] = Pm[keep_still]
    parts = {g: [v] for g, v in wsplit(still).items()}
    parts["vel"] = [np.zeros((ns, 3))]
    parts["tau"] = [np.full(ns, (T - 1) / 2)]
    parts["log_dur"] = [np.full(ns, math.log(2.0 * T))]
    for k in range(0, T, a.warm_slice):
        for g, v in wsplit(Sw[k][mov]).items():
            parts[g].append(v)
        lo, hi = max(0, k - 1), min(T - 1, k + 1)
        parts["vel"].append((P[hi][mov] - P[lo][mov]) / max(1, hi - lo))
        parts["tau"].append(np.full(nm, float(k)))
        parts["log_dur"].append(np.full(nm, math.log(a.warm_life * a.warm_slice)))
    p0 = {g: np.concatenate(v) for g, v in parts.items()}
    n0 = len(p0["means"])
    if a.max_splats < n0:
        a.max_splats = n0
    del Sw, P
params = {g: torch.nn.Parameter(torch.tensor(np.ascontiguousarray(v), device=dev, dtype=torch.float32)) for g, v in p0.items()}
if a.init_warm:
    say(f"[sts] {T} moments, warm start from {Path(a.init_warm).name}: {ns:,} still + {nm:,} moving x "
        f"{len(range(0, T, a.warm_slice))} slices = {n0:,} splats (scene {extent:.2f})")
else:
    say(f"[sts] {T} moments, start {n0:,} splats from the base (scene {extent:.2f}), all still and alive the whole clip")

LR0 = {"means": 1.6e-4 * extent, "vel": 0.5e-4 * extent, "tau": 0.01, "log_dur": 0.002, "quats": 1e-3, "scales": 5e-3,
       "opac": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
if a.init_warm:
    LR0["means"] *= a.warm_lr
    LR0["vel"] *= a.warm_lr
opt = {g: torch.optim.Adam([params[g]], lr=LR0[g], eps=1e-15) for g in params}


class ClockAdam:
    """4EVER's observation clock: Adam where each splat keeps its own step count and moments, is updated only in
    iterations where it gets a gradient, and takes a step scaled by (1 / observation rate)^gamma."""
    GAMMA = {"shN": 0.0}                               # colour detail: no boost, so rarely seen splats stay plain

    def __init__(self, n):
        self.m = {g: torch.zeros_like(v) for g, v in params.items()}
        self.v = {g: torch.zeros_like(v) for g, v in params.items()}
        self.steps = torch.zeros(n, device=dev)
        self.rate = torch.ones(n, device=dev)          # share of recent iterations with a gradient (moving average)
        self.last = torch.zeros(n, device=dev)         # iteration of the last update

    def step(self, lrs, it):
        obs = None
        for g in ("opac", "means", "sh0"):
            gr = params[g].grad
            if gr is not None:
                o = gr.reshape(len(gr), -1).abs().sum(1) > 0
                obs = o if obs is None else obs | o
        if obs is None:
            return
        self.rate.mul_(0.99).add_(0.01 * obs.float())
        idx = torch.nonzero(obs).squeeze(1)
        if len(idx) == 0:
            return
        self.steps[idx] += 1
        self.last[idx] = it
        t = self.steps[idx]
        boost = 1.0 / self.rate[idx].clamp_min(0.01)
        for g, prm in params.items():
            gr = prm.grad
            if gr is None:
                continue
            gi = gr[idx]
            shp = (-1,) + (1,) * (gi.dim() - 1)
            mi = self.m[g][idx] * 0.9 + 0.1 * gi
            vi = self.v[g][idx] * 0.999 + 0.001 * gi * gi
            self.m[g][idx] = mi
            self.v[g][idx] = vi
            mh = mi / (1 - 0.9 ** t).view(shp)
            vh = vi / (1 - 0.999 ** t).view(shp)
            sc = (boost ** self.GAMMA.get(g, 0.5)).view(shp)
            prm.data[idx] -= lrs[g] * sc * mh / (vh.sqrt() + 1e-15)

    def edit(self, keep, nadd, it):
        for d in (self.m, self.v):
            for g in d:
                old = d[g][keep]
                d[g] = torch.cat([old, torch.zeros((nadd,) + old.shape[1:], device=dev)]) if nadd else old
        self.steps = torch.cat([self.steps[keep], torch.zeros(nadd, device=dev)])
        self.rate = torch.cat([self.rate[keep], torch.ones(nadd, device=dev)])
        self.last = torch.cat([self.last[keep], torch.full((nadd,), float(it), device=dev)])

    def reset(self, di, it):
        for d in (self.m, self.v):
            for g in d:
                d[g][di] = 0
        self.steps[di] = 0
        self.rate[di] = 1
        self.last[di] = it


CLK = ClockAdam(len(params["means"])) if a.clock else None
CUR = {"it": 0}


def lrs_now(it):
    f = it / a.iters
    return {g: LR0[g] * (0.01 ** f if g in ("means", "vel") else 1.0) for g in params}


def lr_at(it):
    f = it / a.iters                                   # positions and velocities cool down 100x over the run
    for g in ("means", "vel"):
        for pg in opt[g].param_groups:
            pg["lr"] = LR0[g] * (0.01 ** f)


def edit(keep, add=None):
    """Remove splats (keep = bool mask) and/or append new ones, carrying the optimizer's memory along."""
    for g in list(params):
        old = params[g]
        st = opt[g].state.get(old, {})
        new = old.data[keep]
        ea, eb = (st["exp_avg"][keep], st["exp_avg_sq"][keep]) if st else (None, None)
        if add is not None:
            new = torch.cat([new, add[g]])
            if st:
                z = torch.zeros_like(add[g])
                ea, eb = torch.cat([ea, z]), torch.cat([eb, z])
        p = torch.nn.Parameter(new)
        params[g] = p
        o = torch.optim.Adam([p], lr=opt[g].param_groups[0]["lr"], eps=1e-15)
        if st:
            o.state[p] = {"step": st["step"], "exp_avg": ea, "exp_avg_sq": eb}
        opt[g] = o
    if CLK is not None:
        CLK.edit(keep, 0 if add is None else len(add["means"]), CUR["it"])


# ---------------------------------------------------------------- cameras and pictures
raw = read_images_raw(Path(rig["model"]))
camfile = {}
with open(Path(rig["model"]) / "cameras.bin", "rb") as f:
    (nc,) = struct.unpack("<Q", f.read(8))
    for _ in range(nc):
        cid, model, w, h = struct.unpack("<iiQQ", f.read(24))
        npar = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8}[model]
        camfile[cid] = (model, w, h, struct.unpack(f"<{npar}d", f.read(8 * npar)))
views, Ks = [], []
for c in cams:
    _, q, t, cid = raw[f"{c}/00000.jpg"]
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = _qvec_to_rot(q), t
    views.append(m)
    model, w, h, prm = camfile[cid]
    fx, fy, cx, cy = (prm[0], prm[1], prm[2], prm[3]) if model in (1, 4) else (prm[0], prm[0], prm[1], prm[2])
    Ks.append([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
W, H = int(w), int(h)
viewmats = torch.tensor(np.array(views), device=dev, dtype=torch.float32)
Ks = torch.tensor(np.array(Ks), device=dev, dtype=torch.float32)
from PIL import Image  # noqa: E402

t0 = time.time()


def load_pic(ci, k):
    return np.asarray(Image.open(Path(rig["images"]) / cams[ci] / f"{k:05d}.jpg").convert("RGB"))


class Pictures:
    """All pictures in RAM, or (--chunk-seconds) only the current time window's (+1 moment for the motion weight)."""
    def __init__(self):
        self.lo, self.hi, self.buf = 0, T, None
        if not a.chunk_seconds:
            self.buf = np.zeros((len(cams), T, H, W, 3), np.uint8)
            for ci in range(len(cams)):
                for k in range(T):
                    self.buf[ci, k] = load_pic(ci, k)

    @staticmethod
    def load(lo, hi):
        lo, hi = max(0, lo), min(T, hi + 2)          # +1 moment past the window for the motion weight
        buf = np.zeros((len(cams), hi - lo, H, W, 3), np.uint8)
        for ci in range(len(cams)):
            for k in range(lo, hi):
                buf[ci, k - lo] = load_pic(ci, k)
        return lo, hi, buf

    def use(self, loaded):
        self.buf = None
        self.lo, self.hi, self.buf = loaded

    def __getitem__(self, ck):
        ci, k = ck
        return self.buf[ci, k - self.lo]


imgs = Pictures()
CHUNKS = []
if a.chunk_seconds:
    L, ov = max(2, int(round(a.chunk_seconds * rig["fps"]))), int(round(0.5 * rig["fps"]))
    s = 0
    while True:
        CHUNKS.append((s, min(T - 1, s + L - 1)))
        if s + L >= T:
            break
        s += L - ov
    say(f"[sts] chunked: {len(CHUNKS)} windows of {L} moments ({a.chunk_seconds:g} s, 0.5 s overlap), "
        f"{a.chunk_visit} steps per visit; pictures loaded per window")
else:
    say(f"[sts] {len(cams)} cameras x {T} moments = {len(cams) * T} pictures at {W}x{H} in {time.time() - t0:.0f} s")

# --fast-frames: how much each moment moves (share of pixels changing to the next moment, all cameras, 1/4 size)
FRAME_P = np.full(T, 1.0 / T)
if a.fast_frames > 1 and T > 1:
    mv = np.zeros(T)
    for ci in range(len(cams)):
        prev = load_pic(ci, 0)[::4, ::4].astype(np.int16)
        for k in range(T):
            nxt = load_pic(ci, k + 1 if k + 1 < T else k - 1)[::4, ::4].astype(np.int16)
            mv[k] += (np.abs(prev - nxt).mean(2) > 12).mean()
            prev = nxt
    mv /= len(cams)
    med, p90 = np.median(mv), np.percentile(mv, 90)
    wgt = 1 + (a.fast_frames - 1) * np.clip((mv - med) / max(p90 - med, 1e-9), 0, 1)
    FRAME_P = wgt / wgt.sum()
    say(f"[sts] fast frames: motion per moment median {med:.4f}, top 10% from {p90:.4f}; "
        f"{int((wgt > 1.5).sum())} moments picked up to {a.fast_frames:g}x as often")

# --time-offsets: per-camera timing correction (moments), off = 0.5 * tanh(raw), centred
OFF_RAW = torch.zeros(len(cams), device=dev, requires_grad=True)
OFF_OPT = torch.optim.Adam([OFF_RAW], lr=3e-3)
OFF_START = int(0.25 * a.iters)


def cam_offset(ci, it):
    if not a.time_offsets or it < OFF_START:
        return None
    off = 0.5 * torch.tanh(OFF_RAW)
    return (off - off.mean())[ci]


def at_time(t, cut=0.01):
    dt = t - params["tau"]
    life = torch.exp(-0.5 * (dt / torch.exp(params["log_dur"])) ** 2)
    alive = life > cut
    return alive, params["means"][alive] + params["vel"][alive] * dt[alive, None], torch.sigmoid(params["opac"][alive]) * life[alive]


# ---------------------------------------------------------------- training
win = gauss_window(device=dev)
ssim_w = 0.2
stop_densify = int(0.6 * a.iters)
stop_reloc = int(0.9 * a.iters) if a.relocate_every else 0
acc = {k: torch.zeros(len(params["means"]), device=dev) for k in ("g", "n", "gt", "gt2")}
t0 = time.time()
stats = {"alive": 0, "loss": 0.0, "spawn": 0, "clone": 0, "split": 0, "prune": 0, "reloc": 0}


def dead_mask():
    op = torch.sigmoid(params["opac"].data)
    durn = torch.exp(params["log_dur"].data)
    tau = params["tau"].data
    dead = (op < 0.005) | (tau + 3 * durn < 0) | (tau - 3 * durn > T - 1)
    if CLK is not None:                              # never observed for a long while: relocate (4EVER)
        dead |= (CUR["it"] - CLK.last) > max(200.0, 2.2 * T)
    if a.near_rule:                                  # floaters close to a training camera (4EVER)
        rad = 3.33 * torch.exp(params["scales"].data).max(1).values
        dmin = torch.cdist(params["means"].data, CAM_C).min(1).values
        dead |= (dmin - rad) < NEAR_THR
    return dead


def relocate():
    """FreeTimeGS: dead splats are not deleted but moved onto busy ones (score 0.5 * pull + 0.5 * opacity), sharing
    that splat's opacity (MCMC style), with the same moment, lifetime and motion. The splat count never changes."""
    dead = dead_mask()
    nd = int(dead.sum())
    live = torch.nonzero(~dead).squeeze(1)
    if nd == 0 or len(live) == 0:
        return
    pull = (acc["g"] / acc["n"].clamp_min(1))[live]
    score = 0.5 * pull / pull.max().clamp_min(1e-12) + 0.5 * torch.sigmoid(params["opac"].data[live])
    if BOX_C is not None and a.box_boost != 1:
        # user focus boxes: freed splats land inside the boxes box_boost times as often (count unchanged)
        score = torch.where(in_boxes(params["means"].data[live]), score * a.box_boost, score)
    tgt = live[torch.multinomial(score + 1e-8, nd, replacement=nd > len(live))]
    di = torch.nonzero(dead).squeeze(1)
    for g in params:
        params[g].data[di] = params[g].data[tgt]
    o = torch.sigmoid(params["opac"].data[tgt]).clamp(max=1 - 1e-6)
    o2 = (1 - torch.sqrt(1 - o)).clamp(1e-4, 1 - 1e-4)
    params["opac"].data[tgt] = torch.log(o2 / (1 - o2))
    params["opac"].data[di] = params["opac"].data[tgt]
    params["means"].data[di] += torch.randn_like(params["means"].data[di]) * torch.exp(params["scales"].data[di]) * 0.5
    for g in params:
        st = opt[g].state.get(params[g])
        if st:
            st["exp_avg"][di] = 0
            st["exp_avg_sq"][di] = 0
    for kk in acc:
        acc[kk][di] = 0
    if CLK is not None:
        CLK.reset(di, CUR["it"])
    stats["reloc"] += nd
# 4EVER extras: camera centres (near rule), each splat's pixel size at its closest training camera (size floor)
CAM_C = torch.linalg.inv(viewmats)[:, :3, 3]
FX = Ks[:, 0, 0]
NEAR_THR = 0.0
if a.near_rule:
    _sub = params["means"].data[::max(1, len(params["means"]) // 50000)]
    NEAR_THR = 0.5 * float(torch.quantile(torch.cdist(_sub, CAM_C).min(1).values, 0.01))
    say(f"[sts] near rule: splats closer than {NEAR_THR:.3f} to a training camera get relocated")


def footprint_floor():
    X = params["means"].data
    best = torch.full((len(X),), float("inf"), device=dev)
    for c in range(len(viewmats)):
        zc = (X @ viewmats[c, :3, :3].T + viewmats[c, :3, 3])[:, 2]
        best = torch.where(zc > 0.01, torch.minimum(best, zc / FX[c]), best)
    return torch.log(best / 3.33)                   # semi-axis (3.33 std) at least one pixel


BATCH = max(1, min(a.cams_per_step, len(cams)))
if BATCH > 1:
    if a.time_offsets:
        say("[sts] --time-offsets renders one camera per step (each camera has its own time); batching off")
        BATCH = 1
    else:
        a.densify_every = max(50, a.densify_every // BATCH)
        if a.relocate_every:
            a.relocate_every = max(25, a.relocate_every // BATCH)
        say(f"[sts] {BATCH} cameras per step: growth every {a.densify_every}, relocation every {a.relocate_every} steps")
START = max(600 // BATCH, a.motion_warmup)        # growth / relocation wait for the motion-only warm-up
WARM_FROZEN = ("opac", "tau", "log_dur")
if a.motion_warmup:
    say(f"[sts] motion-only warm-up: first {a.motion_warmup:,} steps train motion only "
        f"(opacity, centre time and lifetime frozen); growth starts after it")
if a.time_offsets:
    say(f"[sts] learning per-camera timing offsets from step {OFF_START:,} (at most half a moment)")

# live view in LichtFeld (External training tab)
LV = None
if not a.no_live:
    from live_view import LiveView
    c2w = torch.linalg.inv(viewmats).cpu().numpy()
    kk = Ks.cpu().numpy()
    LV = LiveView(a.label or f"SplatPipe spacetime 4D: {out.name}", iterations=a.iters, dataset=str(run),
                  cameras=[{"name": c, "c2w": c2w[i], "fx": kk[i, 0, 0], "fy": kk[i, 1, 1], "cx": kk[i, 0, 2],
                            "cy": kk[i, 1, 2], "width": W, "height": H} for i, c in enumerate(cams)])
LV_K = 0

from concurrent.futures import ThreadPoolExecutor  # noqa: E402
PREFETCH = ThreadPoolExecutor(max_workers=1) if CHUNKS else None
ORDER, NEXT = [], None


def next_window():
    if not ORDER:
        ORDER.extend(np.random.permutation(len(CHUNKS)).tolist())
    return CHUNKS[ORDER.pop()]


FLOOR = None
WIN = (0, T - 1)
FOCUS_LOG = {"n": 0, "px": 0.0}


def write_clip(folder):
    """Write the clip as it is now: spacetime.pt and one PLY per moment (only the splats alive then)."""
    (folder / "sequence").mkdir(parents=True, exist_ok=True)
    torch.save({g: v.detach().cpu() for g, v in params.items()}, folder / "spacetime.pt")
    counts = []
    P = len(props)
    with torch.no_grad():
        for k in range(T):
            alive, means, opac = at_time(float(k), cut=1 / 255)
            n = int(alive.sum())
            if k % max(1, a.frames_every):  # spacetime.pt holds the whole clip; frames are only for watching
                counts.append(n)
                continue
            rows = np.zeros((n, P), np.float32)
            rows[:, XYZ] = means.cpu().numpy()
            rows[:, [ix[f"rot_{i}"] for i in range(4)]] = params["quats"][alive].cpu().numpy()
            rows[:, [ix[f"scale_{i}"] for i in range(3)]] = params["scales"][alive].cpu().numpy()
            o = opac.clamp(1e-6, 1 - 1e-6)
            rows[:, ix["opacity"]] = torch.log(o / (1 - o)).cpu().numpy()
            rows[:, [ix[f"f_dc_{i}"] for i in range(3)]] = params["sh0"][alive][:, 0].cpu().numpy()
            rows[:, [ix[p] for p in rest]] = params["shN"][alive].transpose(1, 2).reshape(n, -1).cpu().numpy()
            write_ply(folder / "sequence" / f"frame_{k:05d}.ply", props, rows)
            counts.append(n)
    return counts


if a.save_every > 0:
    say(f"[sts] saving the clip every {a.save_every:,} steps to {out / 'snapshots'}")
if a.focus_share > 0:
    say(f"[sts] focus steps: {a.focus_share:.0%} of the {'steps (from step 1)' if a.focus_coarse else 'full-resolution steps'} render only a box around "
        + (f"one of the user's {len(BOX_C)} focus boxes" if BOX_C is not None else "what moves")
        + f" (margin {a.focus_pad} px, at least {a.focus_min} px)")
for it in range(1, a.iters + 1):
    CUR["it"] = it
    if a.focus_boxes and it % 100 == 0:
        # boxes saved again in LichtFeld while this runs: use the new set from now on
        try:
            mt = Path(a.focus_boxes).stat().st_mtime
        except OSError:
            mt = BOX_MTIME
        if mt != BOX_MTIME:
            _b = read_boxes(a.focus_boxes)
            if _b is None:
                if time.time() - mt > 5:                                  # not just half-written: keep the old boxes
                    BOX_MTIME = mt
                    say(f"[sts] step {it}: {Path(a.focus_boxes).name} changed but has no boxes; keeping the "
                        f"{len(BOX_C)} box(es) in use")
            else:
                BOX_MTIME = mt
                BOX_C, BOX_A = _b
                FOCUS_LOG["per_box"] = [0] * len(BOX_C)
                keep_boxes(it)
                with torch.no_grad():
                    n_in = int(in_boxes(params["means"].data).sum())
                say(f"[sts] step {it}: focus boxes updated, now {len(BOX_C)} box(es); {n_in:,} splats inside. "
                    "Focus steps, relocation and solid subjects use them from here on")
    lr_at(it)
    if CHUNKS and (it - 1) % a.chunk_visit == 0:
        if NEXT is None:
            WIN = next_window()
            imgs.use(Pictures.load(*WIN))
        else:
            WIN, fut = NEXT
            imgs.use(fut.result())
        nw = next_window()
        NEXT = (nw, PREFETCH.submit(Pictures.load, *nw))
    if a.motion_warmup and it == a.motion_warmup + 1:
        # released: the frozen groups start their optimizer memory afresh
        for g in WARM_FROZEN:
            st = opt[g].state.get(params[g])
            if st:
                st["exp_avg"].zero_()
                st["exp_avg_sq"].zero_()
            if CLK is not None:
                CLK.m[g].zero_()
                CLK.v[g].zero_()
        say(f"[sts] step {it}: warm-up over, opacity / centre time / lifetime released")
    if a.footprint_min and (FLOOR is None or it % 100 == 1 or len(FLOOR) != len(params["means"])):
        FLOOR = footprint_floor()
    cis = [int(np.random.randint(len(cams)))] if BATCH == 1 else np.random.choice(len(cams), BATCH, replace=False).tolist()
    ci = cis[0]
    wp = FRAME_P[WIN[0]:WIN[1] + 1]
    k = WIN[0] + int(np.random.choice(len(wp), p=wp / wp.sum()))
    off = cam_offset(ci, it)
    coarse = a.coarse > 0 and it <= a.coarse * a.iters
    Wc, Hc = (W // 2, H // 2) if coarse else (W, H)
    Kc = Ks[cis] * torch.tensor([[0.5], [0.5], [1.0]], device=dev) if coarse else Ks[cis]
    SW, SH = Wc, Hc                                       # screen size the densify statistics are scaled by
    gt_full = nb_full = None
    focus = None
    if (a.focus_share > 0 or a.motion_weight > 0) and T > 1:
        kn = k + 1 if k + 1 < T else k - 1
        gt_full = torch.from_numpy(np.stack([imgs[c, k] for c in cis])).to(dev, non_blocking=True).float() / 255.0
        nb_full = torch.from_numpy(np.stack([imgs[c, kn] for c in cis])).to(dev, non_blocking=True).float() / 255.0
    if a.focus_share > 0 and (a.focus_coarse or not coarse) and T > 1 and np.random.rand() < a.focus_share:
        # focus step: a box around where the MOVING splats (travel > --move-min of the scene, 1% if unset) land in
        # each camera at this moment (same box size for the batch), rendered at full resolution; the camera's
        # principal point shifts to the box. (Changed pixels were tried first: leaves, light and noise change
        # everywhere outdoors, so that box was always the whole frame.)
        # With --focus-boxes the user's 3D boxes replace the automatic area: one box at random, its 8 corners
        # projected into each camera.
        boxes = []
        with torch.no_grad():
            if BOX_C is not None:
                bi = int(np.random.randint(len(BOX_C)))
                sg = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float64)
                pts = torch.tensor(BOX_C[bi] + sg @ BOX_A[bi], device=dev, dtype=torch.float32)
                FOCUS_LOG.setdefault("per_box", [0] * len(BOX_C))
            else:
                dtk = float(k) - params["tau"]
                alive_k = torch.exp(-0.5 * (dtk / torch.exp(params["log_dur"])) ** 2) > 0.01
                span = torch.clamp(2.0 * torch.exp(params["log_dur"]), max=float(T))
                mv = alive_k & (params["vel"].norm(dim=1) * span > (a.move_min or 0.01) * extent)
                pts = params["means"][mv] + params["vel"][mv] * dtk[mv, None]
            if BOX_C is None and len(pts) < 50:
                boxes = None
            else:
                ph = torch.cat([pts, torch.ones_like(pts[:, :1])], 1)
                for c in cis:
                    pc = (viewmats[c] @ ph.T).T[:, :3]
                    pc = pc[pc[:, 2] > 0.01]
                    if len(pc) == 0:
                        boxes = None
                        break
                    uv = (Ks[c] @ pc.T).T
                    uv = uv[:, :2] / uv[:, 2:3]
                    if BOX_C is not None:
                        # box corners: their outline, clipped to the picture (a box may stick out of the frame)
                        lo = torch.stack([uv[:, 0].min().clamp(0, W), uv[:, 1].min().clamp(0, H)])
                        hi = torch.stack([uv[:, 0].max().clamp(0, W), uv[:, 1].max().clamp(0, H)])
                        if hi[0] - lo[0] < 8 or hi[1] - lo[1] < 8:          # box not in this camera's view
                            boxes = None
                            break
                    else:
                        uv = uv[(uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)]
                        if len(uv) < 50:
                            boxes = None
                            break
                        lo = torch.quantile(uv, 0.02, dim=0)
                        hi = torch.quantile(uv, 0.98, dim=0)
                    boxes.append((int(lo[0]), int(lo[1]), int(hi[0]) + 1, int(hi[1]) + 1))
            if boxes and BOX_C is not None:
                FOCUS_LOG["per_box"][bi] += 1
        if boxes:
            bw = min(W, max(a.focus_min, max(x1 - x0 for x0, _, x1, _ in boxes) + 2 * a.focus_pad))
            bh = min(H, max(a.focus_min, max(y1 - y0 for _, y0, _, y1 in boxes) + 2 * a.focus_pad))
            bw, bh = bw - bw % 16, bh - bh % 16
            org = []
            for x0, y0, x1, y1 in boxes:
                cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
                org.append((int(np.clip(cx - bw // 2, 0, W - bw)), int(np.clip(cy - bh // 2, 0, H - bh))))
            focus = (org, bw, bh)
            f = 0.5 if coarse else 1.0               # half-size steps crop the same box at half size
            Kc = (Ks[cis] * torch.tensor([[f], [f], [1.0]], device=dev)).clone()
            Kc[:, 0, 2] -= torch.tensor([o[0] * f for o in org], device=dev, dtype=Kc.dtype)
            Kc[:, 1, 2] -= torch.tensor([o[1] * f for o in org], device=dev, dtype=Kc.dtype)
            Wc, Hc = int(bw * f), int(bh * f)
            SW, SH = int(W * f), int(H * f)
            FOCUS_LOG["n"] += 1
            FOCUS_LOG["px"] += bw * bh / (W * H)
    alive, means, opac = at_time(float(k) if off is None else float(k) + off)
    idx = torch.nonzero(alive).squeeze(1)
    colors = torch.cat([params["sh0"][alive], params["shN"][alive]], 1)
    img, _, info = rasterization(means, params["quats"][alive], torch.exp(params["scales"][alive]), opac, colors,
                                 viewmats[cis], Kc, Wc, Hc, sh_degree=sh_degree, near_plane=0.01,
                                 far_plane=1e10, rasterize_mode="classic")
    info["means2d"].retain_grad()
    pred = img.clamp(0, 1)                                            # (B, H, W, 3)
    # --no-overshoot: the photo term sees the raw render, so going brighter than white (or darker than black) costs
    # something; with the clamp alone it is free, and splats overshoot where the video is blown out (a bright window)
    praw = img if a.no_overshoot else pred
    gt = (gt_full if gt_full is not None else
          torch.from_numpy(np.stack([imgs[c, k] for c in cis])).to(dev, non_blocking=True).float() / 255.0)
    if focus is not None:
        org, bw, bh = focus
        gt = torch.stack([gt[b, y:y + bh, x:x + bw] for b, (x, y) in enumerate(org)])
    if coarse:
        gt = torch.nn.functional.avg_pool2d(gt.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)[:, :Hc, :Wc]
    if a.motion_weight > 0 and T > 1:
        # pixels that change in this camera's video around this moment count (1 + motion_weight) times: moving
        # parts are ~2% of the picture, so without this the trainer barely notices hands and flame
        nb = nb_full
        if focus is not None:
            nb = torch.stack([nb[b, y:y + bh, x:x + bw] for b, (x, y) in enumerate(org)])
        if coarse:
            nb = torch.nn.functional.avg_pool2d(nb.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)[:, :Hc, :Wc]
        mov = ((gt - nb).abs().mean(3, keepdim=True) > 12 / 255).float().permute(0, 3, 1, 2)
        mov = torch.nn.functional.max_pool2d(mov, 5 if coarse else 9, 1, 2 if coarse else 4).permute(0, 2, 3, 1)
        w = 1 + a.motion_weight * mov
        l1 = ((praw - gt).abs() * w).mean() / w.mean()
    else:
        l1 = (praw - gt).abs().mean()
    sp, sg = pred.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2)
    if a.ssim_half and not coarse:
        sp, sg = torch.nn.functional.avg_pool2d(sp, 2), torch.nn.functional.avg_pool2d(sg, 2)
    loss = (1 - ssim_w) * l1 + ssim_w * (1 - ssim(sp, sg, win))
    if a.vel_cost > 0:
        loss = loss + a.vel_cost * (params["vel"][alive].norm(dim=1) * (T / extent)).mean()
    if a.opac_reg > 0:
        base_op = torch.sigmoid(params["opac"][alive])
        pen = base_op * opac.detach()
        if a.box_solid and BOX_C is not None:
            pen = pen * (~in_boxes(means.detach())).float()       # the subject inside the boxes may stay solid
        loss = loss + a.opac_reg * pen.mean()
    if off is not None:
        offs = 0.5 * torch.tanh(OFF_RAW)
        loss = loss + 0.01 * ((offs - offs.mean()) ** 2).sum()     # pulled toward the recorded timing
        OFF_OPT.zero_grad(set_to_none=True)
    for o in opt.values():
        o.zero_grad(set_to_none=True)
    loss.backward()
    if off is not None:
        OFF_OPT.step()
    if a.motion_warmup and it <= a.motion_warmup:
        for g in WARM_FROZEN:
            params[g].grad = None
    if CLK is not None:
        with torch.no_grad():
            CLK.step(lrs_now(it), it)
    else:
        for o in opt.values():
            o.step()
    with torch.no_grad():
        params["log_dur"].clamp_(math.log(a.min_life), math.log(4.0 * T))
        if FLOOR is not None and len(FLOOR) == len(params["scales"]):
            params["scales"].data = torch.maximum(params["scales"].data, FLOOR[:, None])
        if a.max_travel > 0:
            # motion range tied to lifetime: over the moments it is visible, a splat may travel at most
            # max_travel x its own size. Long-lived splats are therefore (nearly) still; anything that moves further
            # has to be carried by a chain of short-lived splats.
            life = torch.clamp(2.0 * torch.exp(params["log_dur"]), max=float(T))
            size = torch.exp(params["scales"]).max(1).values
            cap = a.max_travel * size / life
            spd = params["vel"].norm(dim=1)
            over = spd > cap
            if over.any():
                params["vel"].data[over] *= (cap[over] / spd[over])[:, None]
        if a.still_snap > 0 and it >= stop_densify:
            # after growth ends: splats that barely travel are made exactly still (velocity zero), so the
            # background stops swimming
            life = torch.clamp(2.0 * torch.exp(params["log_dur"]), max=float(T))
            travel = params["vel"].norm(dim=1) * life
            params["vel"].data[travel < a.still_snap * torch.exp(params["scales"]).max(1).values] = 0
        # how hard the pictures pull on each splat (screen space, as in 3DGS), and when
        if it < max(stop_densify, stop_reloc):
            g2 = info["means2d"].grad.reshape(-1, 2)
            g = torch.stack([g2[:, 0] * SW / 2, g2[:, 1] * SH / 2], 1).norm(dim=1)
            if info.get("gaussian_ids") is not None:          # packed: one row per splat on screen
                who = idx[info["gaussian_ids"]]
            else:
                seen = info["radii"].reshape(len(g), -1).max(1).values > 0        # rows: cameras x splats
                who, g = idx.repeat(len(g) // len(idx))[seen], g[seen]
            acc["g"].index_add_(0, who, g)
            acc["n"].index_add_(0, who, torch.ones_like(g))
            acc["gt"].index_add_(0, who, g * k)
            acc["gt2"].index_add_(0, who, g * k * k)
        if it % a.densify_every == 0 and START <= it < stop_densify:
            if a.relocate_every:
                relocate()                  # before growing, while the pull bookkeeping still matches the splats
            N = len(params["means"])
            avg = acc["g"] / acc["n"].clamp_min(1)
            hot = avg > a.grad_thresh
            room = a.max_splats - N
            if room > 0 and hot.any():
                hot_idx = torch.nonzero(hot).squeeze(1)
                if len(hot_idx) > room:
                    hot_idx = hot_idx[torch.topk(avg[hot_idx], room).indices]
                m_t = acc["gt"][hot_idx] / acc["g"][hot_idx].clamp_min(1e-12)
                s_t = (acc["gt2"][hot_idx] / acc["g"][hot_idx].clamp_min(1e-12) - m_t ** 2).clamp_min(0).sqrt()
                dur = torch.exp(params["log_dur"][hot_idx])
                spawn = (dur > T / 4) & (s_t < T / 8)            # long-lived, but pulled at one time: transient
                big = torch.exp(params["scales"][hot_idx]).max(1).values > 0.01 * extent
                new = {g_: params[g_].data[hot_idx].clone() for g_ in params}
                # spawned: a short-lived copy centred on the moment it is needed, moving with its parent
                sp = spawn
                new["tau"][sp] = m_t[sp]
                new["means"][sp] = new["means"][sp] + new["vel"][sp] * (m_t[sp] - params["tau"].data[hot_idx][sp])[:, None]
                new["log_dur"][sp] = math.log(a.short_life)
                # split (large, not transient): two smaller copies spread inside the parent
                spl = big & ~sp
                if spl.any():
                    sc = torch.exp(new["scales"][spl])
                    jitter = torch.randn_like(sc) * sc
                    new["means"][spl] = new["means"][spl] + jitter
                    new["scales"][spl] = new["scales"][spl] - math.log(1.6)
                    params["scales"].data[hot_idx[spl]] -= math.log(1.6)
                    params["means"].data[hot_idx[spl]] -= jitter
                edit(torch.ones(N, dtype=torch.bool, device=dev), new)
                stats["spawn"] += int(sp.sum()); stats["split"] += int(spl.sum()); stats["clone"] += int((~sp & ~spl).sum())
            # prune: near-transparent, or living entirely outside the clip (with relocation on, those are moved instead)
            if not a.relocate_every:
                gone = dead_mask()
                if gone.any():
                    stats["prune"] += int(gone.sum())
                    edit(~gone)
            acc = {kk: torch.zeros(len(params["means"]), device=dev) for kk in acc}
        elif a.relocate_every and it % a.relocate_every == 0 and START <= it < stop_reloc:
            relocate()
            if it >= stop_densify:       # after growth ends, score each relocation on the latest pull only
                acc = {kk: torch.zeros(len(params["means"]), device=dev) for kk in acc}
    stats["alive"] += int(alive.sum())
    stats["loss"] += loss.item()
    if LV is not None:
        if it % 25 == 0:
            LV.progress(it, state="training")
        if LV.due():
            # the live view steps through the clip: each preview shows the next moment (a slow flip-book while training)
            LV_K = (LV_K + max(1, T // 24)) % T
            with torch.no_grad():
                al, mm, oo = at_time(float(LV_K), cut=1 / 255)
                oo = oo.clamp(1e-6, 1 - 1e-6)
                LV.publish(mm, params["scales"][al], params["quats"][al], torch.log(oo / (1 - oo)),
                           torch.cat([params["sh0"][al], params["shN"][al]], 1), it, moment=LV_K)
    if it % 1000 == 0 or it == a.iters:
        el = time.time() - t0
        dur = torch.exp(params["log_dur"].data)
        speed = params["vel"].data.norm(dim=1) * T / extent
        say(f"[sts] step {it}/{a.iters} loss {stats['loss'] / 1000:.4f} splats {len(params['means']):,} "
            f"(short-lived {int((dur < T / 4).sum()):,}, moving {int((speed > 0.01).sum()):,}) alive/render "
            f"{stats['alive'] // 1000:,} | +spawn {stats['spawn']:,} clone {stats['clone']:,} split {stats['split']:,} "
            f"prune {stats['prune']:,} relocate {stats['reloc']:,} | {el / 60:.1f} min (eta {(a.iters - it) * el / it / 60:.1f})"
            + (f" | focus steps {FOCUS_LOG['n']:,}, box {FOCUS_LOG['px'] / max(1, FOCUS_LOG['n']):.0%} of the frame"
               + (" (per box " + "/".join(f"{x:,}" for x in FOCUS_LOG["per_box"]) + ")" if "per_box" in FOCUS_LOG else "")
               if a.focus_share > 0 else ""))
        stats = {kk: 0 for kk in stats}; stats["loss"] = 0.0
    if a.save_every > 0 and it % a.save_every == 0 and it < a.iters:
        snap = out / "snapshots" / f"step_{it:06d}"
        n_alive = write_clip(snap)
        say(f"[sts] saved step {it:,}: {snap} ({len(params['means']):,} splats, "
            f"{int(np.mean(n_alive)):,} alive per moment)")

# ---------------------------------------------------------------- export each moment, only the splats alive then
counts = write_clip(out)
P = len(props)
for d in ("_cam00", "base", "rig_model"):
    if (run / d).exists():
        shutil.copytree(run / d, out / d)
if not (out / "rig_model").exists() and Path(rig["model"]).exists():
    # a LichtFeld moments run has no rig_model of its own: take the scene job's (the scorer needs it)
    shutil.copytree(rig["model"], out / "rig_model")
(out / "rig.json").write_text(json.dumps(dict(rig, model=str(out / "rig_model"), steps=T, seconds=T / rig["fps"]), indent=1))
NG = len(params["means"])
# what the whole clip would weigh: every splat once (59 values + centre time, lifetime, velocity), 16-bit
size_mb = NG * (P + 5) * 2 / 2**20
train = {"time_steps": T, "fps": rig["fps"], "base_steps": 3000, "frame_steps": a.iters, "moment_trainer": "spacetime scratch (test)",
         "minutes": round((time.time() - t0) / 60, 1), "splats_total": NG, "alive_per_moment_mean": int(np.mean(counts)),
         "alive_per_moment_max": int(max(counts)), "whole_clip_f16_MB": round(size_mb, 1),
         "settings": {k: v for k, v in vars(a).items() if k not in ("run", "out")},
         "focus_box_changes": BOX_HISTORY}
if a.time_offsets:
    offs = (0.5 * torch.tanh(OFF_RAW)).detach()
    train["camera_time_offsets_moments"] = {c: round(float(v), 4) for c, v in zip(cams, offs - offs.mean())}
    say("[sts] learned camera timing offsets (moments): " + ", ".join(
        f"{c} {v:+.3f}" for c, v in train["camera_time_offsets_moments"].items()))
(out / "sequence" / "train.json").write_text(json.dumps(train, indent=1))
if PREFETCH is not None:
    PREFETCH.shutdown(wait=False, cancel_futures=True)
if LV is not None:
    LV.finish("completed", iteration=a.iters)
say(f"[sts] DONE {NG:,} splats for the whole clip ({size_mb:.1f} MB at 16-bit before compression), "
    f"{int(np.mean(counts)):,} alive per moment; {train['minutes']} min")
say(f"[sts] saved to {(out / 'sequence').resolve()}")
