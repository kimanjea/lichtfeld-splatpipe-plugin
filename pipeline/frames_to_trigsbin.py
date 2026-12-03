"""Turn a frame-by-frame 4D result (a folder of frame_NNNNN.ply, one per moment, from lfs_4d.py) into ONE animated
splat file in LichtFeld's TRiGS runtime format (.trigsbin), which LichtFeld (4DGS stack) converts to Animated SOG:
    LichtFeld-Studio convert clip.trigsbin clip.licht
    LichtFeld-Studio convert clip.licht clip.asog

Why this works: lfs_4d.py carries every splat from one moment to the next, so row i is the same splat in every frame
(recycling moves a few: those show as a jump). So instead of 300 copies of the scene we store
  * the splats that never really move (the wall, the table...) ONCE, as the file's global static group, and
  * for the rest, one splat per chunk of time (a "clip", --chunk frames) that looks exactly as in the chunk's middle
    frame and moves along a cubic path fitted to its positions in the chunk (TRiGS motion with no rotation:
    position = mean + e * L(tau), L a quadratic Bezier).
Chunks switch with a hard cut on frame boundaries. Frame-by-frame training reshuffles splats fast (recycling plus
colour/size drift): 30-frame chunks smear away from the middle frame, 6-frame chunks match the original closely.

usage: python frames_to_trigsbin.py <frames folder> <out.trigsbin> [--chunk 6] [--fps 30] [--still 0.5]
"""
import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import _paths  # noqa: E402,F401
from gsplat_moments import read_ply  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("frames")
ap.add_argument("out")
ap.add_argument("--chunk", type=int, default=6, help="frames per clip (one fitted path per moving splat per clip)")
ap.add_argument("--fps", type=float, default=30.0)
ap.add_argument("--still", type=float, default=0.5,
                help="a splat is still if it never strays more than this many of its own sizes from its average spot")
ap.add_argument("--still-abs", type=float, default=0.0, help="...or less than this distance (scene units)")
ap.add_argument("--jump", type=float, default=3.0, help="a frame-to-frame move above this many sizes is a recycle jump")
ap.add_argument("--max-frames", type=int, default=0, help="only the first N frames (tests)")
a = ap.parse_args()

t0 = time.time()
files = sorted(Path(a.frames).glob("frame_*.ply"))
if a.max_frames:
    files = files[:a.max_frames]
T = len(files)
props, rows = read_ply(files[0])
# pruned frames (prune_frames.py) carry frame_NNNNN.ids.npy: the original row of every kept splat
idf = lambda f: f.with_suffix(".ids.npy")  # noqa: E731
pruned = idf(files[0]).exists()
N = max(int(np.load(idf(f)).max()) + 1 for f in files) if pruned else len(rows)
col = {p: i for i, p in enumerate(props)}
rest = sorted((p for p in props if p.startswith("f_rest_")), key=lambda p: int(p[7:]))
K = len(rest) // 3
XYZ = [col[k] for k in ("x", "y", "z")]
SC = [col[f"scale_{i}"] for i in range(3)]
ROT = [col[f"rot_{i}"] for i in range(4)]  # w x y z
DC = [col[f"f_dc_{i}"] for i in range(3)]
RS = [col[p] for p in rest]
OP = col["opacity"]
print(f"[conv] {T} frames x {N} splats, SH rest {K} per channel", flush=True)

# ---- pass 1: every splat's path and size
pos = np.full((T, N, 3), np.nan, np.float32)
present = np.zeros((T, N), bool)
size = np.zeros(N, np.float32)


def frame_rows(f):
    """frame f as (row ids, rows) in the original numbering"""
    pr, r = read_ply(f)
    assert pr == props, f"{f.name}: splat layout differs from the first frame"
    ids = np.load(idf(f)) if pruned else np.arange(len(r))
    assert len(ids) == len(r), f"{f.name}: ids do not match the frame"
    return ids, r


for t, f in enumerate(files):
    ids, r = frame_rows(f)
    assert pruned or len(r) == N, f"{f.name}: splat count differs, frames are not one carried-forward chain"
    pos[t, ids] = r[:, XYZ]
    present[t, ids] = True
    size[ids] = np.maximum(size[ids], np.exp(r[:, SC]).max(1))
print(f"[conv] read paths in {time.time() - t0:.0f}s", flush=True)

step = np.linalg.norm(np.diff(pos, axis=0), axis=2)  # (T-1, N)
jump = ~(step <= a.jump * size[None])  # recycle jumps (or pruned in/out): jump[t] = between frame t and t+1
has_jump = jump.any(0)
with np.errstate(invalid="ignore"):
    mean_pos = np.nanmean(pos, 0)
    stray = np.nanmax(np.linalg.norm(pos - mean_pos[None], axis=2), 0)
still = present.all(0) & (~has_jump) & ((stray <= a.still * size) | (stray <= a.still_abs))
print(f"[conv] still {still.sum()} ({100 * still.mean():.1f}%), moving {(~still).sum()}, "
      f"with a recycle jump {has_jump.sum()}", flush=True)

# ---- clips. Each clip shows its middle frame exactly (appearance taken from that frame, not averaged: a splat's
# colour/size/opacity drift between moments and averaging them smudges the scene); positions over the rest of the
# clip follow each splat's fitted path, over the run of frames around the middle with no recycle jump.
clips = [(s, min(s + a.chunk, T)) for s in range(0, T, a.chunk)]
if len(clips) > 1 and clips[-1][1] - clips[-1][0] < 2:  # fold a 1-frame tail into the previous clip
    clips[-2] = (clips[-2][0], clips[-1][1])
    clips.pop()
moving = np.nonzero(~still)[0]
still_idx = np.nonzero(still)[0]
keyf = [(s + e - 1) // 2 for s, e in clips]
want = {}
for k in sorted({T // 2, *keyf}):
    ids, r = frame_rows(files[k])
    full = np.zeros((N, len(props)), np.float32)
    full[ids] = r
    want[k] = full
print(f"[conv] read {len(want)} key frames in {time.time() - t0:.0f}s", flush=True)

groups = []  # (attrs, motion, clip)
static_attr = want[T // 2][still_idx].astype(np.float64)
static_attr[:, XYZ] = mean_pos[still_idx]
fit_err = []
for (s, e), kf in zip(clips, keyf):
    m = moving[present[kf][moving]]  # splats that exist in the key frame
    attr = want[kf][m].astype(np.float64)
    L = e - s
    # run around the key frame without a jump: first..last (inclusive)
    jm = jump[s:e - 1][:, m] if L > 1 else np.zeros((0, len(m)), bool)  # jm[k]: between s+k and s+k+1
    first = np.full(len(m), s, np.int32)
    last = np.full(len(m), e - 1, np.int32)
    for k in range(kf - s):  # jumps before the key frame move `first` up
        first[jm[k]] = s + k + 1
    for k in range(L - 2, kf - s - 1, -1):  # jumps after it move `last` down
        last[jm[k]] = s + k
    ts = (np.arange(s, e) - kf) / a.fps  # seconds from the key frame
    fr = np.arange(s, e)[None, :]
    W = ((fr >= first[:, None]) & (fr <= last[:, None])).astype(np.float64)
    deg = 3 if L >= 6 else (1 if L >= 2 else 0)
    x0 = pos[kf][m].astype(np.float64)
    c = np.zeros((len(m), 4, 3))
    nfr = W.sum(1)
    if deg:
        V = np.stack([ts ** k for k in range(1, deg + 1)], 1)  # x(e) - x(key) = a e + b e^2 + c e^3
        P = np.nan_to_num(pos[s:e][:, m].transpose(1, 0, 2).astype(np.float64) - x0[:, None])
        G = np.einsum("nl,li,lj->nij", W, V, V) + 1e-12 * np.eye(deg)
        rhs = np.einsum("nl,li,nlc->nic", W, V, P)
        # a short run (recycled in/out during the clip) gets a line or stays put: a curve would fly off outside it
        for keep, sel in ((1, (nfr < 0.8 * L) | (nfr < 6)), (0, nfr < 0.5 * L)):
            if deg > keep and sel.any():
                G[sel, keep:, :] = 0
                G[sel, :, keep:] = 0
                for k in range(keep, deg):
                    G[sel, k, k] = 1
                rhs[sel, keep:] = 0
        coef = np.linalg.solve(G, rhs)
        pred = np.einsum("li,nic->nlc", V, coef)
        err = (np.linalg.norm(pred - P, axis=2) * W).sum(1) / np.maximum(nfr, 1)
        fit_err.append(err / np.maximum(size[m], 1e-9))
        c[:, 1:deg + 1] = coef
    attr[:, XYZ] = x0
    centre = kf / a.fps
    h = max(kf - s, e - 1 - kf, 1) / a.fps
    d = 8 * h  # visibility exp(-0.5 (e/d)^2) >= 0.99 inside the clip, tau stays inside [0, 1]
    # L(tau) = a + b e + c e^2 with e = 4 d (tau - 1/2)  ->  quadratic Bezier controls (base twist = 0)
    L0 = c[:, 1] - 2 * d * c[:, 2] + 4 * d * d * c[:, 3]
    L1 = c[:, 1] + 2 * d * c[:, 2] + 4 * d * d * c[:, 3]
    C1 = 2 * c[:, 1] - 0.5 * L0 - 0.5 * L1
    motion = np.zeros((len(m), 30))
    motion[:, 0] = centre
    motion[:, 1] = math.log(d)
    motion[:, 15:18] = L0  # zeta_c0_t
    motion[:, 21:24] = C1  # zeta_c1_t
    motion[:, 27:30] = L1  # zeta_c2_t
    # Animated SOG keeps only the part of the translation along the rotation axis (screw motion), so a splat that
    # only slides needs an axis: angular = k * L(tau) points along the slide (then the axial part is all of L), with
    # k so small the splat turns by under 0.06 degrees in its clip; the anchor at the splat keeps it on that axis.
    lmax = np.maximum.reduce([np.linalg.norm(L0, axis=1), np.linalg.norm(C1, axis=1), np.linalg.norm(L1, axis=1)])
    k = (1e-3 / max(h, 1e-6)) / np.maximum(lmax, 1e-9)
    motion[:, 3:6] = x0  # anchor
    motion[:, 12:15] = k[:, None] * L0  # zeta_c0_r
    motion[:, 18:21] = k[:, None] * C1  # zeta_c1_r
    motion[:, 24:27] = k[:, None] * L1  # zeta_c2_r
    groups.append((attr, motion, (s, e)))
if fit_err:
    fe = np.concatenate(fit_err)
    print(f"[conv] path fit error (in splat sizes): median {np.median(fe):.3f}, p90 {np.percentile(fe, 90):.3f}, "
          f"p99 {np.percentile(fe, 99):.3f}", flush=True)


# ---- write .trigsbin (layout as LichtFeld's save_trigsbin, src/io/formats/trigsbin.cpp)
NAMES = ["means", "scales", "quats", "opacities", "sh0", "shN", "times", "log_durations", "anchors",
         "zeta_base_r", "zeta_base_t", "zeta_c0_r", "zeta_c0_t", "zeta_c1_r", "zeta_c1_t", "zeta_c2_r", "zeta_c2_t"]
ALIGN = 256


def fields(attr, motion):
    n = len(attr)
    out = [attr[:, XYZ], attr[:, SC], attr[:, [ROT[1], ROT[2], ROT[3], ROT[0]]], attr[:, OP],
           attr[:, DC].reshape(n, 1, 3), attr[:, RS].reshape(n, 3, K).transpose(0, 2, 1)]
    if motion is not None:
        out += [motion[:, 0], motion[:, 1], motion[:, 3:6]] + [motion[:, 6 + 3 * j:9 + 3 * j] for j in range(8)]
    return [np.ascontiguousarray(x, dtype="<f4") for x in out]


blobs, payload = [], 0
manifest = {"format": "trigs.runtime", "version": 1, "extension": ".trigsbin",
            "timeline": {"frameRate": a.fps, "totalFrames": T, "durationSeconds": T / a.fps, "timeUnit": "seconds",
                         "frameIndexing": "zero_based_end_exclusive"},
            "semantics": {"quaternionOrder": "xyzw", "shChannelOrder": "rgb", "scaleValueDomain": "log",
                          "opacityValueDomain": "logit", "dynamicMotionModel": "trigs.se3_bezier_v1",
                          "dynamicTimesDomain": "clip-local", "tensorByteOffsets": "relative_to_payload",
                          "temporalOpacityMode": "gaussian"},
            "clips": [], "tensorIndex": [],
            "playback": {"loop": True, "chunkSelection": "activeFrameRange", "blendMode": "weighted_opacity"}}


def describe(arrs, prefix, clip_id, dynamic):
    global payload
    tensors = {}
    n = len(arrs[0])
    for name, x in zip(NAMES, arrs):
        off = (payload + ALIGN - 1) // ALIGN * ALIGN
        path = f"{prefix}/{name}.f32"
        desc = {"path": path, "buffer": 0, "byteOffset": off, "byteLength": x.nbytes, "dtype": "float32",
                "shape": list(x.shape), "layout": "C", "storage": "raw", "alignment": ALIGN}
        tensors[name] = desc
        manifest["tensorIndex"].append({"path": path, "clipId": clip_id, "group": "dynamic" if dynamic else "static",
                                        "name": name, "byteOffset": off, "byteLength": x.nbytes, "dtype": "float32",
                                        "shape": list(x.shape)})
        blobs.append((off, x))
        payload = off + x.nbytes
    return {"count": n, "shCoeffCount": K, "tensors": tensors}


manifest["static"] = describe(fields(static_attr, None), "static", "", False)
manifest["static"].update(id="static_0000", storage="global")
sh_deg = int(round(math.sqrt(K + 1))) - 1
for i, (attr, motion, (s, e)) in enumerate(groups):
    cid = f"clip_{i:04d}"
    st = {"frameStart": s, "frameEndExclusive": e, "activeFrameStart": s, "activeFrameEndExclusive": e,
          "coreFrameStart": s, "coreFrameEndExclusive": e, "activeTimeStart": s / a.fps, "activeTimeEnd": e / a.fps,
          "coreTimeStart": s / a.fps, "coreTimeEnd": e / a.fps}
    manifest["clips"].append({
        "id": cid, "index": i, "path": f"clips/{cid}", "global": st, "local": st,
        "training": {"globalFrameStart": 0, "frameCount": e - s},
        "render": {"frameCount": e - s, "fadeInFrames": 0, "fadeOutFrames": 0, "transitionMode": "hard_cut",
                   "fadeCurve": "smoothstep", "blendMode": "weighted_opacity"},
        "model": {"shDegree": sh_deg, "shCoeffCount": K, "staticCount": len(static_attr), "dynamicCount": len(attr),
                  "count": len(attr) + len(static_attr), "tensorLayout": "split_static_dynamic",
                  "motionModel": "trigs.se3_bezier_v1"},
        "static": {"storage": "global", "sourceStaticId": "static_0000", "count": len(static_attr), "shCoeffCount": K,
                   "tensors": {}},
        "dynamic": describe(fields(attr, motion), f"clips/{cid}/dynamic", cid, True)})

mbytes, poff = 0, 0
for _ in range(16):
    manifest["container"] = {"magic": "TRIGSBIN", "formatVersion": 1, "headerBytes": 64, "byteOrder": "little",
                             "manifestEncoding": "utf-8-json", "manifestOffset": 64, "manifestLength": mbytes,
                             "payloadOffset": poff, "payloadLength": payload, "alignment": ALIGN}
    manifest["buffers"] = [{"id": 0, "byteOffset": poff, "byteLength": payload}]
    text = json.dumps(manifest, separators=(",", ":")).encode()
    if len(text) == mbytes and (64 + mbytes + ALIGN - 1) // ALIGN * ALIGN == poff:
        break
    mbytes = len(text)
    poff = (64 + mbytes + ALIGN - 1) // ALIGN * ALIGN
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "wb") as fo:
    fo.write(b"TRIGSBIN" + struct.pack("<II6Q", 1, 64, 64, mbytes, poff, payload, ALIGN, 0))
    fo.write(text)
    for off, x in blobs:
        fo.write(b"\0" * (poff + off - fo.tell()))
        fo.write(x.tobytes())
n_dyn = sum(len(g[0]) for g in groups)
print(f"[conv] wrote {out} ({out.stat().st_size / 1e6:.0f} MB raw float32): {len(static_attr)} still splats once + "
      f"{n_dyn} moving splat-chunks in {len(groups)} clips of {a.chunk} frames, {time.time() - t0:.0f}s", flush=True)
