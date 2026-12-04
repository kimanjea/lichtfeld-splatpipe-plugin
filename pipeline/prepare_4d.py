"""Scene setup for 4DGS from any number of cameras (1-30): sync, extract, align, starting splat.

Input: a folder of videos (one per camera; or capture-app folders with frame_timecodes.csv), optionally a walkaround
video of the static scene (required for 1-5 cameras, recommended up to ~10).

1. sync      timestamps when every camera has one (capture-app frame_timecodes.csv, or a timecode track): exact.
             Otherwise the soundtracks are lined up (GCC-PHAT cross-correlation, ~1 ms); without usable audio, the
             motion in each view is lined up (frame-difference curves, every camera pair solved together). Or
             --sync events: the time of one sharp event (a clap) in each video, typed in. Per-camera offset +
             confidence are reported, and sync_check.jpg shows every camera at the same moment to check it.
             Residual sub-frame error: train with --time-offsets (the spacetime trainer learns it).
2. extract   the same moments from every camera: --seconds at --fps from --start, --width wide (cam1..camN)
3. align     COLMAP (GPU build) on the walkaround frames + every camera's first frame (no walkaround video: one is made
             from the cameras' first pictures), PINHOLE, one lens per video. Stops if any
             camera isn't placed, naming it.
4. base      the starting splat, trained in the open LichtFeld window (watchable) on the solve images
5. writes    <out>/rig.json, rig_model/, images/camK/NNNNN.jpg, base/base.ply, _cam00/ (held-out camera if any):
             exactly what lfs_4d.py / spacetime_scratch.py / the SplatPipe plugin's train_4d take.

usage: python prepare_4d.py <videos folder> <out job folder> [--walkaround video] [--seconds 3] [--fps 30]
         [--start 0] [--width 1280] [--held-out cam00.mp4] [--sync auto|timestamps|audio|motion|events|none]
         [--event-times "cam01=2.40,cam02=3.15,..."]
         [--base-steps 7000] [--walk-frames 100] [--no-base]
"""
import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
__import__("sys").path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import _paths  # noqa: E402,F401  (tool paths, vendored helpers on sys.path)
FF = _paths.FFMPEG
FP = _paths.FFPROBE
COLMAP = _paths.COLMAP
VIDEO = {".mp4", ".mov", ".mkv", ".avi", ".m4v"}

ap = argparse.ArgumentParser()
ap.add_argument("videos")
ap.add_argument("out")
ap.add_argument("--walkaround", default="")
ap.add_argument("--seconds", type=float, default=3.0)
ap.add_argument("--fps", type=float, default=30.0)
ap.add_argument("--start", type=float, default=0.0, help="seconds into the common (synced) timeline")
ap.add_argument("--width", type=int, default=1280)
ap.add_argument("--held-out", default="", help="video file name kept out of training, for scoring (_cam00)")
ap.add_argument("--sync", default="auto", choices=["auto", "timestamps", "audio", "motion", "events", "none"])
ap.add_argument("--event-times", default="", help="--sync events: when one sharp event (a clap) happens in each video, "
                "in seconds from that video's start: 'cam01=2.40,cam02.mp4=3.15,...' (every camera)")
ap.add_argument("--base-steps", type=int, default=7000)
ap.add_argument("--walk-frames", type=int, default=100)
ap.add_argument("--solve", default="auto", choices=["auto", "normal", "loose", "retry", "global"],
                help="camera solve: auto = normal, then global if cameras are missed; normal = COLMAP's thresholds; loose = a weaker first pair (30 matches, 4 degrees) and "
                     "cameras added with 15 matches; retry = normal, then loose only if cameras are missed; global = "
                     "COLMAP's global mapper with guided matching on several moments of every camera (for few cameras "
                     "that share little of the scene)")
ap.add_argument("--solve-moments", type=int, default=0,
                help="--solve global: pictures per camera, spread over up to 10 s of the video (0 = 12)")
ap.add_argument("--max-drift", type=float, default=25.0,
                help="global solve: stop if a camera's solved position wanders more than this %% of the camera spacing "
                     "between its moments (the cameras do not move); 0 = never stop")
ap.add_argument("--no-hdr-convert", action="store_true",
                help="leave HDR (HLG / PQ) videos as they are; by default they are converted to normal colour")
ap.add_argument("--max-features", type=int, default=0, help="SIFT features per picture; 0 = COLMAP's 8192")
ap.add_argument("--guided-matching", action="store_true", help="match again using the geometry the first matching found")
ap.add_argument("--no-auto-walk", action="store_true",
                help="no walkaround video: use 3 moments of every camera, not a walkaround built from their first pictures")
ap.add_argument("--no-base", action="store_true", help="stop after the camera solve")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def say(s):
    print(f"[prep] {s}", flush=True)


def run(cmd, **kw):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, encoding="utf-8", errors="replace", **kw)
    if r.returncode != 0:
        tail = (r.stdout + r.stderr)[-2000:]
        # the panel shows the LAST "[prep]" line as the reason, so the reason goes last, after the command and its output
        errs = [ln for ln in tail.splitlines() if ln[:1] in "EF" and "] " in ln]  # COLMAP's glog errors: 'E2026... sfm.cc:310] Failed ...'
        why = (errs[-1].split("] ", 1)[1] if errs else next((ln.strip() for ln in reversed(tail.splitlines()) if ln.strip()), "no output"))
        step = f"{Path(str(cmd[0])).stem} {cmd[1]}" if len(cmd) > 1 and not str(cmd[1]).startswith("-") else Path(str(cmd[0])).stem
        hint = ""
        if "Failed to create any sparse model" in why:
            hint = (" - the cameras share too little of the scene for COLMAP to line them up (they need to see the same "
                    "things; a walkaround video of the still scene can bridge them)")
        raise SystemExit(f"[prep] command: {' '.join(map(str, cmd))[:300]}\n{tail}\n[prep] {step} failed: {why}{hint}")
    return r.stdout


# ---------------------------------------------------------------- 0. cameras
# HDR phone video (HLG / PQ) read as normal video looks washed out, and the same scene gets different colours in
# different cameras: convert it to normal (BT.709) colour while taking the pictures
HDR_TRANSFERS = ("arib-std-b67", "smpte2084")
TONEMAP = ("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=tonemap=hable:desat=0,"
           "zscale=t=bt709:m=bt709:r=tv,format=yuv420p")


def describe(path):
    """video file + start time (unix seconds, when recorded) + length + rotation."""
    p = Path(path)
    folder = None
    if p.is_dir():
        vids = sorted(v for v in p.iterdir() if v.suffix.lower() in VIDEO)
        main = [v for v in vids if v.stem.lower() == "wide"]
        folder, p = p, (main or sorted(vids, key=lambda v: v.stat().st_size))[-1]
    info = json.loads(run([FP, "-v", "error", "-print_format", "json", "-show_streams", "-show_format", p]))
    vs = next(s for s in info["streams"] if s["codec_type"] == "video")
    has_audio = any(s["codec_type"] == "audio" for s in info["streams"])
    length = float(info["format"].get("duration", vs.get("duration", 0)))
    start, how = None, ""
    times = (folder or p.parent) / "frame_timecodes.csv"
    if times.is_file():
        with open(times, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r.get("unix_seconds")]
        rows = [r for r in rows if r.get("stream", "").lower() == p.stem.lower()] or rows
        if rows:
            start, how = float(rows[0]["unix_seconds"]), "frame_timecodes.csv"
    if start is None:
        tc = (vs.get("tags") or {}).get("timecode") or (info["format"].get("tags") or {}).get("timecode")
        if tc and re.match(r"\d+:\d+:\d+[:;]\d+", tc):
            hh, mm, ss, ff = map(int, re.split(r"[:;]", tc))
            num, den = map(float, vs.get("r_frame_rate", "30/1").split("/"))
            start, how = hh * 3600 + mm * 60 + ss + ff / (num / den), "timecode track"
    return {"name": (folder or p).stem if folder else p.stem, "video": p, "start": start, "start_how": how,
            "length": length, "audio": has_audio, "hdr": vs.get("color_transfer") in HDR_TRANSFERS}


src = Path(a.videos)
entries = sorted([v for v in src.iterdir() if v.suffix.lower() in VIDEO or (v.is_dir() and any(
    x.suffix.lower() in VIDEO for x in v.iterdir()))], key=lambda v: v.name)
if a.walkaround:
    entries = [e for e in entries if e.resolve() != Path(a.walkaround).resolve()]
held = [e for e in entries if a.held_out and e.name == a.held_out]
train = [e for e in entries if e not in held]
if not 1 <= len(train) <= 30:
    raise SystemExit(f"[prep] {len(train)} training cameras in {src}; 1 to 30 are supported")
if len(train) <= 5 and not a.walkaround:
    say(f"note: {len(train)} camera(s) and no walkaround video: the cameras' own first pictures stand in for one. If the "
        "camera solve fails, a walkaround video of the still scene can help; the 3D shape is only right near the cameras.")
cams = [describe(e) for e in train + held]
say(f"{len(train)} training camera(s){', 1 held out (' + held[0].name + ')' if held else ''}: "
    + ", ".join(c["name"] for c in cams[:len(train)]))

# ---------------------------------------------------------------- 1. sync
def pcm(video, seconds):
    raw = subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-i", str(video), "-t", str(seconds), "-vn", "-ac", "1",
                          "-ar", "8000", "-f", "s16le", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32)


def gcc_phat(ref, sig, rate, max_shift):
    n = 1 << int(np.ceil(np.log2(len(ref) + len(sig))))
    R = np.fft.rfft(ref, n) * np.conj(np.fft.rfft(sig, n))
    cc = np.fft.irfft(R / (np.abs(R) + 1e-9), n)
    m = int(max_shift * rate)
    cc = np.concatenate((cc[-m:], cc[:m + 1]))
    i = int(np.argmax(cc))
    peak = cc[i]
    conf = float(peak / (np.sort(cc)[-20:-1].mean() + 1e-9))     # peak vs the next-best lags
    return (i - m) / rate, conf                                  # >0: sig starts later than ref... (see use below)


def motion_curve(video, seconds, fps=30):
    raw = subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-i", str(video), "-t", str(seconds),
                          "-vf", f"fps={fps},scale=64:36,format=gray", "-f", "rawvideo", "-"], capture_output=True).stdout
    f = np.frombuffer(raw, np.uint8).reshape(-1, 36, 64).astype(np.float32)
    d = np.abs(np.diff(f, axis=0)).mean((1, 2))
    return (d - d.mean()) / (d.std() + 1e-6)


def motion_lag(ref, cur, max_lag, fps=30):
    """How much later camera `cur` started than `ref`, from their motion curves: for each candidate lag the Pearson
    correlation over the overlap only (a plain full correlation favours lag 0, where the overlap is biggest), the best
    lag refined below a frame by a parabola. Returns (seconds, correlation, how far the peak stands out: a z-score)."""
    m, lags, scores = int(max_lag * fps), [], []
    for k in range(-m, m + 1):                                   # cur[i] matches ref[i + k]
        a0, a1 = max(0, -k), min(len(cur), len(ref) - k)
        if a1 - a0 < 0.5 * min(len(ref), len(cur)):
            continue
        x, y = cur[a0:a1] - cur[a0:a1].mean(), ref[a0 + k:a1 + k] - ref[a0 + k:a1 + k].mean()
        lags.append(k)
        scores.append(float((x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + 1e-9)))
    s = np.array(scores)
    i = int(np.argmax(s))
    sub = 0.0
    if 0 < i < len(s) - 1 and s[i - 1] - 2 * s[i] + s[i + 1] < 0:
        sub = 0.5 * (s[i - 1] - s[i + 1]) / (s[i - 1] - 2 * s[i] + s[i + 1])
    rest = np.delete(s, range(max(0, i - 3), min(len(s), i + 4)))
    z = float((s[i] - rest.mean()) / (rest.std() + 1e-9)) if len(rest) > 2 else 0.0
    return (lags[i] + sub) / fps, float(s[i]), z


offsets, how, conf = [0.0] * len(cams), "none", [1.0] * len(cams)
mode = a.sync
if mode in ("auto", "timestamps") and all(c["start"] is not None for c in cams):
    t0 = max(c["start"] for c in cams)
    offsets = [t0 - c["start"] for c in cams]          # seconds to skip in each video to reach the common start
    how = "timestamps (" + ", ".join(sorted({c["start_how"] for c in cams})) + ")"
elif mode == "timestamps":
    raise SystemExit("[prep] --sync timestamps: not every camera has a start time")
elif len(cams) > 1 and mode in ("auto", "audio") and all(c["audio"] for c in cams):
    span = min(60.0, min(c["length"] for c in cams))
    ref = pcm(cams[0]["video"], span)
    rel = [0.0]
    for c in cams[1:]:
        lag, q = gcc_phat(pcm(c["video"], span), ref, 8000, span / 2)
        rel.append(lag)
        conf[cams.index(c)] = q
    # rel[i] > 0: camera i's sound happens rel[i] s later in its file than in camera 0's -> it started earlier
    base = max(0.0, -min(rel))
    offsets = [base + r for r in rel]
    how = "audio (GCC-PHAT, first %.0f s)" % span
    if min(conf[1:]) < 3:
        say("WARNING: weak audio match for " + ", ".join(c["name"] for c, q in zip(cams, conf) if q < 3)
            + "; check the sync report (try Sync: Motion under Scene settings in the panel, or --sync motion)")
elif mode == "events":
    # the user's own sync: when one sharp event (a clap, a flash) happens in each video, read off a player
    given = {}
    for part in filter(None, (x.strip() for x in a.event_times.replace(";", ",").split(","))):
        if "=" not in part:
            raise SystemExit(f"[prep] --event-times: '{part}' is not camera=seconds (e.g. cam01=2.40)")
        k, v = part.split("=", 1)
        given[Path(k.strip()).stem.lower()] = float(v)
    keys = [Path(c["video"]).stem.lower() if c["name"] == Path(c["video"]).stem else c["name"].lower() for c in cams]
    missing = [c["name"] for c, k in zip(cams, keys) if k not in given and c["name"].lower() not in given]
    if missing:
        raise SystemExit("[prep] --sync events: no event time for " + ", ".join(missing)
                         + " (give one for every camera, e.g. cam01=2.40,cam02=3.15)")
    ev = [given.get(k, given.get(c["name"].lower())) for c, k in zip(cams, keys)]
    offsets = [e - min(ev) for e in ev]                  # the camera where the event comes earliest skips nothing
    how = "event times (entered)"
elif len(cams) > 1 and mode in ("auto", "motion", "audio"):
    # Every camera pair is lined up (a camera may see the shared motion better from its neighbours than from camera 1),
    # then one start time per camera is solved from all pairs together, by weighted least squares with Huber
    # reweighting so a few bad pairs don't pull it.
    span = min(60.0, min(c["length"] for c in cams))
    curves = [motion_curve(c["video"], span) for c in cams]
    n, pairs = len(cams), []
    for i in range(n):
        for j in range(i + 1, n):
            late, r, _z = motion_lag(curves[i], curves[j], min(10.0, span / 3))     # how much later j started than i
            pairs.append((i, j, late, max(r, 0.0) ** 2))
    A = np.zeros((len(pairs), n))
    for row, (i, j, _d, _w) in enumerate(pairs):
        A[row, j], A[row, i] = 1.0, -1.0
    d = np.array([p[2] for p in pairs])
    w0 = np.array([p[3] for p in pairs]) + 1e-6
    w = w0.copy()
    for _ in range(10):
        sw = np.sqrt(w)
        late = np.linalg.lstsq(np.vstack([A * sw[:, None], np.eye(n)[:1] * 1e3]), np.concatenate([d * sw, [0.0]]),
                               rcond=None)[0]
        res = np.abs(A @ late - d)
        w = w0 * np.where(res <= 1 / 30, 1.0, (1 / 30) / np.maximum(res, 1e-9))
    offsets = list(late.max() - late)                    # the camera that started last skips nothing
    for k in range(n):                                   # how well each camera's pairs agree, in ms (lower is better)
        mine = [res[r] for r, (i, j, _d, _w) in enumerate(pairs) if k in (i, j)]
        conf[k] = float(np.median(mine) * 1000) if mine else 0.0
    how = "motion (frame-difference curves, every camera pair, sub-frame)"
    # Tested on genlocked N3DV cameras (Meta's Neural 3D Video) with known random start delays: with a sharp, shared
    # event (a blowtorch) every camera came within a frame; a steady pour left some cameras 100+ ms out. So always say so.
    weak = [c["name"] for c, q in zip(cams, conf) if q > 33]
    say("WARNING: motion sync is approximate" + (f" (least sure: {', '.join(weak)})" if weak else "") + ". It is "
        "exact only when every camera sees a sharp event (a clap, a light switched on, a ball dropped) in the first "
        "minute; steady movement can be off by a few frames. Press Open sync check: if the poses differ, type Clap "
        "times (when one clap happens in each video) and press Set up scene again.")
say("sync: " + how + " | " + ", ".join(
    f"{c['name']} +{o:.3f}s" + (f" (match {q:.1f})" if how.startswith("audio") else f" (pairs agree to {q:.0f} ms)"
                                if how.startswith("motion") else "")
    for c, o, q in zip(cams, offsets, conf)))
avail = min(c["length"] - o for c, o in zip(cams, offsets)) - a.start
seconds = min(a.seconds, avail)
if seconds <= 0:
    raise SystemExit("[prep] the cameras don't overlap at that start time")
steps = int(round(seconds * a.fps))

# ---------------------------------------------------------------- 2. extract
images = out / "images"
names = [f"cam{i + 1}" for i in range(len(train))]


hdr_fix = any(c["hdr"] for c in cams) and not a.no_hdr_convert
if hdr_fix and " zscale " not in run([FF, "-hide_banner", "-filters"]):
    say("WARNING: this ffmpeg cannot convert HDR video (no zscale filter): HDR pictures stay washed out")
    hdr_fix = False
if any(c["hdr"] for c in cams):
    say("HDR video: " + ", ".join(c["name"] for c in cams if c["hdr"])
        + (" converted to normal colour" if hdr_fix else " left as is"))


def extract(video, dest, skip, n, every=None, hdr=False):
    dest.mkdir(parents=True, exist_ok=True)
    vf = f"fps={a.fps if every is None else every},scale={a.width}:-2" + ("," + TONEMAP if hdr and hdr_fix else "")
    run([FF, "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{skip:.4f}", "-i", video, "-frames:v", n,
         "-vf", vf, "-start_number", 0, "-q:v", 2, dest / "%05d.jpg"])
    return len(list(dest.glob("*.jpg")))


for i, c in enumerate(cams[:len(train)]):
    got = extract(c["video"], images / names[i], offsets[i] + a.start, steps, hdr=c["hdr"])
    if got < steps:
        raise SystemExit(f"[prep] {c['name']}: only {got} of {steps} frames")
if held:
    extract(cams[-1]["video"], out / "_cam00", offsets[-1] + a.start, steps, hdr=cams[-1]["hdr"])
else:
    (out / "_cam00").mkdir(exist_ok=True)
say(f"extracted {steps} moments x {len(train)} cameras at {a.fps:g} fps, {a.width} px ({time.time() - T0:.0f} s)")


def sync_check():
    """sync_check.jpg: every camera at the same moment, the one where the first camera changes most (so a camera
    that is off in time shows the subject somewhere else), one labelled tile per camera."""
    from PIL import Image, ImageDraw
    first = sorted((images / names[0]).glob("*.jpg"))
    prev, best, k_best = None, -1.0, len(first) // 2
    for k, f in enumerate(first):
        im = Image.open(f)
        im.draft("L", (160, 120))
        cur = np.asarray(im.convert("L").resize((80, 60)), np.float32)
        if prev is not None and float(np.abs(cur - prev).mean()) > best:
            best, k_best = float(np.abs(cur - prev).mean()), k
        prev = cur
    tiles = [(nm, images / nm / f"{k_best:05d}.jpg") for nm in names]
    if held:
        tiles.append(("held out", out / "_cam00" / f"{k_best:05d}.jpg"))
    tw = 360
    cols = min(5, len(tiles))
    th = None
    shots = []
    for nm, f in tiles:
        im = Image.open(f).convert("RGB")
        im = im.resize((tw, int(im.height * tw / im.width)))
        th = th or im.height
        ImageDraw.Draw(im).rectangle((0, 0, tw, 22), fill=(0, 0, 0))
        ImageDraw.Draw(im).text((6, 5), f"{nm}  moment {k_best}", fill=(255, 255, 255))
        shots.append(im.resize((tw, th)))
    rows = (len(shots) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * th), (16, 16, 16))
    for i, im in enumerate(shots):
        sheet.paste(im, ((i % cols) * tw, (i // cols) * th))
    sheet.save(out / "sync_check.jpg", quality=85)
    return k_best


try:
    k = sync_check()
    say(f"sync check: {out / 'sync_check.jpg'} (every camera at moment {k}: the subject should be in the same pose "
        "in every tile)")
except Exception as e:  # noqa: BLE001  (a missing check picture never stops scene setup)
    say(f"sync check picture skipped: {e}")

# ---------------------------------------------------------------- 3. align
solve = out / "rig_images"
db = out / "rig.db"
sparse = out / "rig_sparse"
from colmap_bin import read_images  # noqa: E402
LOOSE = ["--Mapper.init_min_num_inliers", 30, "--Mapper.init_min_tri_angle", 4, "--Mapper.abs_pose_min_num_inliers", 15]


class SolveFailed(Exception):
    """A camera solve that did not give every camera a position (the message says why, for the user)."""


def build_pictures(mode):
    """The pictures COLMAP solves from, in rig_images/: every camera's first picture, plus the walkaround's frames (or, with
    none, a walkaround made from the cameras' first pictures), or - global solve - several moments of every camera."""
    shutil.rmtree(solve, ignore_errors=True)
    for d in images.glob("walk*"):                                    # a failed earlier attempt's walk frames
        shutil.rmtree(d, ignore_errors=True)
    glob = mode == "global"
    auto_walk = not a.walkaround and not a.no_auto_walk and not glob
    picks = [0] if (a.walkaround or auto_walk or glob) else sorted({0, steps // 2, steps - 1})
    for nm in names:
        for k in picks:
            (solve / nm).mkdir(parents=True, exist_ok=True)
            shutil.copy(images / nm / f"{k:05d}.jpg", solve / nm / f"{k:05d}.jpg")
    if a.walkaround:
        w = describe(a.walkaround)
        every = max(0.2, a.walk_frames / max(1.0, w["length"]))
        extract(w["video"], solve / "walk", 0, a.walk_frames, every=every, hdr=w["hdr"])
        shutil.copytree(solve / "walk", images / "walk", dirs_exist_ok=True)
    elif auto_walk:
        # No walkaround video given: make one from the cameras themselves, the way the Neural 3D Video scenes were set up
        # by hand - the first picture of every camera, each shown walk_frames / cameras times, as the "walk" frames.
        # (One "walk" lens per picture size.)
        from PIL import Image
        firsts = [images / nm / "00000.jpg" for nm in names]
        sizes = [Image.open(p).size for p in firsts]
        for j in range(a.walk_frames):
            i = j * len(firsts) // a.walk_frames
            folder = "walk" if sizes[i] == sizes[0] else f"walk_{sizes[i][0]}x{sizes[i][1]}"
            (solve / folder).mkdir(parents=True, exist_ok=True)
            shutil.copy(firsts[i], solve / folder / f"{j:05d}.jpg")
        for d in solve.glob("walk*"):
            shutil.copytree(d, images / d.name, dirs_exist_ok=True)
        say(f"no walkaround video: made one from the first picture of each of the {len(names)} cameras "
            f"({a.walk_frames} walk frames)")
    if glob:
        # Several pictures of every camera at different moments (the cameras do not move, the hands do): each is an
        # independent chance to match the other cameras' pictures, and a camera that stays put in all of them is a check.
        n_solve = max(3, a.solve_moments or 12)
        span = min(10.0, min(c["length"] - (o + a.start) for c, o in zip(cams[:len(train)], offsets)) - 0.5)
        if span < 1.0:
            raise SolveFailed("the videos are too short after the start time for a global camera solve (it needs 1 s+)")
        for i, nm in enumerate(names):
            for k in range(1, n_solve):
                run([FF, "-hide_banner", "-loglevel", "error", "-y",
                     "-ss", f"{offsets[i] + a.start + k * span / (n_solve - 1):.4f}", "-i", cams[i]["video"],
                     "-frames:v", 1, "-vf", f"scale={a.width}:-2" + ("," + TONEMAP if cams[i]["hdr"] and hdr_fix else ""),
                     "-q:v", 2, solve / nm / f"s{k:02d}.jpg"])
        say(f"global solve: {n_solve} pictures of each camera, spread over {span:.0f} s")
    return sum(1 for _ in solve.rglob("*.jpg"))


def map_cameras(extra, mapper="mapper"):
    """One COLMAP mapper run: (largest model, pictures placed in it, models, None), or (None, set(), [], why) when
    COLMAP could not make any model."""
    shutil.rmtree(sparse, ignore_errors=True)
    sparse.mkdir()
    try:
        run([COLMAP, mapper, "--database_path", db, "--image_path", solve, "--output_path", sparse, *extra])
    except SystemExit as e:
        if "Failed to create any sparse model" not in str(e) and mapper == "mapper":
            raise
        return None, set(), [], str(e).splitlines()[-1].replace("[prep] ", "")
    ms = sorted(sparse.iterdir(), key=lambda d: (d / "images.bin").stat().st_size if (d / "images.bin").exists() else 0)
    if not ms:
        return None, set(), [], "COLMAP placed nothing"
    return ms[-1], {r["name"] for r in read_images(ms[-1] / "images.bin")}, ms, None


def check_cameras_stay_put(model):
    """Global solve: the cameras do not move, so a camera's solved position should be the same in every moment's picture.
    Judged by each camera's TYPICAL picture (the median position), because the global solve sometimes places a stray
    picture far off while the rest agree. Reports how many pictures agree (within 10% of the mean spacing between
    cameras), and COLMAP's reprojection error. Stops only when the typical picture of a camera is off by more than
    --max-drift (0 = never): then the layout really can't be trusted."""
    import itertools
    by = {}
    for r in read_images(model / "images.bin"):
        if r["name"].split("/")[0] in names:
            by.setdefault(r["name"].split("/")[0], []).append(np.asarray(r["center"], float))
    if len(by) < 2:
        return
    mid = {nm: np.median(v, axis=0) for nm, v in by.items()}
    spacing = float(np.mean([np.linalg.norm(mid[x] - mid[y]) for x, y in itertools.combinations(by, 2)]))
    dev = {nm: np.array([np.linalg.norm(p - mid[nm]) for p in v]) / spacing * 100 for nm, v in by.items()}
    agree = {nm: int((d <= 10).sum()) for nm, d in dev.items()}
    typical = {nm: float(np.median(d)) for nm, d in dev.items()}      # how far off the typical picture is
    stray = {nm: len(d) - agree[nm] for nm, d in dev.items() if len(d) - agree[nm]}
    err = ""
    try:
        o = subprocess.run([str(COLMAP), "model_analyzer", "--path", str(model)], capture_output=True, text=True)
        err = next((ln.split(":")[-1].strip() for ln in (o.stderr + o.stdout).splitlines() if "Mean reprojection" in ln), "")
    except OSError:
        pass
    worst = max(typical, key=typical.get)
    say("camera solve check: " + ", ".join(f"{nm} {agree[nm]}/{len(dev[nm])} pictures agree" for nm in sorted(dev))
        + (f"; reprojection error {err}" if err else "")
        + (f". {sum(stray.values())} stray picture(s) ({', '.join(f'{k} {v}' for k, v in stray.items())}) were placed "
           "elsewhere and are ignored: every camera uses its typical position" if stray else ""))
    if a.max_drift and typical[worst] > a.max_drift:
        raise SolveFailed(f"{worst}'s typical picture is {typical[worst]:.0f}% of the camera spacing away from where its "
                          f"pictures are placed (allowed: {a.max_drift:g}%), so the camera layout can't be trusted")


def use_typical_poses(model_dir):
    """The cameras do not move: give every picture of a camera that camera's most typical solved pose (the picture whose
    position is closest to the camera's median position), so the poses the rest of SplatPipe reads agree."""
    import struct
    path = Path(model_dir) / "images.bin"
    buf = bytearray(path.read_bytes())
    (n,) = struct.unpack_from("<Q", buf, 0)
    off, entries = 8, []
    for _ in range(n):
        start, off = off, off + 64
        end = buf.index(b"\x00", off)
        name = buf[off:end].decode("utf-8", "replace")
        (npts,) = struct.unpack_from("<Q", buf, end + 1)
        off = end + 1 + 8 + 24 * npts
        entries.append((start, name))
    centre = {r["name"]: np.asarray(r["center"], float) for r in read_images(path)}
    pose = {}
    for nm in names:
        mine = [(st, n_) for st, n_ in entries if n_.split("/")[0] == nm and n_ in centre]
        if not mine:
            continue
        mid = np.median([centre[n_] for _, n_ in mine], axis=0)       # the median: stray pictures can't pull it
        st = min(mine, key=lambda e: np.linalg.norm(centre[e[1]] - mid))[0]
        pose[nm] = bytes(buf[st + 4:st + 60])
    for st, n_ in entries:
        if n_.split("/")[0] in pose:
            buf[st + 4:st + 60] = pose[n_.split("/")[0]]
    path.write_bytes(bytes(buf))


def solve_cameras(mode):
    """One complete camera solve (pictures, features, matching, mapper). Returns the model folder; raises SolveFailed."""
    n_imgs = build_pictures(mode)
    db.unlink(missing_ok=True)
    guided = a.guided_matching or mode == "global"
    say(f"camera solve on {n_imgs} pictures (COLMAP, GPU SIFT; {mode} solve, "
        f"{a.max_features or 8192} features per picture{', guided matching' if guided else ''})")
    run([COLMAP, "feature_extractor", "--database_path", db, "--image_path", solve, "--ImageReader.camera_model", "PINHOLE",
         "--ImageReader.single_camera_per_folder", 1, "--FeatureExtraction.use_gpu", 1,
         *(["--SiftExtraction.max_num_features", a.max_features] if a.max_features > 0 else [])])
    run([COLMAP, "exhaustive_matcher", "--database_path", db, "--FeatureMatching.use_gpu", 1,
         *(["--FeatureMatching.guided_matching", 1] if guided else [])])
    tries = {"normal": [("normal", [])], "loose": [("loose", LOOSE)], "global": [("global", [])],
             "retry": [("normal", []), ("loose", LOOSE)]}[mode]
    for ti, (label, extra) in enumerate(tries):
        found, placed, models, why = map_cameras(extra, "global_mapper" if mode == "global" else "mapper")
        missing = [nm for nm in names if nm not in {n_.split("/")[0] for n_ in placed}]
        if found is not None:
            say(f"camera solve ({label}): {len(placed)}/{n_imgs} pictures placed in the largest model ({len(models)} model(s))")
        if found is not None and not missing:
            break
        if ti + 1 < len(tries):
            say(f"camera solve ({label}) " + ("made no model" if found is None else "left out " + ", ".join(missing))
                + ": trying again with looser settings (positions can be less exact)")
    if found is None:
        raise SolveFailed(why)
    if missing:
        raise SolveFailed(f"these cameras were NOT placed: {', '.join(missing)}")
    if mode == "global":
        check_cameras_stay_put(found)
    return found


solve_modes = ["normal", "global"] if a.solve == "auto" else [a.solve]
best, solved_by, failures = None, "", []
for mode in solve_modes:
    try:
        best, solved_by = solve_cameras(mode), mode
        break
    except SolveFailed as e:
        failures.append(f"{mode} solve: {e}")
        if mode != solve_modes[-1]:
            say(f"the {mode} camera solve did not work ({e}); trying the global solve: several moments of every camera, "
                "guided matching, all cameras solved together")
if best is None:
    raise SystemExit("[prep] camera solve failed - " + "; ".join(failures) + ". The cameras share too little of the scene "
                     "for COLMAP to line them up (they need to see the same things): a walkaround video of the still scene "
                     "can bridge them, and Scene settings has more camera-solve options")
rig_model = out / "rig_model"
shutil.rmtree(rig_model, ignore_errors=True)
shutil.copytree(best, rig_model)
if solved_by == "global":
    use_typical_poses(rig_model)

rig = {"work": str(out), "images": str(images), "cams": names, "main_cams": names[:4], "steps": steps, "fps": a.fps,
       "seconds": seconds, "synced": how != "none", "sync": {"method": how, "offsets": dict(zip(
           [c["name"] for c in cams], [round(o, 4) for o in offsets]))},
       "sources": [str(c["video"]) for c in cams[:len(train)]], "held_out": str(cams[-1]["video"]) if held else "",
       "walkaround": a.walkaround, "auto_walkaround": (images / "walk").exists() and not a.walkaround,
       "walk_frames": a.walk_frames if (images / "walk").exists() else 0, "solve": solved_by, "model": str(rig_model),
       "solve_images": str(solve), "fov": [None] * len(names)}
(out / "rig.json").write_text(json.dumps(rig, indent=1))

# ---------------------------------------------------------------- 4. starting splat, trained in the LichtFeld window
if a.no_base:
    say(f"DONE (no base) in {(time.time() - T0) / 60:.1f} min: {out}")
    raise SystemExit(0)
subprocess.run([sys.executable, str(Path(__file__).with_name("train_base.py")), str(out), "--steps", str(a.base_steps)],
               check=True)
say(f"DONE in {(time.time() - T0) / 60:.1f} min: {out} (rig.json, rig_model, images, base/base.ply); "
    "next: splatpipe.train_4d job_dir=" + str(out))
print(f"JOB {out}")
