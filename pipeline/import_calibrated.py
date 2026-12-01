"""Scene job from an already calibrated, synced multi-camera capture (EasyMocap / ENeRF layout):

  <capture>/images/<cam>/000000.jpg ...   one folder per camera, frame-synced
  <capture>/intri.yml  <capture>/extri.yml   OpenCV-style K_<cam>, dist_<cam>, Rot_<cam>/R_<cam>, T_<cam> (world->camera)
  <capture>/background.ply (optional)     points that seed the starting splat

No sync or camera solve is needed. Writes the same scene job as prepare_4d.py (rig.json, rig_model, images/camK/,
_cam00/ if --held-out), then trains the starting splat in the LichtFeld window (train_base.py).
Lens distortion is ignored (PINHOLE): for ENeRF it is ~2 px at the corners of a 1920 frame.

usage: python import_calibrated.py <capture> <out job> [--seconds 10] [--fps 30] [--start-frame 0] [--width 1280]
         [--held-out 00] [--base-steps 7000] [--no-base]
"""
import argparse
import json
import re
import shutil
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
__import__("sys").path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import _paths  # noqa: E402,F401  (tool paths, vendored helpers on sys.path)
from colmap_io import write_images  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("capture")
ap.add_argument("out")
ap.add_argument("--seconds", type=float, default=10.0)
ap.add_argument("--fps", type=float, default=30.0)
ap.add_argument("--start-frame", type=int, default=0)
ap.add_argument("--width", type=int, default=1280)
ap.add_argument("--held-out", default="", help="camera name kept out of training (frames go to _cam00 for scoring)")
ap.add_argument("--base-steps", type=int, default=7000)
ap.add_argument("--no-base", action="store_true")
a = ap.parse_args()
cap, out = Path(a.capture), Path(a.out)
out.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def say(s):
    print(f"[import] {s}", flush=True)


def yml(path):
    """OpenCV FileStorage YAML: names list + matrices (data: [...])."""
    text = Path(path).read_text()
    names, inside = [], False
    for line in text.splitlines():
        if line.startswith("names:"):
            inside = True
            continue
        if inside:
            m_ = re.match(r'\s*-\s*"?([^"]+)"?\s*$', line)
            if not m_:
                break
            names.append(m_.group(1))
    mats = {}
    for m_ in re.finditer(r"^(\w+):\s*!!opencv-matrix\s*\n\s*rows:\s*(\d+)\s*\n\s*cols:\s*(\d+)\s*\n\s*dt:\s*\w\s*\n\s*data:\s*\[([^\]]*)\]",
                          text, re.M):
        r, c = int(m_.group(2)), int(m_.group(3))
        mats[m_.group(1)] = np.array([float(x) for x in m_.group(4).replace("\n", " ").split(",")]).reshape(r, c)
    return [n.strip() for n in names], mats


names_i, intr = yml(cap / "intri.yml")
names_e, extr = yml(cap / "extri.yml")
cams_all = [n for n in names_i if n in names_e and (cap / "images" / n).is_dir()]
held = [n for n in cams_all if a.held_out and n == a.held_out]
train = sorted((n for n in cams_all if n not in held), key=lambda n: (len(n), n))
steps = int(round(a.seconds * a.fps))
frames0 = sorted((cap / "images" / train[0]).glob("*.jpg"))
if len(frames0) < a.start_frame + steps:
    steps = len(frames0) - a.start_frame
    say(f"clip shortened to {steps} frames (what the capture has)")
w0, h0 = Image.open(frames0[0]).size
s = a.width / w0
W, H = a.width, int(round(h0 * s))
labels = [f"cam{i + 1}" for i in range(len(train))]
say(f"{len(train)} calibrated cameras ({', '.join(train)}), {steps} moments from frame {a.start_frame}, "
    f"{w0}x{h0} -> {W}x{H}{', held out ' + held[0] if held else ''}")


def resize_cam(src_name, dest):
    dest.mkdir(parents=True, exist_ok=True)
    files = sorted((cap / "images" / src_name).glob("*.jpg"))[a.start_frame:a.start_frame + steps]
    for k, f in enumerate(files):
        Image.open(f).convert("RGB").resize((W, H), Image.LANCZOS).save(dest / f"{k:05d}.jpg", quality=95)
    return len(files)


images = out / "images"
jobs = [(n, images / lab) for n, lab in zip(train, labels)] + ([(held[0], out / "_cam00")] if held else [])
with ThreadPoolExecutor(8) as ex:
    counts = list(ex.map(lambda j: resize_cam(*j), jobs))
if min(counts) < steps:
    raise SystemExit(f"[import] a camera has only {min(counts)} of {steps} frames")
if not held:
    (out / "_cam00").mkdir(exist_ok=True)
say(f"frames written ({time.time() - T0:.0f} s)")


def rot_to_q(R):
    tr = np.trace(R)
    if tr > 0:
        S = np.sqrt(tr + 1.0) * 2
        q = [0.25 * S, (R[2, 1] - R[1, 2]) / S, (R[0, 2] - R[2, 0]) / S, (R[1, 0] - R[0, 1]) / S]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / S, 0.25 * S, (R[0, 1] + R[1, 0]) / S, (R[0, 2] + R[2, 0]) / S]
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / S, (R[0, 1] + R[1, 0]) / S, 0.25 * S, (R[1, 2] + R[2, 1]) / S]
    else:
        S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / S, (R[0, 2] + R[2, 0]) / S, (R[1, 2] + R[2, 1]) / S, 0.25 * S]
    q = np.array(q) / np.linalg.norm(q)
    return (q if q[0] >= 0 else -q).tolist()


def rotation(n):
    """world->camera rotation, made exactly orthonormal (calibration files store ~3 decimals; LichtFeld rejects
    poses whose rotation is off by more than its tolerance)"""
    R = rotation_raw(n)
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def rotation_raw(n):
    if f"Rot_{n}" in extr:
        return extr[f"Rot_{n}"]
    rv = extr[f"R_{n}"].reshape(3)                      # Rodrigues vector
    th = np.linalg.norm(rv)
    if th < 1e-12:
        return np.eye(3)
    k = rv / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


# COLMAP model: one PINHOLE camera per view, poses at camK/00000.jpg, points from background.ply
model = out / "rig_model"
shutil.rmtree(model, ignore_errors=True)
model.mkdir()
cam_list = train + held
with open(model / "cameras.bin", "wb") as f:
    f.write(struct.pack("<Q", len(cam_list)))
    for i, n in enumerate(cam_list):
        K = intr[f"K_{n}"] * s
        f.write(struct.pack("<iiQQ", i + 1, 1, W, H))
        f.write(struct.pack("<4d", K[0, 0], K[1, 1], K[0, 2], K[1, 2]))
entries = []
for i, n in enumerate(cam_list):
    R, t = rotation(n), extr[f"T_{n}"].reshape(3)
    name = f"{labels[i]}/00000.jpg" if i < len(train) else "cam00/00000.jpg"
    entries.append((i + 1, rot_to_q(R), t.tolist(), i + 1, name))
write_images(model / "images.bin", entries)
pts, cols = np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
bg = cap / "background.ply"
if bg.exists():
    with open(bg, "rb") as f:
        h = b""
        while not h.endswith(b"end_header\n"):
            h += f.readline()
        n = int(re.search(rb"element vertex (\d+)", h).group(1))
        dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
                       ("r", "u1"), ("g", "u1"), ("b", "u1"), ("a", "u1")])
        v = np.frombuffer(f.read(n * dt.itemsize), dt, count=n)
    pts = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    cols = np.stack([v["r"], v["g"], v["b"]], 1)
with open(model / "points3D.bin", "wb") as f:
    f.write(struct.pack("<Q", len(pts)))
    for i, (p, c) in enumerate(zip(pts, cols)):
        f.write(struct.pack("<Q3d3BdQ", i + 1, *p, *map(int, c), 0.0, 0))
say(f"camera model written: {len(cam_list)} cameras, {len(pts):,} seed points from background.ply")

# solve pictures for the starting splat: every training camera's first moment
solve = out / "rig_images"
shutil.rmtree(solve, ignore_errors=True)
for lab in labels:
    (solve / lab).mkdir(parents=True)
    shutil.copy(images / lab / "00000.jpg", solve / lab / "00000.jpg")
rig = {"work": str(out), "images": str(images), "cams": labels, "main_cams": labels[:4], "steps": steps, "fps": a.fps,
       "seconds": steps / a.fps, "synced": True, "sync": {"method": "calibrated capture (frame-synced)"},
       "sources": [str(cap / "images" / n) for n in train], "held_out": held[0] if held else "", "walkaround": "",
       "walk_frames": 0, "model": str(model), "solve_images": str(solve), "fov": [None] * len(labels),
       "calibrated_from": str(cap), "camera_names": dict(zip(labels, train))}
(out / "rig.json").write_text(json.dumps(rig, indent=1))
if a.no_base:
    say(f"DONE (no base) in {(time.time() - T0) / 60:.1f} min: {out}")
    raise SystemExit(0)
subprocess.run([sys.executable, str(Path(__file__).with_name("train_base.py")), str(out), "--steps", str(a.base_steps)],
               check=True)
say(f"DONE in {(time.time() - T0) / 60:.1f} min: {out}; next: splatpipe.train_4d job_dir={out}")
print(f"JOB {out}")
