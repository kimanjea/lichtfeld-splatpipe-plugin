"""Web scene settings (views per camera, levelling rotation, lens, orbit, AR centre) for a multi-camera 4D clip,
from its own camera solve (rig_model), the same way SplatPipe's review page levels a scene.

usage: python web_scene.py <rig_model dir> <out scene.json> --title "..." [--cams cam1,cam2,...]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
__import__("sys").path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import _paths  # noqa: E402,F401  (tool paths, vendored helpers on sys.path)
from colmap_io import camera_views  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("out")
ap.add_argument("--title", required=True)
ap.add_argument("--cams", default="", help="which cameras become views (default: every camK/00000.jpg)")
a = ap.parse_args()
model = Path(a.model)
by_name = camera_views(model, by_name=True)
views = {n.split("/")[0]: v for n, v in by_name.items() if n.endswith("/00000.jpg") and n.startswith("cam")}
if a.cams:
    views = {k: views[k] for k in a.cams.split(",") if k in views}
views = dict(sorted(views.items(), key=lambda kv: (len(kv[0]), kv[0])))
if not views:
    raise SystemExit("no camK/00000.jpg views in the model")

# level: the cameras' average up becomes +Y (SplatPipe review_server._level)
up = np.mean([v["up"] for v in views.values()], axis=0)
up /= np.linalg.norm(up) or 1
axis = np.cross(up, [0.0, 1.0, 0.0])
s, c = np.linalg.norm(axis), float(up[1])
if s < 1e-8:
    rot = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
else:
    k = axis / s
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    rot = np.eye(3) + s * kx + (1 - c) * (kx @ kx)
w = math.sqrt(max(0.0, 1 + rot[0, 0] + rot[1, 1] + rot[2, 2])) / 2
q = ([(rot[2, 1] - rot[1, 2]) / (4 * w), (rot[0, 2] - rot[2, 0]) / (4 * w), (rot[1, 0] - rot[0, 1]) / (4 * w), w]
     if w > 1e-6 else ([1.0, 0.0, 0.0, 0.0] if rot[0, 0] > 0 else [0.0, 0.0, 1.0, 0.0]))
lv = {k: {n: [round(float(x), 5) for x in rot @ np.array(v[n])] for n in ("position", "target", "up")} for k, v in views.items()}

# lens of the first view's camera (vertical fov)
import struct  # noqa: E402
from colmap_bin import read_cameras, read_images  # noqa: E402  (SplatPipe-LichtFeld/pipeline)
cams = read_cameras(model / "cameras.bin")
first = next(iter(views))
img = next(r for r in read_images(model / "images.bin") if r["name"] == f"{first}/00000.jpg")
cm = cams[img["camera_id"]] if "camera_id" in img else next(iter(cams.values()))
fy = cm["params"][1] if cm["model"] in (1, 4, 5, 6, 10) else cm["params"][0]
fov = round(math.degrees(2 * math.atan(cm["height"] / (2 * fy))), 2)

# AR centre: the point every camera looks at (least squares over the viewing rays), in the first view's own frame
# (right, up, forward), which is how the player places it (player.js arFrame)
P = np.array([v["position"] for v in lv.values()])
F = np.array([np.subtract(v["target"], v["position"]) for v in lv.values()])
F /= np.linalg.norm(F, axis=1, keepdims=True)
A = sum(np.eye(3) - np.outer(f, f) for f in F)
b = sum((np.eye(3) - np.outer(f, f)) @ c for f, c in zip(F, P))
look = np.linalg.solve(A, b)
v0 = lv[first]
e, f0 = np.array(v0["position"]), np.subtract(v0["target"], v0["position"])
f0 = f0 / np.linalg.norm(f0)
r0 = np.cross(f0, v0["up"]); r0 /= np.linalg.norm(r0)
u0 = np.cross(r0, f0)
d = look - e
centre = [float(d @ r0), float(d @ u0), float(d @ f0)]
scene = {"title": a.title, "rotation": [float(x) for x in q], "fov": fov, "views": lv,
         "orbit": {"mode": "arc", "margin": 10}, "ar": {"view": first, "center": [round(x, 2) for x in centre]}}
Path(a.out).write_text(json.dumps(scene, indent=1), encoding="utf-8")
print(json.dumps({"views": list(lv), "fov": fov, "rotation": scene["rotation"], "ar": scene["ar"]}))
