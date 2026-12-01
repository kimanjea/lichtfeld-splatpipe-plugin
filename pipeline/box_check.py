"""Draw focus boxes over real camera frames, to check they wrap the subject (actor, what he handles, a dog...).

usage (SplatPipe's Python): python box_check.py <scene job (rig.json, rig_model, images)> <focus_boxes.json> <out.jpg>
                                              [--cams 4] [--moment 0.5]
"""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

__import__("sys").path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import _paths  # noqa: E402,F401  (tool paths, vendored helpers on sys.path)
from colmap_io import _qvec_to_rot, read_images_raw  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("job")
ap.add_argument("boxes")
ap.add_argument("out")
ap.add_argument("--cams", type=int, default=4)
ap.add_argument("--moment", type=float, default=0.5, help="which moment of the clip, as a share of its length")
a = ap.parse_args()
job = Path(a.job)
rig = json.loads((job / "rig.json").read_text())
model = Path(rig["model"]) if Path(rig["model"]).exists() else job / "rig_model"
raw = read_images_raw(model)
cams = {}
with open(model / "cameras.bin", "rb") as f:
    (nc,) = struct.unpack("<Q", f.read(8))
    for _ in range(nc):
        cid, mdl, w, h = struct.unpack("<iiQQ", f.read(24))
        npar = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8}[mdl]
        cams[cid] = (mdl, w, h, struct.unpack(f"<{npar}d", f.read(8 * npar)))
boxes = json.loads(Path(a.boxes).read_text())["boxes"]
sg = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]
colours = [(255, 140, 0), (0, 200, 255), (255, 0, 200)]
names = rig["cams"]
pick = [names[int(i)] for i in np.linspace(0, len(names) - 1, min(a.cams, len(names)))]
T = int(round(rig["seconds"] * rig["fps"]))
k = int(a.moment * (T - 1))
tiles = []
for cam in pick:
    _, q, t, cid = raw[f"{cam}/00000.jpg"]
    R = _qvec_to_rot(q)
    mdl, w, h, p = cams[cid]
    fx, fy, cx, cy = (p[0], p[1], p[2], p[3]) if mdl in (1, 4) else (p[0], p[0], p[1], p[2])
    img_path = job / "images" / cam / f"{k:05d}.jpg"
    im = Image.open(img_path if img_path.exists() else job / "images" / cam / "00000.jpg").convert("RGB")
    s = im.width / w
    d = ImageDraw.Draw(im)
    for bi, b in enumerate(boxes):
        P = np.array(b["center"]) + sg @ np.array(b["axes"])
        pc = (R @ P.T).T + np.array(t)
        if (pc[:, 2] <= 0).any():
            continue
        uv = np.c_[fx * pc[:, 0] / pc[:, 2] + cx, fy * pc[:, 1] / pc[:, 2] + cy] * s
        for i, j in edges:
            d.line([tuple(uv[i]), tuple(uv[j])], fill=colours[bi % 3], width=4)
    d.text((10, 10), f"{cam} moment {k}", fill=(255, 255, 0))
    tiles.append(im.resize((640, int(640 * im.height / im.width))))
cols = 2
rows = (len(tiles) + 1) // 2
out = Image.new("RGB", (640 * cols, tiles[0].height * rows))
for i, tl in enumerate(tiles):
    out.paste(tl, ((i % cols) * 640, (i // cols) * tiles[0].height))
out.save(a.out, quality=90)
print(f"[box check] {len(boxes)} box(es) over {len(tiles)} cameras -> {a.out}")
