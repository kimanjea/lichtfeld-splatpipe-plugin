"""Side by side, per camera and moment: the real photo, the LichtFeld moment, and the 4D result (each frame PLY).
Rendered at full splat count (unlike the live view), with PSNR against the photo.

usage (SplatPipe's Python): python compare_moments.py <job> <moments dir> <4D run dir> <out.png>
                            [--frames 30,150,270] [--cams cam1,cam7,cam13] [--width 640] [--score-every 30]
--score-every N: also average PSNR over every camera at every N-th moment (both splats), printed and saved next to
the picture as JSON.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
__import__("sys").path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import _paths  # noqa: E402,F401  (tool paths, vendored helpers on sys.path)
from colmap_bin import read_cameras, read_images  # noqa: E402
from gsplat_moments import load_gsplat, read_ply  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("job")
ap.add_argument("moments")
ap.add_argument("run")
ap.add_argument("out")
ap.add_argument("--frames", default="30,150,270")
ap.add_argument("--cams", default="cam1,cam7,cam13")
ap.add_argument("--width", type=int, default=640)
ap.add_argument("--score-every", type=int, default=0)
a = ap.parse_args()
dev = "cuda"
rasterization = load_gsplat()
job = Path(a.job)
cams = read_cameras(job / "rig_model" / "cameras.bin")
ims = {r["name"].split("/")[0]: r for r in read_images(job / "rig_model" / "images.bin")}


def splat(ply):
    props, rows = read_ply(ply)
    col = {p: i for i, p in enumerate(props)}
    P = lambda names: torch.from_numpy(np.ascontiguousarray(rows[:, [col[n] for n in names]])).to(dev).float()  # noqa: E731
    rest = sorted((p for p in props if p.startswith("f_rest_")), key=lambda p: int(p[7:]))
    k = len(rest) // 3
    dc = P(["f_dc_0", "f_dc_1", "f_dc_2"])[:, None, :]
    return {"means": P(["x", "y", "z"]), "quats": torch.nn.functional.normalize(P(["rot_0", "rot_1", "rot_2", "rot_3"]), dim=1),
            "scales": torch.exp(P(["scale_0", "scale_1", "scale_2"])), "opac": torch.sigmoid(P(["opacity"])[:, 0]),
            "colors": torch.cat([dc, P(rest).reshape(-1, 3, k).transpose(1, 2)], 1) if k else dc,
            "sh": int(round(math.sqrt(k + 1))) - 1, "n": len(rows)}


def view(cam):
    r, c = ims[cam], cams[ims[cam]["camera_id"]]
    v = torch.eye(4, device=dev)
    v[:3, :3] = torch.tensor(r["R"], device=dev, dtype=torch.float32)
    v[:3, 3] = torch.tensor(r["t"], device=dev, dtype=torch.float32)
    fx, fy, cx, cy = c["params"][:4]
    K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], device=dev, dtype=torch.float32)
    return v, K, c["width"], c["height"]


@torch.no_grad()
def render(s, cam):
    v, K, W, H = view(cam)
    img, _, _ = rasterization(s["means"], s["quats"], s["scales"], s["opac"], s["colors"], v[None], K[None], W, H,
                              sh_degree=s["sh"], near_plane=0.01, far_plane=1e10, rasterize_mode="classic")
    return img[0].clamp(0, 1)


def photo(cam, k):
    _, _, W, H = view(cam)
    return torch.from_numpy(np.asarray(Image.open(job / "images" / cam / f"{k:05d}.jpg").convert("RGB").resize((W, H)))
                            .copy()).to(dev).float() / 255


def psnr(x, y):
    return -10 * math.log10(max(torch.mean((torch.round(x * 255) / 255 - y) ** 2).item(), 1e-10))


def lf_ply(k):
    old = Path(a.moments) / "sequence_packable" / f"frame_{k:05d}.ply"  # clips made before 2026-12-02
    return old if old.exists() else Path(a.moments) / "sequence" / f"frame_{k:05d}.ply"


def st_ply(k):
    return Path(a.run) / "sequence" / f"frame_{k:05d}.ply"


font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 18)
rows = []
for k in [int(x) for x in a.frames.split(",")]:
    lf, st = splat(lf_ply(k)), splat(st_ply(k))
    for cam in a.cams.split(","):
        gt = photo(cam, k)
        tiles = [("photo", gt), (f"LichtFeld moment ({lf['n'] // 1000}k)", render(lf, cam)),
                 (f"4D v8 lean ({st['n'] // 1000}k)", render(st, cam))]
        row = []
        for label, t in tiles:
            im = Image.fromarray((t.cpu().numpy() * 255).astype(np.uint8))
            im = im.resize((a.width, round(im.height * a.width / im.width)), Image.LANCZOS)
            d = ImageDraw.Draw(im)
            txt = f"{cam} moment {k}  {label}" + ("" if label == "photo" else f"  {psnr(t, gt):.2f} dB")
            d.rectangle([0, 0, d.textlength(txt, font=font) + 12, 28], fill=(0, 0, 0))
            d.text((6, 3), txt, font=font, fill=(255, 255, 255))
            row.append(im)
        rows.append(row)
    del lf, st
W, H = rows[0][0].size
sheet = Image.new("RGB", (W * 3, H * len(rows)))
for i, row in enumerate(rows):
    for j, im in enumerate(row):
        sheet.paste(im, (j * W, i * H))
sheet.save(a.out, quality=90)
print(f"[compare] {a.out}", flush=True)

if a.score_every:
    every = [n for n in ims if n.startswith("cam")]
    res = {"LichtFeld moments": [], "4D v8 lean": []}
    T = len(list((Path(a.run) / "sequence").glob("frame_*.ply")))
    for k in range(0, T, a.score_every):
        lf, st = splat(lf_ply(k)), splat(st_ply(k))
        for cam in every:
            gt = photo(cam, k)
            res["LichtFeld moments"].append(psnr(render(lf, cam), gt))
            res["4D v8 lean"].append(psnr(render(st, cam), gt))
        del lf, st
    summary = {name: round(float(np.mean(v)), 2) for name, v in res.items()}
    print(f"[compare] mean PSNR over {len(every)} cameras x {len(range(0, T, a.score_every))} moments "
          f"(training views): {summary}", flush=True)
    Path(a.out).with_suffix(".json").write_text(json.dumps(summary, indent=1))
