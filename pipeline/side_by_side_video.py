"""Side-by-side video of a trained clip: the real camera footage (left) and the trained splat rendered from that same
camera (right), every frame, with PSNR against the photo. Renders offline with gsplat at full splat count, so the
LichtFeld window is not touched.

usage (SplatPipe's Python): python side_by_side_video.py <scene job> <clip: run folder or its sequence/> <out.mp4>
                            [--cam cam1] [--width 960] [--fps 30] [--label "frame by frame"]
                            [--first k] [--last k] [--no-score]
The scene job is the folder Set up scene made (rig_model/, images/); the clip's frame k is the scene's moment k.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
import _paths  # noqa: E402,F401  (tool paths, vendored helpers on sys.path)
from colmap_bin import read_cameras, read_images  # noqa: E402
from gsplat_moments import load_gsplat, read_ply  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("job")
ap.add_argument("clip")
ap.add_argument("out")
ap.add_argument("--cam", default="cam1")
ap.add_argument("--width", type=int, default=960, help="width of each half")
ap.add_argument("--fps", type=float, default=30.0)
ap.add_argument("--label", default="trained splat")
ap.add_argument("--no-score", action="store_true", help="leave the PSNR off the picture (clips for people)")
ap.add_argument("--first", type=int, default=-1, help="first moment to include (default: all)")
ap.add_argument("--last", type=int, default=-1, help="last moment to include (default: all)")
ap.add_argument("--move", action="store_true",
                help="the splat side starts at the real camera, then slowly pans and moves in on the action "
                     "(the first focus box, or --target); the real side stays put")
ap.add_argument("--move-style", default="closeup", choices=["closeup", "sway"],
                help="--move: closeup = pan and move in once; sway = swing side to side and back, same distance")
ap.add_argument("--pan-deg", type=float, default=15.0, help="--move: how far the camera orbits (degrees)")
ap.add_argument("--dolly", type=float, default=0.4, help="--move: share of the distance to the target to move in")
ap.add_argument("--target", default="", help="--move: x,y,z to move in on (default: the first focus box's center)")
a = ap.parse_args()

dev = "cuda"
rasterization = load_gsplat()
job = Path(a.job)
seq = Path(a.clip) / "sequence" if (Path(a.clip) / "sequence").is_dir() else Path(a.clip)
frames = [f for f in sorted(seq.glob("frame_*.ply"))
          if (a.first < 0 or int(f.stem.split("_")[1]) >= a.first) and (a.last < 0 or int(f.stem.split("_")[1]) <= a.last)]
if not frames:
    sys.exit(f"[sbs] no frames in {seq}")
cams = read_cameras(job / "rig_model" / "cameras.bin")
ims = {r["name"].split("/")[0]: r for r in read_images(job / "rig_model" / "images.bin")}
if a.cam not in ims:
    sys.exit(f"[sbs] no camera {a.cam}; the scene has {', '.join(sorted(ims))}")
r, c = ims[a.cam], cams[ims[a.cam]["camera_id"]]
V = torch.eye(4, device=dev)
V[:3, :3] = torch.tensor(r["R"], device=dev, dtype=torch.float32)
V[:3, 3] = torch.tensor(r["t"], device=dev, dtype=torch.float32)
fx, fy, cx, cy = c["params"][:4]
K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], device=dev, dtype=torch.float32)
W, H = c["width"], c["height"]
w = a.width - a.width % 2
h = round(H * w / W)
h -= h % 2
V0 = V.clone()
TARGET = None
if a.move:
    if a.target:
        TARGET = np.array([float(v) for v in a.target.split(",")], np.float64)
    else:
        TARGET = np.array(json.loads((job / "focus_boxes.json").read_text())["boxes"][0]["center"], np.float64)


def moved_view(angle, e, dolly):
    """The real camera orbited by `angle` degrees about its own up axis through the target (a rigid turn, so the
    target keeps its place in the picture), turned e (0..1) of the way to face the target, and moved `dolly` of the
    way in. moved_view(0, 0, 0) is exactly the real camera."""
    R0, t0 = V0[:3, :3].double().cpu().numpy(), V0[:3, 3].double().cpu().numpy()
    C0 = -R0.T @ t0
    up = -R0[1] / np.linalg.norm(R0[1])
    th = math.radians(angle)
    k_ = np.array([[0, -up[2], up[1]], [up[2], 0, -up[0]], [-up[1], up[0], 0]])
    rot = np.eye(3) + math.sin(th) * k_ + (1 - math.cos(th)) * k_ @ k_
    C = TARGET + rot @ (C0 - TARGET)
    c2w = rot @ R0.T
    to_t = (TARGET - C) / np.linalg.norm(TARGET - C)
    z = (1 - e) * c2w[:, 2] + e * to_t
    z /= np.linalg.norm(z)
    x = np.cross(c2w[:, 1], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    C = TARGET + (C - TARGET) * (1 - dolly)
    R = np.stack([x, y, z], 1).T
    out = torch.eye(4, device=dev)
    out[:3, :3] = torch.tensor(R, device=dev, dtype=torch.float32)
    out[:3, 3] = torch.tensor(-R @ C, device=dev, dtype=torch.float32)
    return out


@torch.no_grad()
def render(ply):
    props, rows = read_ply(ply)
    col = {p: i for i, p in enumerate(props)}
    P = lambda names: torch.from_numpy(np.ascontiguousarray(rows[:, [col[n] for n in names]])).to(dev).float()  # noqa: E731
    rest = sorted((p for p in props if p.startswith("f_rest_")), key=lambda p: int(p[7:]))
    k = len(rest) // 3
    dc = P(["f_dc_0", "f_dc_1", "f_dc_2"])[:, None, :]
    colors = torch.cat([dc, P(rest).reshape(-1, 3, k).transpose(1, 2)], 1) if k else dc
    img, _, _ = rasterization(P(["x", "y", "z"]), torch.nn.functional.normalize(P(["rot_0", "rot_1", "rot_2", "rot_3"]), dim=1),
                              torch.exp(P(["scale_0", "scale_1", "scale_2"])), torch.sigmoid(P(["opacity"])[:, 0]), colors,
                              V[None], K[None], W, H, sh_degree=int(round(math.sqrt(k + 1))) - 1, near_plane=0.01,
                              far_plane=1e10, rasterize_mode="classic")
    return img[0].clamp(0, 1), len(rows)


font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", max(14, w // 48))


def tile(arr, text):
    im = Image.fromarray(arr).resize((w, h), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, d.textlength(text, font=font) + 14, font.size + 12], fill=(0, 0, 0))
    d.text((7, 4), text, font=font, fill=(255, 255, 255))
    return im


ff = shutil.which("ffmpeg") or os.environ.get("SPLATPIPE_FFMPEG", "ffmpeg")
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
enc = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{2 * w}x{h}",
                        "-r", str(a.fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
scores = []
for i, f in enumerate(frames):
    k = int(f.stem.split("_")[1])
    gt = np.asarray(Image.open(job / "images" / a.cam / f"{k:05d}.jpg").convert("RGB").resize((W, H)))
    s_ = i / max(1, len(frames) - 1)
    if a.move and a.move_style == "closeup":  # eased 0 -> 1 over the clip: starts and ends gently
        e_ = 0.5 - 0.5 * math.cos(math.pi * s_)
        V = moved_view(a.pan_deg * e_, e_, a.dolly * e_)
    elif a.move:  # side to side: centre -> right -> left -> centre, same distance
        V = moved_view(a.pan_deg * math.sin(2 * math.pi * s_), 0.0, 0.0)
    img, n = render(f)
    g = torch.from_numpy(gt.copy()).to(dev).float() / 255
    p = -10 * math.log10(max(torch.mean((torch.round(img * 255) / 255 - g) ** 2).item(), 1e-10))
    scores.append(p)
    out = Image.new("RGB", (2 * w, h))
    out.paste(tile(gt, f"{a.cam}  real  {k / a.fps:5.2f} s"), (0, 0))
    show_score = not (a.no_score or a.move)  # a moved camera has no photo to score against
    out.paste(tile((img.cpu().numpy() * 255).astype(np.uint8), f"{a.label}  {n // 1000}k splats" + (f"  {p:.1f} dB" if show_score else "")), (w, 0))
    enc.stdin.write(out.tobytes())
    if i % 30 == 0 or i == len(frames) - 1:
        print(f"[sbs] frame {i + 1}/{len(frames)}  {p:.2f} dB", flush=True)
enc.stdin.close()
if enc.wait():
    sys.exit("[sbs] ffmpeg failed")
print(f"[sbs] DONE {a.out}: {len(frames)} frames" + ("" if a.move else
      f", mean PSNR {np.mean(scores):.2f} dB on {a.cam} (a training camera)"), flush=True)
