"""Camera pan over a PLY-sequence 4D clip, rendered directly with gsplat (one frame in memory at a time, full SH), with
the same eased orbit, dolly and speed ramps as lfs_sequence_video.py. For clips too heavy for LichtFeld's sequence
player on an 8 GB card (it keeps ~32 frames on the GPU).

usage (SplatPipe's Python): python pan_render.py <out.mp4> <frames folder | one .ply> --eye x,y,z --target x,y,z
         --up x,y,z [--world] [--label "..."] [--fov 34] [--size 1920x1080] [--fps 30] [--clip-fps 30]
         [--ramp "0:1,1:0.25,1.75:2"] [--yaw "0,-25,-10"] [--dolly "1,0.85,0.75"] [--seconds 8]
       or --from-view instead of --eye/--target/--up: start from the LichtFeld window's current view (its MCP server).
Camera values are in LichtFeld's viewer space (Y and Z flipped) unless --world. A still splat (one .ply) needs
--seconds (default 8 for one frame); a clip plays its frames once unless --loops or --seconds say otherwise.
"""
import argparse
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
__import__("sys").path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import _paths  # noqa: E402,F401  (tool paths, vendored helpers on sys.path)
from gsplat_moments import load_gsplat, read_ply  # noqa: E402

FF = _paths.FFMPEG
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("frames")
ap.add_argument("--eye")
ap.add_argument("--target")
ap.add_argument("--up")
ap.add_argument("--from-view", action="store_true", help="start from LichtFeld's current viewport camera")
ap.add_argument("--seconds", type=float, default=0, help="video length; a still splat defaults to 8")
ap.add_argument("--world", action="store_true")
ap.add_argument("--label", default="")
ap.add_argument("--fov", type=float, default=34)
ap.add_argument("--size", default="1920x1080")
ap.add_argument("--fps", type=float, default=30)
ap.add_argument("--clip-fps", type=float, default=30)
ap.add_argument("--ramp", default="0:1,1:0.25,1.75:2")
ap.add_argument("--yaw", default="0,-25,-10")
ap.add_argument("--dolly", default="1,0.85,0.75")
ap.add_argument("--loops", type=int, default=1, help="play the clip this many times during the pan (ramp times span all)")
a = ap.parse_args()
vec = lambda s: np.array([float(x) for x in s.split(",")])  # noqa: E731
if a.from_view:
    import lfs_mcp
    lfs_mcp.init()
    cam = lfs_mcp.tool("camera_get")["camera"]
    a.eye, a.target, a.up = (",".join(f"{v:.6f}" for v in cam[k]) for k in ("eye", "target", "up"))
    a.fov, a.world = float(cam.get("fov_degrees") or a.fov), False
    print(f"[pan] starting from the LichtFeld view: eye {a.eye}, looking at {a.target}", flush=True)
if not (a.eye and a.target and a.up):
    sys.exit("[pan] give --eye, --target and --up, or --from-view")
F = np.eye(3) if a.world else np.diag([1.0, -1.0, -1.0])
E0, TG, UP = F @ vec(a.eye), F @ vec(a.target), F @ vec(a.up)
UP /= np.linalg.norm(UP)
W, H = (int(x) for x in a.size.split("x"))
fy = H / 2 / math.tan(math.radians(a.fov / 2))
dev = "cuda"
K = torch.tensor([[fy, 0, W / 2], [0, fy, H / 2], [0, 0, 1]], device=dev, dtype=torch.float32)


def clip_times(n_frames):
    pts = sorted((float(t), float(s)) for t, s in (p.split(":") for p in a.ramp.split(",")))
    end, out, t = n_frames / a.clip_fps, [], 0.0
    while t <= end - 1e-6:
        out.append(t)
        t += [s for c, s in pts if c <= t + 1e-9][-1] / a.fps
    return out


def ease(u):
    return 0.5 - 0.5 * math.cos(math.pi * u)


def keyed(keys, u):
    if len(keys) == 1:
        return keys[0]
    x = u * (len(keys) - 1)
    i = min(int(x), len(keys) - 2)
    return keys[i] + (keys[i + 1] - keys[i]) * ease(x - i)


def eye_at(u):
    v, t = E0 - TG, math.radians(keyed(vec(a.yaw), u))
    v = v * math.cos(t) + np.cross(UP, v) * math.sin(t) + UP * (UP @ v) * (1 - math.cos(t))
    return TG + v * keyed(vec(a.dolly), u)


def viewmat(eye):
    f = TG - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, UP)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    R = np.stack([r, -u, f])                           # OpenCV camera: x right, y down, z forward
    v = np.eye(4)
    v[:3, :3], v[:3, 3] = R, -R @ eye
    return torch.tensor(v, device=dev, dtype=torch.float32)


def splat(ply):
    props, rows = read_ply(ply)
    col = {p: i for i, p in enumerate(props)}
    P = lambda names: torch.from_numpy(np.ascontiguousarray(rows[:, [col[n] for n in names]])).to(dev).float()  # noqa: E731
    rest = sorted((p for p in props if p.startswith("f_rest_")), key=lambda p: int(p[7:]))
    k = len(rest) // 3
    dc = P(["f_dc_0", "f_dc_1", "f_dc_2"])[:, None, :]
    return (P(["x", "y", "z"]), torch.nn.functional.normalize(P(["rot_0", "rot_1", "rot_2", "rot_3"]), dim=1),
            torch.exp(P(["scale_0", "scale_1", "scale_2"])), torch.sigmoid(P(["opacity"])[:, 0]),
            torch.cat([dc, P(rest).reshape(-1, 3, k).transpose(1, 2)], 1) if k else dc, int(round(math.sqrt(k + 1))) - 1)


rasterization = load_gsplat()
src = Path(a.frames)
frames = [src] if src.is_file() else sorted(src.glob("*.ply"))
if not frames:
    sys.exit(f"[pan] no .ply in {src}")
if a.seconds or len(frames) == 1:
    a.loops = max(1, round((a.seconds or 8.0) * a.clip_fps / len(frames)))
times = clip_times(len(frames) * a.loops)
tmp = Path(a.out).with_suffix("")
tmp.mkdir(parents=True, exist_ok=True)
print(f"[pan] {len(frames)} clip frames -> {len(times)} video frames at {W}x{H}", flush=True)
cur, s = -1, None
with torch.no_grad():
    for i, ct in enumerate(times):
        f = min(len(frames) * a.loops - 1, int(round(ct * a.clip_fps))) % len(frames)
        if f != cur:
            s, cur = splat(frames[f]), f
        means, quats, scales, opac, colors, sh = s
        img, _, _ = rasterization(means, quats, scales, opac, colors, viewmat(eye_at(i / max(1, len(times) - 1)))[None],
                                  K[None], W, H, sh_degree=sh, near_plane=0.01, far_plane=1e10)
        Image.fromarray((img[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)).save(tmp / f"{i:04d}.png")
        if i % 50 == 0:
            print(f"[pan] frame {i}/{len(times)} (clip moment {f})", flush=True)
font = "fontfile='C\\:/Windows/Fonts/segoeui.ttf'"
vf = (f"drawtext={font}:text='{a.label}':x=16:y=14:fontsize=30:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=8,"
      if a.label else "")
subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-y", "-framerate", str(a.fps), "-i", str(tmp / "%04d.png"),
                "-vf", vf + "format=yuv420p", "-c:v", "libx264", "-crf", "18", "-movflags", "+faststart", a.out], check=True)
print(f"[pan] {a.out}", flush=True)
