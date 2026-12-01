"""Render a PLY-sequence 4D clip in the open LichtFeld window along a camera move with speed ramps (slow motion on
the key action, fast elsewhere), frame by frame, to an MP4. Several clips can be rendered along the identical path
and joined side by side.

usage: python lfs_sequence_video.py <out.mp4> <label>=<frames folder> [<label>=<frames folder> ...]
         --eye x,y,z --target x,y,z --up x,y,z [--fps 30] [--clip-fps 30] [--width 960]
         [--ramp "0:1,1:0.25,1.75:2"]  clip-time:speed breakpoints (speed holds until the next breakpoint)
         [--yaw "0,-25,-10"] [--dolly "1,0.85,0.75"]  camera keys spread over the video, eased
Camera values are in LichtFeld's viewer space (imported PLYs show with Y and Z flipped).
"""
import argparse
import base64
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import lfs_mcp as m  # noqa: E402

__import__("sys").path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import _paths  # noqa: E402,F401  (tool paths, vendored helpers on sys.path)
FF = _paths.FFMPEG
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("clips", nargs="+")
ap.add_argument("--eye", required=True)
ap.add_argument("--target", required=True)
ap.add_argument("--up", required=True)
ap.add_argument("--fov", type=float, default=55)
ap.add_argument("--fps", type=float, default=30)
ap.add_argument("--clip-fps", type=float, default=30)
ap.add_argument("--width", type=int, default=960)
ap.add_argument("--ramp", default="0:1,1:0.25,1.75:2")
ap.add_argument("--yaw", default="0,-25,-10")
ap.add_argument("--dolly", default="1,0.85,0.75")
ap.add_argument("--aspect", default="", help="e.g. 16:9: render at the viewport's own shape with a wider lens and keep "
                "the middle at this shape (--fov is then the output's vertical field of view)")
a = ap.parse_args()
vec = lambda s: np.array([float(x) for x in s.split(",")])  # noqa: E731
E0, TG, UP = vec(a.eye), vec(a.target), vec(a.up)
UP = UP / np.linalg.norm(UP)


def clip_times(n_frames):
    """output frame -> clip time (s), following the ramp, until the clip ends"""
    pts = sorted((float(t), float(s)) for t, s in (p.split(":") for p in a.ramp.split(",")))
    end = n_frames / a.clip_fps
    out, t, dt = [], 0.0, 1.0 / a.fps
    while t <= end - 1e-6:
        out.append(t)
        speed = [s for c, s in pts if c <= t + 1e-9][-1]
        t += speed * dt
    return out


def ease(u):
    return 0.5 - 0.5 * math.cos(math.pi * u)


def keyed(keys, u):
    if len(keys) == 1:
        return keys[0]
    x = u * (len(keys) - 1)
    i = min(int(x), len(keys) - 2)
    return keys[i] + (keys[i + 1] - keys[i]) * ease(x - i)


def camera(u):
    yaw, dolly = keyed(vec(a.yaw), u), keyed(vec(a.dolly), u)
    v = E0 - TG
    t = math.radians(yaw)
    v = v * math.cos(t) + np.cross(UP, v) * math.sin(t) + UP * (UP @ v) * (1 - math.cos(t))
    return (TG + v * dolly).tolist()


m.init()
FOV = a.fov
if a.aspect:
    import io
    from PIL import Image
    aw, ah = (float(x) for x in a.aspect.split(":"))
    r0 = m.call("tools/call", {"name": "render_capture", "arguments": {"width": a.width}})
    probe = Image.open(io.BytesIO(base64.b64decode([c for c in r0["content"] if c.get("type") == "image"][0]["data"])))
    keep_h = a.width * ah / aw
    if keep_h > probe.height:
        raise SystemExit(f"[video] the viewport ({probe.width}x{probe.height}) is wider than {a.aspect}; drop --aspect")
    FOV = math.degrees(2 * math.atan(math.tan(math.radians(a.fov / 2)) * probe.height / keep_h))
    print(f"[video] viewport {probe.width}x{probe.height}: rendering at {FOV:.1f} deg, keeping the middle {a.aspect}", flush=True)
tmp = Path(a.out).with_suffix("")
tmp.mkdir(parents=True, exist_ok=True)
rendered = []
for spec in a.clips:
    label, folder = spec.split("=", 1)
    frames = sorted(Path(folder).glob("*.ply"))
    m.tool("sequencer_load_ply_sequence", directory=str(Path(folder).resolve()), fps=a.clip_fps)
    times = clip_times(len(frames))
    d = tmp / label.replace(" ", "_")
    d.mkdir(exist_ok=True)
    print(f"[video] {label}: {len(frames)} clip frames -> {len(times)} video frames", flush=True)
    for i, ct in enumerate(times):
        f = min(len(frames) - 1, int(round(ct * a.clip_fps)))
        m.tool("sequencer_scrub", frame=f)
        m.tool("camera_set_view", eye=camera(i / max(1, len(times) - 1)), target=TG.tolist(), up=UP.tolist(), fov_degrees=FOV)
        for _ in range(60):
            if m.tool("sequencer_get")["ply_player"]["displayed_frame"] == f:
                break
            time.sleep(0.05)
        time.sleep(0.08)
        r = m.call("tools/call", {"name": "render_capture", "arguments": {"width": a.width}})
        img = [c for c in r["content"] if c.get("type") == "image"][0]["data"]
        raw = base64.b64decode(img)
        if a.aspect:
            im = Image.open(io.BytesIO(raw))
            top = round((im.height - keep_h) / 2)
            im.crop((0, top, im.width, top + round(keep_h))).save(d / f"{i:04d}.png")
        else:
            (d / f"{i:04d}.png").write_bytes(raw)
    rendered.append((label, d))
font = "fontfile='C\\:/Windows/Fonts/segoeui.ttf'"
inputs, filt = [], []
for i, (label, d) in enumerate(rendered):
    inputs += ["-framerate", str(a.fps), "-i", str(d / "%04d.png")]
    filt.append(f"[{i}:v]scale={a.width}:-2,drawtext={font}:text='{label}':x=12:y=10:fontsize=22:fontcolor=white:"
                f"box=1:boxcolor=black@0.6:boxborderw=6[v{i}]")
stack = "".join(f"[v{i}]" for i in range(len(rendered))) + (f"hstack={len(rendered)}" if len(rendered) > 1 else "null")
subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-y", *inputs, "-filter_complex", ";".join(filt) + ";" + stack +
                ",pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", a.out], check=True)
print(f"[video] {a.out}", flush=True)
