"""Minimal readers for COLMAP binary models (images.bin, points3D.bin) used by the review page."""
import struct
from pathlib import Path

import numpy as np


def _qvec_to_rot(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
    ])


def read_images(model_dir: Path):
    """{image name: (camera centre, forward, up)} in world coordinates."""
    out = {}
    with open(Path(model_dir) / "images.bin", "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            _img_id, qw, qx, qy, qz, tx, ty, tz, _cam = struct.unpack("<i7di", f.read(64))
            name = bytearray()
            while (c := f.read(1)) != b"\x00":
                name += c
            (npts,) = struct.unpack("<Q", f.read(8))
            f.seek(24 * npts, 1)
            r = _qvec_to_rot((qw, qx, qy, qz))
            centre = -r.T @ np.array([tx, ty, tz])
            forward = r.T @ np.array([0.0, 0.0, 1.0])     # COLMAP cameras look down +z
            up = -(r.T @ np.array([0.0, 1.0, 0.0]))        # ... with +y pointing down the image
            out[name.decode("utf-8", "replace")] = (centre, forward, up)
    return out


_PARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}   # COLMAP model id -> param count


def vertical_fov(model_dir: Path) -> float:
    """Vertical field of view (degrees) of the first camera, from its focal length."""
    import math
    with open(Path(model_dir) / "cameras.bin", "rb") as f:
        struct.unpack("<Q", f.read(8))
        _cid, model, _w, h = struct.unpack("<iiQQ", f.read(24))
        params = struct.unpack(f"<{_PARAMS[model]}d", f.read(8 * _PARAMS[model]))
    fy = params[1] if model in (1, 4, 5, 6, 10) else params[0]   # models with separate fx, fy
    return math.degrees(2 * math.atan(h / (2 * fy)))


def read_points(model_dir: Path, limit: int = 200_000):
    """Sparse point positions (N x 3), at most `limit` of them."""
    p = Path(model_dir) / "points3D.bin"
    pts = []
    with open(p, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        step = max(1, n // limit)
        for i in range(n):
            _pid, x, y, z, _r, _g, _b, _err, track = struct.unpack("<Q3d3BdQ", f.read(51))
            f.seek(8 * track, 1)
            if i % step == 0:
                pts.append((x, y, z))
    return np.array(pts, dtype=np.float64).reshape(-1, 3)


def read_images_raw(model_dir: Path):
    """{image name: (image_id, (qw, qx, qy, qz), (tx, ty, tz), camera_id)} exactly as stored."""
    out = {}
    with open(Path(model_dir) / "images.bin", "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            img_id, qw, qx, qy, qz, tx, ty, tz, cam = struct.unpack("<i7di", f.read(64))
            name = bytearray()
            while (c := f.read(1)) != b"\x00":
                name += c
            (npts,) = struct.unpack("<Q", f.read(8))
            f.seek(24 * npts, 1)
            out[name.decode("utf-8", "replace")] = (img_id, (qw, qx, qy, qz), (tx, ty, tz), cam)
    return out


def write_images(path: Path, entries):
    """Write an images.bin with no 2D points. entries: [(image_id, qvec, tvec, camera_id, name)]."""
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(entries)))
        for img_id, q, t, cam, name in entries:
            f.write(struct.pack("<i7di", img_id, *q, *t, cam))
            f.write(name.encode("utf-8") + b"\x00")
            f.write(struct.pack("<Q", 0))


def camera_views(model_dir: Path, by_name: bool = False):
    """Viewer-ready poses for every registered frame: {frame index: {position, target, up}}.

    The target sits at the median depth of the sparse points in front of each camera, so orbiting
    turns around what the camera was actually looking at.
    """
    images = read_images(model_dir)
    try:
        pts = read_points(model_dir)
    except Exception:
        pts = np.zeros((0, 3))
    views = {}
    for name, (c, fwd, up) in images.items():
        depth = 2.0
        if len(pts):
            d = (pts - c) @ fwd
            ahead = d[d > 0]
            if len(ahead):
                depth = float(np.median(ahead))
        if by_name:
            views[name] = {"position": c.tolist(), "target": (c + fwd * depth).tolist(), "up": up.tolist()}
            continue
        try:
            idx = int(Path(name).stem)
        except ValueError:
            continue
        views[idx] = {"position": c.tolist(), "target": (c + fwd * depth).tolist(), "up": up.tolist()}
    return views
