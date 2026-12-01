"""Read COLMAP sparse .bin files (cameras, images) into plain Python: just what SplatPipe's tools need."""
import struct
from pathlib import Path

import numpy as np

MODEL_PARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}


def read_cameras(path):
    cams = {}
    with open(path, "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            cid, model, w, h = struct.unpack("<iiQQ", f.read(24))
            params = struct.unpack(f"<{MODEL_PARAMS[model]}d", f.read(8 * MODEL_PARAMS[model]))
            cams[cid] = {"model": model, "width": w, "height": h, "params": params}
    return cams


def qvec2rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
                     [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                     [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def read_images(path):
    """[{id, name, camera_id, R (world->camera), t, center, forward}] in file order"""
    out = []
    with open(path, "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            iid = struct.unpack("<i", f.read(4))[0]
            q = struct.unpack("<4d", f.read(32))
            t = np.array(struct.unpack("<3d", f.read(24)))
            cid = struct.unpack("<i", f.read(4))[0]
            name = b""
            while (c := f.read(1)) != b"\x00":
                name += c
            n2d = struct.unpack("<Q", f.read(8))[0]
            f.seek(24 * n2d, 1)
            R = qvec2rot(q)
            out.append({"id": iid, "name": name.decode(), "camera_id": cid, "R": R, "t": t,
                        "center": -R.T @ t, "forward": R[2]})
    return out


if __name__ == "__main__":
    import sys
    d = Path(sys.argv[1])
    cams = read_cameras(d / "cameras.bin")
    ims = read_images(d / "images.bin")
    print(cams)
    print(len(ims), "images;", ims[0]["name"], ims[-1]["name"], "camera ids", sorted({i["camera_id"] for i in ims}))
    c = np.array([i["center"] for i in ims])
    print("path length", np.linalg.norm(np.diff(c[np.argsort([i['name'] for i in ims])], axis=0), axis=1).sum(), "extent", c.max(0) - c.min(0))
