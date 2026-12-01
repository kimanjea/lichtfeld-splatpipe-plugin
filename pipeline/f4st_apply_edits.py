"""Carry edits made in LichtFeld on a PLY-sequence of a web 4D clip back into the clip (F4ST), for the whole clip.

The sequence comes from f4st_to_ply_sequence.py (frames\frame_NNNN.ply + frame_NNNN.ids.npy). In LichtFeld a crop box
only works on one frame, so edits are carried over like this:
  - crop boxes (read live from the open LichtFeld over MCP, every frame node with an enabled crop box): a clip splat is
    kept if, at its own peak moment, it sits inside any of the boxes (inverted boxes: outside). So one box drawn on
    any frame crops the whole clip.
  - deletions (selection/brush + Delete): export the edited frame from LichtFeld (File > Export PLY, or
    scene_export_ply) as edited\frame_NNNN.ply; every splat missing from it is removed from the whole clip.
    --export-edited asks the open LichtFeld to export every frame whose splat count changed.
  - move / turn / scale (--transform-from-lichtfeld): the unbaked transform of the frame node the user moved (LichtFeld
    keeps it as that node's local transform) is applied to every splat of the clip: centre, velocity, orientation,
    size and the view-dependent colour (SH rotated with the splat). Crop boxes are tested before the move (they live
    in the frame's own space). The web scene.json views / AR centre / rotation are carried along.

Writes a new clip folder (F4ST parts + scene.json + poster) that the web player loads as is.

usage: python f4st_apply_edits.py <clip folder> <frames folder> <out parent folder> --name <new clip name>
         [--crop-from-lichtfeld] [--transform-from-lichtfeld] [--edited <folder>] [--export-edited]
"""
import argparse
import gzip
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from f4st_to_ply_sequence import read_f4st  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("clip")
ap.add_argument("frames")
ap.add_argument("out")
ap.add_argument("--name", required=True)
ap.add_argument("--crop-from-lichtfeld", action="store_true")
ap.add_argument("--transform-from-lichtfeld", action="store_true")
ap.add_argument("--edited", help="folder with frame_NNNN.ply exported from LichtFeld after deleting splats")
ap.add_argument("--export-edited", action="store_true", help="export changed frames from the open LichtFeld first")
ap.add_argument("--part-mb", type=float, default=45)
a = ap.parse_args()
clip, frames = Path(a.clip), Path(a.frames)
head, c = read_f4st(clip)
n, T = head["splats"], head["frames"]
keep = np.ones(n, bool)
report = {"clip_splats": n}


def read_ply_xyz(p):
    with open(p, "rb") as f:
        h = b""
        while not h.endswith(b"end_header\n"):
            h += f.readline()
        lines = h.decode().splitlines()
        names = [l.split()[-1] for l in lines if l.startswith("property")]
        cnt = int(next(l for l in lines if l.startswith("element vertex")).split()[-1])
        return np.fromfile(f, "<f4", count=cnt * len(names)).reshape(cnt, len(names))[:, :3]


def sh_basis(d):
    """3DGS real SH basis, bands 1-3 (15 functions), for unit directions d (N,3)."""
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    xx, yy, zz = x * x, y * y, z * z
    C1 = 0.4886025119029199
    C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396]
    C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154, -0.4570457994644658,
          1.445305721320277, -0.5900435899266435]
    return np.stack([-C1 * y, C1 * z, -C1 * x,
                     C2[0] * x * y, C2[1] * y * z, C2[2] * (2 * zz - xx - yy), C2[3] * x * z, C2[4] * (xx - yy),
                     C3[0] * y * (3 * xx - yy), C3[1] * x * y * z, C3[2] * y * (4 * zz - xx - yy),
                     C3[3] * z * (2 * zz - 3 * xx - 3 * yy), C3[4] * x * (4 * zz - xx - yy), C3[5] * z * (xx - yy),
                     C3[6] * x * (xx - 3 * yy)], 1)


def sh_rotation(R, k):
    """k x k matrix D with new_coeffs = D @ coeffs, so the colour seen from R d equals the old colour from d."""
    rng = np.random.default_rng(0)
    d = rng.normal(size=(4000, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    Yd, Yr = sh_basis(d)[:, :k], sh_basis(d @ R)[:, :k]          # (d @ R) = R^T d per row
    return np.linalg.lstsq(Yd, Yr, rcond=None)[0]


def quat_mul(q1, q2):  # (w, x, y, z)
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2.T
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], 1)


if a.crop_from_lichtfeld or a.export_edited or a.transform_from_lichtfeld:
    import lfs_mcp as m
    m.init()
    nodes = [x for x in m.tool("scene_list_nodes")["nodes"] if x["type"] == "splat" and "_frame_" in x["name"]]

if a.crop_from_lichtfeld:
    boxes = []
    for x in nodes:
        if not x.get("has_crop_box"):
            continue
        b = m.tool("crop_box_get", node=x["name"])["crop_box"]
        if b["enabled"]:
            boxes.append({"frame": x["name"], "min": b["min"], "max": b["max"], "inverse": b["inverse"],
                          "M": np.array(b["local_matrix"], dtype=np.float64)})
    if not boxes:
        sys.exit("no enabled crop box on any frame in LichtFeld")
    tpk = np.clip(c["tau"], 0, T - 1)
    dt = tpk - c["tau"]
    P = np.stack([c["x"] + c["vx"] * dt, c["y"] + c["vy"] * dt, c["z"] + c["vz"] * dt, np.ones(n)], 1)
    inside_any = np.zeros(n, bool)
    for b in boxes:
        # LichtFeld's local_matrix: crop box -> node space (row-major, translation in the last column or row)
        M = b["M"] if abs(b["M"][3, :3]).sum() < 1e-9 else b["M"].T
        L = (np.linalg.inv(M) @ P.T).T[:, :3]
        ins = np.all((L >= b["min"]) & (L <= b["max"]), 1)
        inside_any |= ~ins if b["inverse"] else ins
    keep &= inside_any
    report["crop_boxes"] = [{k: v for k, v in b.items() if k != "M"} for b in boxes]
    report["removed_by_crop"] = int((~inside_any).sum())

if a.export_edited:
    a.edited = a.edited or str(frames.parent / "edited")
    Path(a.edited).mkdir(parents=True, exist_ok=True)
    for x in nodes:
        f = int(x["name"].rsplit("_", 1)[1])
        ids = frames / f"frame_{f:04d}.ids.npy"
        if ids.exists() and x["gaussian_count"] and x["gaussian_count"] != len(np.load(ids)):
            m.tool("scene_export_ply", path=str(Path(a.edited, f"frame_{f:04d}.ply").resolve()), node=x["name"],
                   include_provenance=False)

if a.edited:
    deleted = np.zeros(n, bool)
    for p in sorted(Path(a.edited).glob("frame_*.ply")):
        stem = p.stem
        ids = np.load(frames / f"{stem}.ids.npy")
        orig = read_ply_xyz(frames / f"{stem}.ply")
        now = read_ply_xyz(p)
        have = {tuple(r) for r in now.tolist()}
        gone = np.array([tuple(r) not in have for r in orig.tolist()])
        deleted[ids[gone]] = True
        report.setdefault("edited_frames", {})[stem] = int(gone.sum())
    keep &= ~deleted
    report["removed_by_deletion"] = int(deleted.sum())

Lm = np.eye(4)
if a.transform_from_lichtfeld:
    moved = []
    for x in nodes + [{"name": "frames"}]:
        t = m.tool("transform_get", node=x["name"])["nodes"][0]["local"]
        M = np.array(t["matrix"], dtype=np.float64)
        if abs(M - np.eye(4)).max() > 1e-6:
            moved.append((x["name"], M))
    if len(moved) > 1 and not all(abs(M - moved[0][1]).max() < 1e-5 for _, M in moved):
        sys.exit("more than one frame was moved differently: " + ", ".join(nm for nm, _ in moved))
    if moved:
        Lm = moved[0][1] if abs(moved[0][1][3, :3]).sum() < 1e-9 else moved[0][1].T
        A = Lm[:3, :3]
        s = np.cbrt(np.linalg.det(A))
        R = A / s
        if abs(R @ R.T - np.eye(3)).max() > 1e-3:
            sys.exit("non-uniform scale on the moved frame isn't supported")
        P = np.stack([c["x"], c["y"], c["z"]], 1).astype(np.float64)
        P = P @ A.T + Lm[:3, 3]
        V = np.stack([c["vx"], c["vy"], c["vz"]], 1).astype(np.float64) @ A.T
        for i, k in enumerate("xyz"):
            c[k], c["v" + k] = P[:, i].astype(np.float32), V[:, i].astype(np.float32)
        c["dur"] = c["dur"]  # time is unchanged
        for i in range(3):
            c[f"scale_{i}"] = (c[f"scale_{i}"] + np.log(s)).astype(np.float32)
        from scipy.spatial.transform import Rotation as Rot
        qx, qy, qz, qw = Rot.from_matrix(R).as_quat()
        q = quat_mul((qw, qx, qy, qz), np.stack([c[f"rot_{i}"] for i in range(4)], 1).astype(np.float64))
        for i in range(4):
            c[f"rot_{i}"] = q[:, i].astype(np.float32)
        k = (head.get("sh_degree", 0) + 1) ** 2 - 1
        if k:
            D = sh_rotation(R, k)
            for ch in range(3):
                names = [f"f_rest_{ch * k + j}" for j in range(k)]
                Cf = np.stack([c[nm] for nm in names], 1).astype(np.float64) @ D.T
                for j, nm in enumerate(names):
                    c[nm] = Cf[:, j].astype(np.float32)
        report["transform"] = {"from_node": moved[0][0], "matrix": Lm.round(6).tolist(), "scale": round(float(s), 6),
                               "rotation_deg": round(float(np.degrees(Rot.from_matrix(R).magnitude())), 3)}

# write the new clip (same F4ST layout as export_spacetime.py)
props = head["props"]
payload = b"".join(np.ascontiguousarray(c[p][keep], dtype="<f4" if p in head["f32"] else "<f2").tobytes() for p in props)
z = gzip.compress(payload, 9)
nh = dict(head, splats=int(keep.sum()), raw_bytes=len(payload))
hb = json.dumps(nh).encode()
blob = b"F4ST" + len(hb).to_bytes(4, "little") + hb + z
folder = Path(a.out) / a.name
folder.mkdir(parents=True, exist_ok=True)
for old in folder.glob(f"{a.name}.f4st.*"):
    old.unlink()
step = int(a.part_mb * 2**20)
parts = []
for i in range(0, len(blob), step):
    pth = folder / f"{a.name}.f4st.{i // step + 1:02d}"
    pth.write_bytes(blob[i:i + step])
    parts.append(pth.name)
scene = json.loads((clip / "scene.json").read_text(encoding="utf-8"))
scene.update(parts=parts, bytes=len(blob), download_bytes=len(blob), splats=int(keep.sum()))
if abs(Lm - np.eye(4)).max() > 1e-9:
    # the web player turns the splats by scene["rotation"] (x, y, z, w); its views and AR centre are in that turned
    # space. Unturned move: keep the site's levelling and shift everything with the splats. A turn made in LichtFeld:
    # show the clip upright as LichtFeld does (its view flips Y and Z), and carry the views over.
    from scipy.spatial.transform import Rotation as Rot
    Rw = Rot.from_quat(scene["rotation"]).as_matrix() if scene.get("rotation") else np.eye(3)
    turned = abs(Lm[:3, :3] / np.cbrt(np.linalg.det(Lm[:3, :3])) - np.eye(3)).max() > 1e-6
    Q = np.diag([1.0, -1.0, -1.0]) if turned else Rw
    Wn = np.eye(4)
    Wn[:3, :3] = Q
    Wo = np.eye(4)
    Wo[:3, :3] = Rw
    G = Wn @ Lm @ np.linalg.inv(Wo)                              # old web space -> new web space
    pt = lambda p: (G[:3, :3] @ np.array(p) + G[:3, 3]).round(5).tolist()  # noqa: E731
    dr = lambda v: (lambda u: (u / np.linalg.norm(u)).round(5).tolist())(G[:3, :3] @ np.array(v))  # noqa: E731
    for v in (scene.get("views") or {}).values():
        v["position"], v["target"], v["up"] = pt(v["position"]), pt(v["target"]), dr(v["up"])
    if scene.get("ar", {}).get("center"):
        scene["ar"]["center"] = pt(scene["ar"]["center"])
    scene["rotation"] = Rot.from_matrix(Q).as_quat().round(8).tolist()
(folder / "scene.json").write_text(json.dumps(scene, indent=1), encoding="utf-8")
for extra in ("poster.jpg",):
    if (clip / extra).exists():
        shutil.copy2(clip / extra, folder / extra)
report.update(kept=int(keep.sum()), MB=round(len(blob) / 2**20, 1), folder=str(folder))
(folder / "edits.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
print(json.dumps(report, indent=1))
