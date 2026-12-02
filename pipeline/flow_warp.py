"""Flow-guided head start for lfs_4d.py: before moment k trains, move the actor's splats to where the photos show
the actor went.

1. flow_precompute.py measured, per camera, how each pixel moved from photo k-1 to photo k.
2. Each splat inside the focus box is projected into every camera where it is visible (in front of the rendered
   depth). Its 3D move dX is the least-squares fit of all those cameras' flows: sum J^T J dX = sum J^T flow, with J the
   2x3 projection Jacobian. Needs >= 3 cameras.
3. Moves are smoothed (3 cm voxel average) so neighbours move together, clamped, and added to the splat positions.
"""
import json
import math
from pathlib import Path

import numpy as np
import torch

from colmap_bin import read_cameras, read_images
from gsplat_moments import load_gsplat

DEV = "cuda"


class FlowWarp:
    def __init__(self, model, flow_dir, box_json, fields, min_cams=3, voxel=0.03, max_move=0.3):
        self.flow_dir = Path(flow_dir)
        self.cams = json.loads((self.flow_dir / "cams.json").read_text())
        cams = read_cameras(Path(model) / "cameras.bin")
        ims = {r["name"].split("/")[0]: r for r in read_images(Path(model) / "images.bin")}
        R, t, K = [], [], []
        for c in self.cams:
            r, cc = ims[c], cams[ims[c]["camera_id"]]
            fx, fy, cx, cy = cc["params"][:4]
            R.append(r["R"]); t.append(r["t"])
            K.append([[fx / 2, 0, cx / 2], [0, fy / 2, cy / 2], [0, 0, 1]])  # flow is at half size
        self.W, self.H = cams[ims[self.cams[0]]["camera_id"]]["width"] // 2, cams[ims[self.cams[0]]["camera_id"]]["height"] // 2
        self.R = torch.tensor(np.array(R), device=DEV, dtype=torch.float32)
        self.t = torch.tensor(np.array(t), device=DEV, dtype=torch.float32)
        self.K = torch.tensor(K, device=DEV, dtype=torch.float32)
        V = torch.eye(4, device=DEV).repeat(len(self.cams), 1, 1)
        V[:, :3, :3], V[:, :3, 3] = self.R, self.t
        self.V = V
        boxes = json.loads(Path(box_json).read_text())["boxes"]
        self.boxes = [(np.array(b["center"]), np.array(b["axes"])) for b in boxes]
        ix = {f: i for i, f in enumerate(fields)}
        self.XYZ = [ix["x"], ix["y"], ix["z"]]
        self.SC = [ix[f"scale_{i}"] for i in range(3)]
        self.ROT = [ix[f"rot_{i}"] for i in range(4)]
        self.OPA = ix["opacity"]
        self.min_cams, self.voxel, self.max_move = min_cams, voxel, max_move
        self.ras = load_gsplat()

    def inside(self, X):
        m = np.zeros(len(X), bool)
        for c, A in self.boxes:
            local = (X - c) @ (A / (A ** 2).sum(1, keepdims=True)).T  # coordinates in box half-extents
            m |= (np.abs(local) <= 1).all(1)
        return m

    @torch.no_grad()
    def __call__(self, rows, k):
        """rows: (N, fields) float32 numpy of moment k-1. Returns (moved rows, stats dict)."""
        f = self.flow_dir / f"flow_{k:05d}.npy"
        if not f.exists():
            return rows, {"moved": 0, "note": "no flow"}
        flow = torch.from_numpy(np.load(f).astype(np.float32)).to(DEV)  # (C, H, W, 2)
        X_all = torch.from_numpy(np.ascontiguousarray(rows[:, self.XYZ])).to(DEV)
        opa = torch.sigmoid(torch.from_numpy(rows[:, self.OPA]).to(DEV))
        # depth of the whole scene from every camera (for visibility)
        depth, _, _ = self.ras(X_all, torch.nn.functional.normalize(torch.from_numpy(rows[:, self.ROT]).to(DEV), dim=1),
                               torch.exp(torch.from_numpy(rows[:, self.SC]).to(DEV)), opa,
                               torch.zeros(len(rows), 3, device=DEV), self.V, self.K, self.W, self.H,
                               near_plane=0.01, far_plane=1e10, render_mode="ED", rasterize_mode="classic")
        depth = depth[..., 0]  # (C, H, W)
        sel_np = self.inside(rows[:, self.XYZ]) & (torch.sigmoid(torch.from_numpy(rows[:, self.OPA])).numpy() > 0.1)
        sel = torch.from_numpy(np.flatnonzero(sel_np)).to(DEV)
        X = X_all[sel]
        n = len(X)
        A = torch.zeros(n, 3, 3, device=DEV)
        b = torch.zeros(n, 3, device=DEV)
        cnt = torch.zeros(n, device=DEV)
        for c in range(len(self.cams)):
            Xc = X @ self.R[c].T + self.t[c]
            z = Xc[:, 2].clamp(min=1e-4)
            fx, fy, cx, cy = self.K[c, 0, 0], self.K[c, 1, 1], self.K[c, 0, 2], self.K[c, 1, 2]
            u, v = fx * Xc[:, 0] / z + cx, fy * Xc[:, 1] / z + cy
            ui, vi = u.round().long(), v.round().long()
            ok = (Xc[:, 2] > 0.05) & (ui >= 0) & (ui < self.W) & (vi >= 0) & (vi < self.H)
            ui, vi = ui.clamp(0, self.W - 1), vi.clamp(0, self.H - 1)
            d = depth[c, vi, ui]
            ok &= Xc[:, 2] <= d * 1.03 + 0.02  # in front: not hidden behind something else
            fl = flow[c, vi, ui]  # (n, 2) pixel move from k-1 to k
            J = torch.zeros(n, 2, 3, device=DEV)
            J[:, 0, 0], J[:, 0, 2] = fx / z, -fx * Xc[:, 0] / z ** 2
            J[:, 1, 1], J[:, 1, 2] = fy / z, -fy * Xc[:, 1] / z ** 2
            J = J @ self.R[c]  # d(pixel)/d(world point)
            w = ok.float()[:, None, None]
            A += w * (J.transpose(1, 2) @ J)
            b += (w * (J.transpose(1, 2) @ fl[:, :, None]))[:, :, 0]
            cnt += ok.float()
        good = cnt >= self.min_cams
        lam = 1e-3 * A.diagonal(dim1=1, dim2=2).mean(1, keepdim=True)
        dX = torch.zeros(n, 3, device=DEV)
        if good.any():
            dX[good] = torch.linalg.solve(A[good] + lam[good, :, None] * torch.eye(3, device=DEV), b[good])
        # neighbours move together: average the solved moves per 3 cm voxel; unsolved splats take their voxel's move
        vox = torch.floor(X / self.voxel).long()
        key = (vox[:, 0] * 73856093) ^ (vox[:, 1] * 19349663) ^ (vox[:, 2] * 83492791)
        uniq, inv = torch.unique(key, return_inverse=True)
        s = torch.zeros(len(uniq), 3, device=DEV).index_add_(0, inv[good], dX[good])
        m = torch.zeros(len(uniq), device=DEV).index_add_(0, inv[good], torch.ones(int(good.sum()), device=DEV))
        has = m[inv] > 0
        move = torch.where(has[:, None], s[inv] / m[inv].clamp(min=1)[:, None], torch.zeros_like(dX))
        mag = move.norm(dim=1, keepdim=True)
        move = move * (self.max_move / mag.clamp(min=self.max_move))
        out = rows.copy()
        out[sel.cpu().numpy()[:, None], self.XYZ] += move.cpu().numpy()
        big = mag[:, 0] > 0.005
        return out, {"actor": n, "solved": int(good.sum()), "moved": int((has & big).sum()),
                     "median_cm": float(mag[has & big].median() * 100) if bool((has & big).any()) else 0.0}
