"""SplatPipe's gsplat moment trainer (NVIDIA): trains every moment of a 4D sequence in one process.

Run by "4D · Train Splat Sequence" when moment_trainer = gsplat. The base splat is still made by Brush; this trains
the moments that follow it, with controls Brush doesn't have:
  - freeze_still: only the moving splats are trained; every other splat stays exactly as the base.
  - rigidity: neighbouring moving splats keep their distances (local rigidity, as in Dynamic 3D Gaussians), so the
    subject moves as a body instead of splats flying off into needles.
  - colour_phase "motion first": each moment first fits movement only (position, rotation), then frees colour and
    opacity for the last part (in the spirit of MGStream).
  - chaining: each moment starts from the previous one (moving splats carry over, still splats from the base), with
    the same safety rail as the Brush path.

python gsplat_moments.py <config.json>      (the node writes the config; see SplatTrainSequence._gsplat_moments)
Prints "[gsplat] moment k/N ..." lines (the node turns them into progress) and writes <out>/frame_<k:05d>.ply.
"""
import importlib.util
import json
import math
import re
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def load_gsplat():
    """Import gsplat using its already-compiled CUDA module, so no compiler is needed at training time."""
    from torch.utils.cpp_extension import _get_build_directory
    pyd = Path(_get_build_directory("gsplat_cuda", False))
    lib = next(iter(sorted(pyd.glob("gsplat_cuda*.pyd")) + sorted(pyd.glob("gsplat_cuda*.so"))), None)
    if lib:
        spec = importlib.util.spec_from_file_location("gsplat_cuda", lib)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules["gsplat.csrc"] = mod
    elif os.name == "nt":
        _msvc_safe_gsplat_build()
    from gsplat import rasterization
    return rasterization


def _msvc_safe_gsplat_build():
    """gsplat compiles its CUDA module on first import with GCC options (-Wno-attributes) that MSVC's cl.exe rejects
    ('D8021 invalid numeric argument'). Drop them: gsplat's build calls torch's _jit_compile, which it imports from
    torch when it loads, so wrap it before gsplat is imported. The plugin's job environment supplies the compiler."""
    import torch.utils.cpp_extension as ce
    if getattr(ce._jit_compile, "_splatpipe", False):
        return
    orig = ce._jit_compile

    def _jit_compile(name, sources, extra_cflags, *a, **k):
        extra_cflags = [f for f in (extra_cflags or []) if f != "-Wno-attributes"]
        return orig(name, sources, extra_cflags, *a, **k)

    _jit_compile._splatpipe = True
    ce._jit_compile = _jit_compile


def read_ply(path):
    raw = Path(path).read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    head = raw[:end].decode("ascii")
    props = [l.split()[2] for l in head.splitlines() if l.startswith("property")]
    n = int(re.search(r"element vertex (\d+)", head).group(1))
    return props, np.frombuffer(raw[end:end + n * 4 * len(props)], dtype="<f4").reshape(n, len(props)).copy()


def write_ply(path, props, rows):
    head = ("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(rows)
            + "".join(f"property float {p}\n" for p in props) + "end_header\n")
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_bytes(head.encode("ascii") + np.ascontiguousarray(rows, dtype="<f4").tobytes())
    tmp.replace(path)


def gauss_window(size=11, sigma=1.5, device="cuda"):
    x = torch.arange(size, device=device, dtype=torch.float32) - size // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    return (g[:, None] * g[None, :]).expand(3, 1, size, size).contiguous()


def ssim(a, b, win):
    """a, b: [1, 3, H, W] in 0..1"""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_a = F.conv2d(a, win, padding=5, groups=3); mu_b = F.conv2d(b, win, padding=5, groups=3)
    s_aa = F.conv2d(a * a, win, padding=5, groups=3) - mu_a ** 2
    s_bb = F.conv2d(b * b, win, padding=5, groups=3) - mu_b ** 2
    s_ab = F.conv2d(a * b, win, padding=5, groups=3) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (s_aa + s_bb + c2))
    return m.mean()


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text())
    dev = "cuda"
    torch.manual_seed(0)
    rasterization = load_gsplat()
    props, base_rows = read_ply(cfg["base_ply"])
    ix = {p: i for i, p in enumerate(props)}
    n = len(base_rows)
    moving = np.load(cfg["moving"]).astype(bool)
    assert len(moving) == n, "moving mask does not match the base"
    rest = sorted((p for p in props if p.startswith("f_rest_")), key=lambda p: int(p.split("_")[-1]))
    k_rest = len(rest) // 3
    sh_degree = int(round(math.sqrt(k_rest + 1))) - 1
    cols = {"means": [ix[c] for c in ("x", "y", "z")], "quats": [ix[f"rot_{i}"] for i in range(4)],
            "scales": [ix[f"scale_{i}"] for i in range(3)], "opac": [ix["opacity"]],
            "sh0": [ix[f"f_dc_{i}"] for i in range(3)], "shN": [ix[p] for p in rest]}

    def to_tensors(rows):
        t = {k: torch.tensor(rows[:, c], device=dev, dtype=torch.float32) for k, c in cols.items()}
        t["opac"] = t["opac"][:, 0]
        t["sh0"] = t["sh0"][:, None, :]                                      # [N, 1, 3]
        t["shN"] = t["shN"].reshape(n, 3, k_rest).transpose(1, 2).contiguous()  # PLY is channel-major -> [N, K, 3]
        return t

    def to_rows(t, rows_like):
        rows = rows_like.copy()
        rows[:, cols["means"]] = t["means"].detach().cpu().numpy()
        rows[:, cols["quats"]] = t["quats"].detach().cpu().numpy()
        rows[:, cols["scales"]] = t["scales"].detach().cpu().numpy()
        rows[:, cols["opac"][0]] = t["opac"].detach().cpu().numpy()
        rows[:, cols["sh0"]] = t["sh0"].detach()[:, 0, :].cpu().numpy()
        rows[:, cols["shN"]] = t["shN"].detach().transpose(1, 2).reshape(n, -1).cpu().numpy()
        return rows

    # cameras and pictures
    cams = cfg["cams"]
    from PIL import Image
    win = gauss_window(device=dev)
    viewmats = torch.tensor([c["viewmat"] for c in cams], device=dev, dtype=torch.float32)
    Ks = torch.tensor([c["K"] for c in cams], device=dev, dtype=torch.float32)
    W, H = cams[0]["width"], cams[0]["height"]

    def pictures(k):
        out = []
        for c in cams:
            im = Image.open(c["frames"].format(k=k)).convert("RGB")
            if im.size != (W, H):
                im = im.resize((W, H), Image.LANCZOS)
            out.append(torch.tensor(np.asarray(im), device=dev, dtype=torch.float32) / 255.0)
        return out

    base = to_tensors(base_rows)
    mv = torch.tensor(np.flatnonzero(moving if cfg.get("freeze_still", True) else np.ones(n, bool)), device=dev)
    xyz0 = base_rows[:, cols["means"]]
    scene = float(np.linalg.norm(np.percentile(xyz0, 95, 0) - np.percentile(xyz0, 5, 0)))
    reach = 0.25 * scene
    lr = cfg["lr"]
    groups_motion = ("means", "quats")
    groups_all = ("means", "quats", "scales", "opac", "sh0", "shN")
    lr_of = {"means": lr["means"] * scene * 0.5, "quats": lr["quats"], "scales": lr["scales"], "opac": lr["opac"],
             "sh0": lr["sh0"], "shN": lr["sh0"] / lr.get("sh_scale", 20.0)}
    rigidity = float(cfg.get("rigidity", 0.0))
    two_phase = cfg.get("colour_phase", "together").startswith("motion")
    ssim_w = float(cfg.get("ssim_weight", 0.2))
    steps = cfg["steps"]
    out = Path(cfg["out"]); out.mkdir(parents=True, exist_ok=True)
    chain = cfg.get("chain", True)
    base_mv = {k: v[mv].clone() for k, v in base.items()}
    prev = {k: v.clone() for k, v in base_mv.items()}
    rail_total, t_all = 0, time.time()
    log_scale_cap = base_mv["scales"] + math.log(2.0)

    for k, n_steps in enumerate(steps):
        t0 = time.time()
        imgs = pictures(k)
        start = prev if (chain and k > 0) else base_mv
        p = {g: torch.nn.Parameter(start[g].clone()) for g in groups_all}
        opt = {g: torch.optim.Adam([p[g]], lr=lr_of[g], eps=1e-15) for g in groups_all}
        nbr = None
        if rigidity > 0 and len(mv) > 8:
            from scipy.spatial import cKDTree
            x0 = start["means"].detach().cpu().numpy()
            d, j = cKDTree(x0).query(x0, k=9)
            nbr = torch.tensor(j[:, 1:], device=dev, dtype=torch.long)
            d0 = torch.tensor(d[:, 1:], device=dev, dtype=torch.float32).clamp_min(1e-6)
        order = []
        loss_v = 0.0
        for s in range(n_steps):
            if not order:
                order = list(torch.randperm(len(cams)).tolist())
            ci = order.pop()
            active = groups_motion if (two_phase and s < 0.6 * n_steps) else groups_all
            full = {g: base[g].clone() for g in groups_all}
            for g in groups_all:
                full[g][mv] = p[g] if g in active else p[g].detach()
            colors = torch.cat([full["sh0"], full["shN"]], 1)
            img, _, _ = rasterization(full["means"], full["quats"], torch.exp(full["scales"]), torch.sigmoid(full["opac"]),
                                      colors, viewmats[ci:ci + 1], Ks[ci:ci + 1], W, H, sh_degree=sh_degree,
                                      near_plane=0.01, far_plane=1e10, rasterize_mode="classic")
            pred = img[0].clamp(0, 1)
            gt = imgs[ci]
            l1 = (pred - gt).abs().mean()
            loss = (1 - ssim_w) * l1 + ssim_w * (1 - ssim(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None], win))
            if nbr is not None:
                dn = (p["means"][:, None, :] - p["means"][nbr]).norm(dim=-1)
                loss = loss + rigidity * ((dn - d0).abs() / d0).mean()
            for g in active:
                opt[g].zero_grad(set_to_none=True)
            loss.backward()
            for g in active:
                opt[g].step()
            loss_v = float(loss)
        # safety rail, as in the Brush path: at most 2x the base size, at most a quarter of the scene from the base
        with torch.no_grad():
            big = (p["scales"] > log_scale_cap).any(1)
            p["scales"].copy_(torch.minimum(p["scales"], log_scale_cap))
            d = p["means"] - base_mv["means"]
            dist = d.norm(dim=1)
            far = dist > reach
            p["means"][far] = base_mv["means"][far] + d[far] * (reach / dist[far])[:, None]
            hit = int((big | far).sum())
        rail_total += hit
        prev = {g: p[g].detach().clone() for g in groups_all}
        full = {g: base[g].clone() for g in groups_all}
        for g in groups_all:
            full[g][mv] = prev[g]
        write_ply(out / f"frame_{k:05d}.ply", props, to_rows(full, base_rows))
        print(f"[gsplat] moment {k + 1}/{len(steps)} steps {n_steps} loss {loss_v:.4f} rail {hit} "
              f"{time.time() - t0:.1f}s", flush=True)
    print(f"[gsplat] done: {len(steps)} moments in {(time.time() - t_all) / 60:.1f} min, "
          f"{len(mv):,} trained splats, safety rail {rail_total} corrections", flush=True)
    (out / "gsplat_result.json").write_text(json.dumps({"rail": rail_total, "trained_splats": int(len(mv)),
                                                        "minutes": round((time.time() - t_all) / 60, 2)}))


if __name__ == "__main__":
    main()
