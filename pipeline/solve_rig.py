"""Camera solve for a multi-lens phone video (e.g. iPhone wide + ultra-wide recorded together), using COLMAP's rig
support: the lenses are locked together, so every frame pair is placed as one unit.

  <dataset>/images/<lens>/NNNNN.jpg      same file name = same moment, one folder per lens (first = reference)

1. SIFT (GPU) on every picture, one OPENCV lens model per folder (SplatPipe's standard lens model)
2. lens offset: a short stretch (--seed-frames) is matched and solved without the rig; rig_configurator measures
   where each lens sits relative to the reference lens
3. sequential matching over the whole walk with the rig set (consecutive frames match across both lenses)
4. global mapper; SplatPipe's solve check; if it fails, the incremental mapper (looser thresholds) and check again
5. undistort to PINHOLE pictures: <dataset>/solved/{images,sparse/0} (what LichtFeld trains on)

usage: python solve_rig.py <dataset> [--lenses wide,ultra] [--seed-frames 150] [--overlap 30] [--min-placed 0.9]
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
__import__("sys").path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import _paths  # noqa: E402,F401  (tool paths, vendored helpers on sys.path)
from colmap_bin import read_images  # noqa: E402

__import__("sys").path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import _paths  # noqa: E402,F401  (tool paths, vendored helpers on sys.path)
COLMAP = _paths.COLMAP
ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("--lenses", default="wide,ultra")
ap.add_argument("--seed-frames", type=int, default=150)
ap.add_argument("--seed-window", type=int, default=10)
ap.add_argument("--overlap", type=int, default=30)
ap.add_argument("--min-placed", type=float, default=0.9)
ap.add_argument("--fresh", action="store_true", help="start over (otherwise finished steps are kept)")
ap.add_argument("--from-model", default="", help="check and undistort this finished COLMAP model folder (e.g. a hierarchical_mapper result) instead of solving")
a = ap.parse_args()
ds = Path(a.dataset)
lenses = a.lenses.split(",")
images = ds / "images"
work = ds / "colmap_rig"
if a.fresh:
    shutil.rmtree(work, ignore_errors=True)
work.mkdir(exist_ok=True)
db = work / "database.db"
T0 = time.time()
names = sorted(p.name for p in (images / lenses[0]).glob("*.jpg"))
for lens in lenses[1:]:
    other = {p.name for p in (images / lens).glob("*.jpg")}
    if other != set(names):
        raise SystemExit(f"[solve] {lens}/ doesn't have the same frame names as {lenses[0]}/")
total = len(names) * len(lenses)


def say(s):
    print(f"[solve] {s} ({(time.time() - T0) / 60:.1f} min)", flush=True)


def run(cmd, log):
    with open(work / f"{log}.log", "w") as f:
        r = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        tail = (work / f"{log}.log").read_text(errors="replace").splitlines()[-15:]
        raise SystemExit(f"[solve] COLMAP {cmd[1]} failed:\n" + "\n".join(tail))


def done(step):
    return (work / f"{step}.done").exists()


def mark(step):
    (work / f"{step}.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


def models(root):
    out = []
    for d in sorted(Path(root).glob("*")):
        if (d / "images.bin").exists():
            out.append((len(read_images(d / "images.bin")), d))
    return sorted(out, reverse=True)


say(f"{len(names)} moments x {len(lenses)} lenses = {total} pictures")
if not done("extract"):
    run([COLMAP, "feature_extractor", "--database_path", db, "--image_path", images,
         "--ImageReader.single_camera_per_folder", 1, "--ImageReader.camera_model", "OPENCV",
         "--FeatureExtraction.use_gpu", 1], "extract")
    mark("extract")
say("features extracted")

seed = work / "seed"
if not done("rig"):
    sub = names[:a.seed_frames]
    pics = [f"{lens}/{n}" for n in sub for lens in lenses]
    (work / "seed_images.txt").write_text("\n".join(pics) + "\n")
    pairs = set()
    for i, n in enumerate(sub):
        for j in range(i, min(len(sub), i + a.seed_window + 1)):
            for l1 in lenses:
                for l2 in lenses:
                    p, q = f"{l1}/{n}", f"{l2}/{sub[j]}"
                    if p != q:
                        pairs.add(tuple(sorted((p, q))))
    (work / "seed_pairs.txt").write_text("".join(f"{p} {q}\n" for p, q in sorted(pairs)))
    run([COLMAP, "matches_importer", "--database_path", db, "--match_list_path", work / "seed_pairs.txt",
         "--match_type", "pairs", "--FeatureMatching.use_gpu", 1], "seed_match")
    shutil.rmtree(seed, ignore_errors=True)
    seed.mkdir()
    run([COLMAP, "mapper", "--database_path", db, "--image_path", images, "--output_path", seed,
         "--Mapper.image_list_path", work / "seed_images.txt"], "seed_map")
    got = models(seed)
    if not got:
        raise SystemExit("[solve] the seed stretch couldn't be solved; try a different --seed-frames")
    n_seed, best = got[0]
    placed = {r["name"] for r in read_images(best / "images.bin")}
    both = [n for n in sub if all(f"{lens}/{n}" in placed for lens in lenses)]
    say(f"seed stretch: {n_seed}/{len(pics)} pictures placed, {len(both)} moments with every lens")
    if len(both) < 5:
        raise SystemExit("[solve] too few moments with every lens placed to measure the lens offset")
    rig = [{"cameras": [dict({"image_prefix": f"{lens}/"}, **({"ref_sensor": True} if k == 0 else {}))
                        for k, lens in enumerate(lenses)]}]
    (work / "rig_config.json").write_text(json.dumps(rig, indent=1))
    shutil.rmtree(work / "seed_rig", ignore_errors=True)
    (work / "seed_rig").mkdir()                        # COLMAP exits with an error if the output folder is missing
    run([COLMAP, "rig_configurator", "--database_path", db, "--rig_config_path", work / "rig_config.json",
         "--input_path", best, "--output_path", work / "seed_rig"], "rig")
    mark("rig")
say("lenses locked together as a rig (offset measured on the seed stretch)")

if not done("match"):
    run([COLMAP, "sequential_matcher", "--database_path", db, "--SequentialMatching.overlap", a.overlap,
         "--FeatureMatching.use_gpu", 1], "match")
    mark("match")
say(f"sequential matching done (overlap {a.overlap} moments)")


def _solve_check():
    """SplatPipe's solve checker (a package module in ComfyUI-SplatPipe; loaded by path)."""
    import importlib.util
    import types
    import os
    root = Path(os.environ.get("SPLATPIPE_SOLVE_CHECK", ""))
    if not (root / "solve_check.py").exists():
        return None
    if "sp_pkg" not in sys.modules:
        pkg = types.ModuleType("sp_pkg")
        pkg.__path__ = [str(root)]
        sys.modules["sp_pkg"] = pkg
    for name in ("colmap_io", "solve_check"):
        if f"sp_pkg.{name}" not in sys.modules:
            spec = importlib.util.spec_from_file_location(f"sp_pkg.{name}", root / f"{name}.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[f"sp_pkg.{name}"] = mod
            spec.loader.exec_module(mod)
    return sys.modules["sp_pkg.solve_check"]


def path_breaks(model):
    """Teleports / impossible turns along the reference lens's path (a solve can place everything and still glue
    stretches of the walk together wrongly: Truck, GLOMAP, 2026-11-16)."""
    sc = _solve_check()
    if sc is None:                       # path check not installed: nothing flagged
        return []
    orig = sc.read_images_raw
    sc.read_images_raw = lambda d: {k: v for k, v in orig(d).items() if k.startswith(lenses[0] + "/")}
    try:
        jumps, _ = sc.path_jumps(Path(model), images)
    finally:
        sc.read_images_raw = orig
    return jumps


def report(root, label):
    got = models(root)
    if not got:
        say(f"{label}: nothing placed")
        return None, 0, []
    n, best = got[0]
    jumps = path_breaks(best)
    say(f"{label}: {n}/{total} pictures placed ({n / total:.0%}) in the biggest piece; {len(got)} piece(s): "
        + ", ".join(str(x[0]) for x in got[:8]) + f"; path breaks: {len(jumps)}"
        + "".join(f"\n    moment {j['from']} -> {j['to']}: {j['kind']} ({j['x_local']}x the local step, "
                  f"{j['deg_per_frame']} deg)" for j in jumps[:8]))
    return best, n, jumps


best, n = None, 0
if a.from_model:
    best, n, jumps = report(Path(a.from_model), "given model")
elif not done("global"):
    out = work / "sparse_global"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    run([COLMAP, "global_mapper", "--database_path", db, "--image_path", images, "--output_path", out], "global")
    mark("global")
if not a.from_model:
    best, n, jumps = report(work / "sparse_global", "global mapper")
if not a.from_model and (n < a.min_placed * total or jumps):
    if not done("incremental"):
        out = work / "sparse_incremental"
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir()
        run([COLMAP, "mapper", "--database_path", db, "--image_path", images, "--output_path", out,
             "--Mapper.abs_pose_min_num_inliers", 15, "--Mapper.abs_pose_min_inlier_ratio", 0.15,
             "--Mapper.init_min_num_inliers", 50], "incremental")
        mark("incremental")
    best2, n2, jumps2 = report(work / "sparse_incremental", "incremental mapper")
    ok1, ok2 = n >= a.min_placed * total, n2 >= a.min_placed * total
    if (ok2 and (len(jumps2) < len(jumps) or not ok1)) or (not ok1 and n2 > n):
        best, n, jumps = best2, n2, jumps2
    say(f"using the {'incremental' if best == best2 else 'global'} solve")
if jumps:
    raise SystemExit(f"[solve] STOPPED: the best solve still has {len(jumps)} path break(s) (stretches of the walk "
                     "glued together wrongly); nothing was trained. See the moments listed above.")
if n < a.min_placed * total:
    raise SystemExit(f"[solve] STOPPED: only {n}/{total} pictures placed ({n / total:.0%}; need {a.min_placed:.0%}). "
                     "Nothing was trained.")

solved = ds / "solved"
shutil.rmtree(solved, ignore_errors=True)
run([COLMAP, "image_undistorter", "--image_path", images, "--input_path", best, "--output_path", solved,
     "--output_type", "COLMAP"], "undistort")
sp = solved / "sparse"
if (sp / "cameras.bin").exists():                       # LichtFeld wants sparse/0
    (sp / "0").mkdir(exist_ok=True)
    for f in list(sp.glob("*.bin")):
        f.replace(sp / "0" / f.name)
(ds / "solve.json").write_text(json.dumps({"placed": n, "total": total, "share": round(n / total, 4),
                                           "model": str(best), "dataset": str(solved),
                                           "minutes": round((time.time() - T0) / 60, 1)}, indent=1))
say(f"DONE: {n}/{total} pictures placed; training dataset {solved}")
print(f"DATASET {solved}")
