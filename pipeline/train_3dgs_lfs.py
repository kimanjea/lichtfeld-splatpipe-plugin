"""Train a solved 3DGS dataset in the open LichtFeld window (watchable), with LichtFeld's standard settings and a set
step count, holding out every 8th picture for scoring, and saving the splat at several points along the way.
The finished splat stays loaded in LichtFeld for the user's clean-up.

usage: python train_3dgs_lfs.py <dataset (images/ + sparse/0)> <out dir> [--steps 100000]
         [--snapshots 25000,50000,75000] [--no-eval]
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lfs_mcp as m  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("out")
ap.add_argument("--steps", type=int, default=100000)
ap.add_argument("--snapshots", default="25000,50000,75000")
ap.add_argument("--no-eval", action="store_true")
a = ap.parse_args()
ds, out = Path(a.dataset).resolve(), Path(a.out).resolve()
out.mkdir(parents=True, exist_ok=True)
snaps = sorted(int(x) for x in a.snapshots.split(",") if x)
T0 = time.time()


def say(s):
    print(f"[3dgs] {s} ({(time.time() - T0) / 60:.1f} min)", flush=True)


def export(path):
    m.tool("scene_export_ply", path=str(path))
    for _ in range(600):
        if path.exists() and path.stat().st_size > 0:
            sz = path.stat().st_size
            time.sleep(2)
            if path.stat().st_size == sz:
                return True
        time.sleep(1)
    return False


m.init()
if m.tool("project_get_info").get("dirty"):
    raise SystemExit("[3dgs] the LichtFeld window has unsaved changes; save or close them first (nothing was discarded)")
total = sum(1 for _ in (ds / "images").rglob("*.jpg"))
m.tool("training_params_set", values={"enable_eval": not a.no_eval})
for attempt in range(30):
    try:
        m.tool("scene_load_dataset", path=str(ds), images_folder="images", output_path=str(out / "train"),
               strategy="mrnf")
        break
    except RuntimeError as e:
        if "reset the project" not in str(e) or attempt == 29:
            raise
        time.sleep(10)
m.tool("runtime_job_wait", job_id="import.dataset", until="inactive", timeout_ms=1800000)
loaded = len(m.tool("camera_list")["cameras"])
say(f"LichtFeld loaded {loaded} of {total} pictures" + ("" if a.no_eval else " (every 8th held out for scoring)"))
m.tool("editor_run", code=f"import lichtfeld as lf\nlf.optimization_params().set_scaled_iterations({a.steps})",
       wait_for_completion=True, timeout_ms=60000)
m.tool("training_params_set", values={"enable_eval": not a.no_eval})
m.tool("training_start")
say(f"training started: {a.steps:,} steps; watch it in the LichtFeld window")
last, saved = -1, []
while True:
    s = m.tool("training_get_state")
    it = s.get("iteration", 0)
    if it // 5000 != last // 5000:
        say(f"step {it:,}/{s.get('max_iterations'):,} splats {s.get('num_gaussians') or 0:,}")
        last = it
    for k in snaps:
        if it >= k and k not in saved:
            p = out / f"living_{k // 1000}k.ply"
            try:
                ok = export(p)
                say(f"saved the splat at step {it:,}: {p.name}" if ok else f"could not save the step-{k} splat")
            except RuntimeError as e:
                say(f"could not save the step-{k} splat while training ({str(e)[:120]})")
            saved.append(k)
    if not (s.get("is_running") or s.get("is_paused")) and it > 0:
        break
    time.sleep(5)
final = out / f"living_{a.steps // 1000}k.ply"
export(final)
scores = {}
for f in (out / "train").rglob("metrics.csv"):
    with open(f, newline="") as fh:
        for row in csv.DictReader(fh):
            scores[row.get("iteration") or row.get("step") or str(len(scores))] = row
(out / "result.json").write_text(json.dumps({"dataset": str(ds), "steps": a.steps, "pictures": loaded,
                                             "minutes": round((time.time() - T0) / 60, 1), "final": str(final),
                                             "snapshots": [str(out / f"living_{k // 1000}k.ply") for k in saved],
                                             "held_out_scores": scores}, indent=1))
say(f"DONE: {final}; held-out scores: " + "; ".join(f"step {k}: PSNR {v.get('psnr', v.get('PSNR', '?'))}"
                                                     for k, v in scores.items()))
print(f"PLY {final}")
