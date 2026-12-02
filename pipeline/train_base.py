"""Starting splat for a 4D scene job, trained in the open LichtFeld window (watchable): the job's solve pictures
(rig.json "solve_images") with its camera model (rig_model), exported to <job>/base/base.ply.
Refuses to touch a LichtFeld window with unsaved changes; afterwards clears its own finished training (no dialog)
so the next stage's live view can connect.

usage: python train_base.py <job folder> [--steps 7000]
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lfs_mcp as m  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("job")
ap.add_argument("--steps", type=int, default=7000)
ap.add_argument("--max-splats", type=int, default=500_000,
                help="cap: every 4D moment trains with as many splats as the starting splat")
a = ap.parse_args()
job = Path(a.job)
rig = json.loads((job / "rig.json").read_text())
solve, rig_model = Path(rig["solve_images"]), Path(rig["model"])
total = sum(1 for _ in solve.rglob("*.jpg"))
# only pictures COLMAP placed can load (images.bin starts with their count); unplaced walkaround frames are fine
with open(rig_model / "images.bin", "rb") as _f:
    placed = int.from_bytes(_f.read(8), "little")
T0 = time.time()


def say(s):
    print(f"[base] {s}", flush=True)


ds = job / "base"
shutil.rmtree(ds, ignore_errors=True)
(ds / "sparse").mkdir(parents=True)
shutil.copytree(solve, ds / "images")
shutil.copytree(rig_model, ds / "sparse" / "0")
m.init()
if m.tool("project_get_info").get("dirty"):
    raise SystemExit("[base] the LichtFeld window has unsaved changes; save or close them first (nothing was discarded)")
say(f"training the starting splat in the LichtFeld window ({a.steps:,} steps on {total} pictures) — watch it there")
for attempt in range(30):
    try:
        m.tool("scene_load_dataset", path=str(ds.resolve()), images_folder="images",
               output_path=str((ds / "train").resolve()), strategy="mrnf")
        break
    except RuntimeError as e:
        if "reset the project" not in str(e) or attempt == 29:
            raise
        time.sleep(10)
m.tool("runtime_job_wait", job_id="import.dataset", until="inactive", timeout_ms=600000)
loaded = len(m.tool("camera_list")["cameras"])
if loaded < placed:
    m.run_python("import lichtfeld as lf\nlf.new_project(discard_changes=True)\nprint('ok')")
    raise SystemExit(f"[base] LichtFeld loaded {loaded} of the {placed} placed cameras (see its log: invalid pose / "
                     f"focal?); stopped")
say(f"LichtFeld loaded {loaded} cameras ({total - placed} unplaced pictures of {total} left out)" if placed < total
    else f"LichtFeld loaded all {loaded} cameras")
m.run_python(f"import lichtfeld as lf\nlf.optimization_params().set_scaled_iterations({a.steps})\nprint('ok')")
m.tool("training_params_set", values={"max_cap": a.max_splats})
m.tool("training_start")
last = -1
while True:
    s = m.tool("training_get_state")
    it = s.get("iteration", 0)
    if it // 1000 != last // 1000:
        say(f"step {it}/{s.get('max_iterations')} splats {s.get('num_gaussians'):,}")
        last = it
    if not (s.get("is_running") or s.get("is_paused")) and it > 0:
        break
    time.sleep(3)
base = ds / "base.ply"
m.tool("scene_export_ply", path=str(base.resolve()))
for _ in range(300):
    if base.exists() and base.stat().st_size > 0:
        sz = base.stat().st_size
        time.sleep(2)
        if base.stat().st_size == sz:
            break
    time.sleep(1)
# LichtFeld shows a "Training Complete" dialog when training ends; close it (OK) so the window is left as it was
for _ in range(15):
    try:
        md = m.tool("ui_modal_get")
    except Exception:  # noqa: BLE001  (older LichtFeld without the modal tools)
        break
    if md.get("open") and md.get("title") == "Training Complete":
        m.tool("ui_modal_press", label="OK")
        break
    time.sleep(1)
m.run_python("import lichtfeld as lf\nlf.new_project(discard_changes=True, stop_training=True)\nprint('ok')")
say(f"DONE in {(time.time() - T0) / 60:.1f} min: {base}")
