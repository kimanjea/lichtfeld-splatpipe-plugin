"""Open a solved 3DGS dataset (images/ + sparse/0, e.g. from the SplatPipe app) in the running LichtFeld window, train
it there (or wait for you to press Start Training), and mirror every step into a link folder so the SplatPipe app and
its review page show the same training live. The finished splat goes back to the SplatPipe job.

usage: python lichtfeld_3dgs.py <dataset> <link dir> [--start] [--steps 30000] [--snapshots auto|none|10000,20000]
         [--no-eval] [--strategy mrnf] [--name NAME]

The link dir is normally <SplatPipe job>/lichtfeld. It gets:
  status.json            state (opening, waiting, training, paused, saving, done, stopped, failed), step, splats, ETA
  preview.png            the LichtFeld viewport, refreshed every few seconds while it trains
  snapshots/*.ply        the splat at the snapshot steps, and whenever snapshot.request appears (Save snapshot)
  <name>_lichtfeld.ply   the finished splat
  train/                 LichtFeld's own training output (checkpoints, metrics.csv)
When the link dir sits in a SplatPipe job, the job also gets <name>.sog and an updated latest.json, so the SplatPipe
app and review page list the LichtFeld splat as the job's result.
"""
import argparse
import base64
import csv
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lfs_mcp as m  # noqa: E402

LIVE_STATES = ("opening", "waiting", "training", "paused", "saving")
PREVIEW_EVERY = 6.0          # seconds between viewport previews
STATUS_EVERY = 2.0           # seconds between status.json writes

ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("link")
ap.add_argument("--start", action="store_true", help="start training right away (else wait for Start Training)")
ap.add_argument("--steps", type=int, default=30000)
ap.add_argument("--snapshots", default="auto", help="auto = at 1/4, 1/2 and 3/4 of the steps; none; or step list")
ap.add_argument("--no-eval", action="store_true")
ap.add_argument("--strategy", default="mrnf")
ap.add_argument("--name", default="")
a = ap.parse_args()

ds, link = Path(a.dataset).resolve(), Path(a.link).resolve()
job = link.parent if link.name == "lichtfeld" and (link.parent / "dataset").is_dir() else None
name = a.name or (job.name if job else ds.name)
link.mkdir(parents=True, exist_ok=True)
(link / "snapshots").mkdir(exist_ok=True)
for stale in ("snapshot.request", "preview.png"):
    (link / stale).unlink(missing_ok=True)
T0 = time.time()
ST = {"state": "opening", "job": name, "dataset": str(ds), "link": str(link), "started": T0, "step": 0,
      "max_steps": a.steps, "splats": 0, "loss": None, "eta_min": None, "message": "", "snapshots": [],
      "final": None, "sog": None, "psnr": None, "pid": os.getpid(), "mode": "train" if a.start else "open"}


def say(s):
    print(f"[3dgs] {s}", flush=True)


def _atomic(path, data: bytes):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    for _ in range(20):                    # a reader (the app, the review page) may hold the file for a moment
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)


_last_status = 0.0


def status(force=False, **kw):
    global _last_status
    ST.update(kw)
    ST["updated"] = time.time()
    ST["minutes"] = round((time.time() - T0) / 60, 1)
    if force or time.time() - _last_status >= STATUS_EVERY:
        _atomic(link / "status.json", json.dumps(ST, indent=1).encode())
        _last_status = time.time()


def fail(msg, code=1):
    say(msg)
    status(True, state="failed", message=msg)
    sys.exit(code)


_last_preview = 0.0


def preview(force=False):
    """The LichtFeld viewport as preview.png: what the SplatPipe app and review page show while it trains."""
    global _last_preview
    if not force and time.time() - _last_preview < PREVIEW_EVERY:
        return
    _last_preview = time.time()
    try:
        r = m.tool("render_capture", width=640, height=360)
        data = r.get("data") if isinstance(r, dict) else None
        if data:
            _atomic(link / "preview.png", base64.b64decode(data))
            ST["preview_at"] = time.time()
    except Exception:  # noqa: BLE001  (a missed preview never stops training)
        pass


def export(path, kind="ply"):
    """Export the trained splat with LichtFeld's own exporter and wait until the file is completely written."""
    path.unlink(missing_ok=True)
    m.tool(f"scene_export_{kind}", path=str(path))
    for _ in range(900):
        if path.exists() and path.stat().st_size > 0:
            size = path.stat().st_size
            time.sleep(2)
            if path.stat().st_size == size:
                return True
        time.sleep(1)
    return False


def snapshot(step, tag=""):
    p = link / "snapshots" / f"{name}_{tag or str(step // 1000) + 'k'}.ply"
    try:
        if export(p):
            ST["snapshots"] = [s for s in ST["snapshots"] if s["file"] != str(p)] + [
                {"step": step, "file": str(p), "at": time.time()}]
            say(f"saved the splat at step {step}: {p.name}")
        else:
            say(f"could not save the step-{step} splat (export timed out)")
    except RuntimeError as e:
        say(f"could not save the step-{step} splat ({str(e)[:160]})")


# ------------------------------------------------------------------ 1. connect and check
model = ds / "sparse" / "0"
if not ((model / "images.bin").exists() or (model / "images.txt").exists()):
    fail(f"{ds} has no camera solve (sparse/0). Solve it in the SplatPipe app first.")
if not (ds / "images").is_dir():
    fail(f"{ds} has no images folder.")
try:
    m.init()
except Exception as e:  # noqa: BLE001
    fail(f"LichtFeld isn't answering at {m.ENDPOINT} ({e}). Start LichtFeld, check the status bar shows MCP Local, "
         "and try again.")
try:
    st0 = m.tool("training_get_state")
    if st0.get("is_running") or st0.get("is_paused"):
        fail("LichtFeld is already training something. Stop it (Training tab > Stop Training), then try again.")
    if m.tool("project_get_info").get("dirty"):
        fail("LichtFeld has unsaved changes. Save them, or use File > New Project, then try again "
             "(nothing was discarded).")
except Exception as e:  # noqa: BLE001
    fail(f"LichtFeld refused the request: {str(e)[:300]}")

# ------------------------------------------------------------------ 2. open the dataset
total = sum(1 for p in (ds / "images").iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
status(True, state="opening", message=f"Loading {total} pictures and their camera positions into LichtFeld")
say(f"opening {ds} in LichtFeld ({total} pictures)")
(link / "train").mkdir(exist_ok=True)
try:
    m.tool("scene_load_dataset", path=str(ds), images_folder="images", output_path=str(link / "train"),
           strategy=a.strategy)
    m.tool("runtime_job_wait", job_id="import.dataset", until="inactive", timeout_ms=1800000)
    loaded = len(m.tool("camera_list").get("cameras", []))
except Exception as e:  # noqa: BLE001
    fail(f"LichtFeld could not open the dataset: {str(e)[:300]}")
if loaded == 0:
    fail("LichtFeld loaded no cameras from this dataset; see LichtFeld's log for the reason.")
try:
    m.tool("editor_run", code=f"import lichtfeld as lf\nlf.optimization_params().set_scaled_iterations({a.steps})",
           wait_for_completion=True, timeout_ms=60000)
    m.tool("training_params_set", values={"enable_eval": not a.no_eval})
except RuntimeError as e:
    say(f"could not set the training options ({str(e)[:200]}); LichtFeld's own settings stay")
say(f"LichtFeld loaded {loaded} of {total} pictures" + ("" if a.no_eval else "; some are held back for scoring"))
ST["pictures"], ST["pictures_total"] = loaded, total
preview(True)

# ------------------------------------------------------------------ 3. start, or wait for Start Training
if a.start:
    try:
        m.tool("training_start")
    except Exception as e:  # noqa: BLE001
        fail(f"LichtFeld would not start training: {str(e)[:300]}")
    say(f"training started: {a.steps} steps; watch it in LichtFeld")
else:
    status(True, state="waiting", message="Open in LichtFeld. Check the Training tab, then press Start Training.")
    say("dataset open; press Start Training in LichtFeld's Training tab (waiting)")
    while True:
        try:
            s = m.tool("training_get_state")
        except Exception as e:  # noqa: BLE001
            fail(f"lost LichtFeld while waiting ({str(e)[:200]})")
        if s.get("is_running"):
            say("training started in LichtFeld")
            break
        preview()
        status()
        time.sleep(1.5)

# ------------------------------------------------------------------ 4. follow it
status(True, state="training", message="Training in LichtFeld")
was_running, last_print, saved = False, -1, set()
rate_t, rate_it = time.time(), 0
snaps = None
while True:
    try:
        s = m.tool("training_get_state")
    except Exception as e:  # noqa: BLE001
        fail(f"lost LichtFeld while training ({str(e)[:200]}); the training may still be running there")
    it, mx = int(s.get("iteration") or 0), int(s.get("max_iterations") or a.steps)
    running, paused = bool(s.get("is_running")), bool(s.get("is_paused"))
    was_running = was_running or running or paused
    if snaps is None and mx:
        snaps = ([] if a.snapshots == "none" else
                 [mx // 4, mx // 2, 3 * mx // 4] if a.snapshots == "auto" else
                 sorted(int(x) for x in a.snapshots.split(",") if x.strip()))
    now = time.time()
    rate = (it - rate_it) / max(1e-6, now - rate_t) if it > rate_it else None
    if now - rate_t > 30:
        rate_t, rate_it = now, it
    eta = round((mx - it) / rate / 60, 1) if rate else ST.get("eta_min")
    status(state="paused" if paused else "training", step=it, max_steps=mx, splats=int(s.get("num_gaussians") or 0),
           loss=s.get("loss"), eta_min=eta, message="Paused in LichtFeld" if paused else "Training in LichtFeld")
    if it // 1000 != last_print // 1000:
        say(f"step {it}/{mx} splats {int(s.get('num_gaussians') or 0)}")
        last_print = it
    if running or paused:
        preview()
    for k in snaps or []:
        if it >= k and k not in saved:
            saved.add(k)
            snapshot(it)
    if (link / "snapshot.request").exists():
        (link / "snapshot.request").unlink(missing_ok=True)
        snapshot(it, f"step{it}")
    if was_running and not running and not paused:
        if it == 0:
            say("training was reset in LichtFeld; nothing to save")
            status(True, state="stopped", message="Training was reset in LichtFeld")
            sys.exit(0)
        break
    time.sleep(1.0)

# ------------------------------------------------------------------ 5. back to SplatPipe
early = it < mx
status(True, state="saving", step=it, message="Saving the trained splat" + (f" (stopped at step {it})" if early else ""))
preview(True)
final = link / f"{name}_lichtfeld.ply"
if not export(final):
    fail("could not save the finished splat; it is still open in LichtFeld (File > Export)")
say(f"saved {final}")
sog = (job or link) / f"{name}.sog"
try:
    if not export(sog, "sog"):
        sog = None
except RuntimeError as e:
    say(f"no SOG web file ({str(e)[:160]})")
    sog = None
scores = {}
for f in (link / "train").rglob("metrics.csv"):
    with open(f, newline="") as fh:
        for row in csv.DictReader(fh):
            scores[row.get("iteration") or row.get("step") or str(len(scores))] = row
psnr = None
if scores:
    lastrow = scores[sorted(scores, key=lambda k: int(k) if str(k).isdigit() else 0)[-1]]
    try:
        psnr = round(float(lastrow.get("psnr") or lastrow.get("PSNR")), 2)
    except (TypeError, ValueError):
        pass
if job:
    latest = {}
    try:
        latest = json.loads((job / "latest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    latest.update({"ply": str(final), "outputs": {"sog": sog.name} if sog else {}, "updated": time.time(),
                   "trainer": "LichtFeld", "steps": it})
    _atomic(job / "latest.json", json.dumps(latest, indent=1).encode())
(link / "result.json").write_text(json.dumps({"dataset": str(ds), "steps": it, "planned_steps": mx,
                                              "pictures": loaded, "minutes": round((time.time() - T0) / 60, 1),
                                              "final": str(final), "sog": str(sog) if sog else None,
                                              "snapshots": ST["snapshots"], "psnr": psnr,
                                              "held_out_scores": scores}, indent=1), encoding="utf-8")
status(True, state="done", step=it, final=str(final), sog=str(sog) if sog else None, psnr=psnr, eta_min=0,
       message=(f"Stopped at step {it} and saved" if early else "Trained in LichtFeld")
       + (f" · {psnr:.1f} dB" if psnr else ""))
say(f"DONE: {final}" + (f"; held-out PSNR {psnr}" if psnr else ""))
