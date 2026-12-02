"""SplatPipe app <-> LichtFeld: the 3D route.

The SplatPipe app (ComfyUI) pulls sharp frames from a video and solves the cameras with COLMAP. LichtFeld trains,
edits and renders. This module joins the two:

- a handshake file each side writes in the shared SplatPipe folder (%LOCALAPPDATA%\\SplatPipe on Windows):
  lichtfeld.json (written here: this LichtFeld's program and MCP address) and comfyui.json (written by the SplatPipe
  nodes: where their results go), so each side finds the other on any computer;
- solved_scenes(): the SplatPipe jobs whose camera solve is done, newest first;
- train_3d(): a job that opens one in this window, trains it (or waits for Start Training) and mirrors the progress
  into <job>/lichtfeld/status.json + preview.png, which the SplatPipe app and review page show live; the finished
  splat goes back into the job (pipeline/lichtfeld_3dgs.py);
- render_pan(): a pan video of a finished splat or 4D run, starting from the current view.
"""
import json
import os
import struct
import sys
import threading
import time
from pathlib import Path

from . import core

LIVE = ("queued", "opening", "waiting", "training", "paused", "saving")
STALE_AFTER = 45            # seconds without a status update before a "live" link counts as interrupted


def shared_dir() -> Path:
    """The folder the SplatPipe app keeps its settings in; both sides leave their handshake files there."""
    if os.name == "nt":
        d = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "SplatPipe"
    elif sys.platform == "darwin":
        d = Path.home() / "Library" / "Application Support" / "SplatPipe"
    else:
        d = Path.home() / ".splatpipe"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _read_json(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_beacon():
    """Tell the SplatPipe app and nodes where this LichtFeld is and how to reach it (its MCP server)."""
    try:
        info = {"exe": os.environ.get("SPLATPIPE_LICHTFELD", ""),
                "mcp_url": os.environ.get("SPLATPIPE_MCP_URL", "http://127.0.0.1:45677/mcp"),
                "pid": os.getpid(), "plugin": str(core.HERE), "updated": time.time()}
        p = shared_dir() / "lichtfeld.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(info, indent=1), encoding="utf-8")
        os.replace(tmp, p)
    except OSError:
        pass                                   # never stop the plugin from loading over a handshake file


def results_dir():
    """The SplatPipe app's results folder: the setting, else what the SplatPipe app reported (comfyui.json, kept
    under that name for older installs), else the app's own setting and install folder (<root>/Results), else an
    earlier ComfyUI's output/splatpipe."""
    s = core.settings().get("splatpipe_results", "")
    cands = [s] if s else []
    comfy = _read_json(shared_dir() / "comfyui.json") or {}
    if comfy.get("output"):
        cands.append(comfy["output"])
    app = _read_json(shared_dir() / "settings.json") or {}
    if app.get("output"):
        cands.append(app["output"])
    roots = [app.get("comfy_dir")] if app.get("comfy_dir") else []
    if os.name == "nt":
        root = Path(app.get("root") or "C:/SplatPipe")
        cands.append(root / "Results")
        roots += [root / "ComfyUI_windows_portable", "C:/ComfyUI_windows_portable",
                  Path.home() / "ComfyUI_windows_portable", Path.home() / "Downloads" / "ComfyUI_windows_portable"]
        cands += [Path(r) / "ComfyUI" / "output" / "splatpipe" for r in roots]
    else:
        root = Path(app.get("root") or Path.home() / "SplatPipe")
        cands.append(root / "Results")
        roots += [root / "ComfyUI", Path.home() / "ComfyUI"]
        cands += [Path(r) / "output" / "splatpipe" for r in roots]
    for c in cands:
        if c and Path(c).is_dir():
            return Path(c)
    return None


def _placed(model: Path):
    """How many pictures COLMAP placed: the count at the start of images.bin (no need to read the rest)."""
    try:
        with open(model / "images.bin", "rb") as f:
            return struct.unpack("<Q", f.read(8))[0]
    except (OSError, struct.error):
        return None


def link_dir(dataset) -> Path:
    """Where a dataset's LichtFeld training mirrors its progress: <SplatPipe job>/lichtfeld, or for a dataset that
    isn't a SplatPipe job, <runs>/<name>_lichtfeld."""
    ds = Path(dataset)
    if ds.name == "dataset" and ((ds.parent / "frames.json").exists() or (ds.parent / "poses.json").exists()):
        return ds.parent / "lichtfeld"
    return Path(core.settings()["runs"]) / f"{ds.name}_lichtfeld"


def job_for(dataset):
    """The 3DGS job for this dataset that is queued or running, if any."""
    ds = str(Path(dataset).resolve())
    return next((j for j in core.JOBS if getattr(j, "dataset", None) == ds and j.state in ("queued", "running")),
                None)


def link_status(dataset):
    """The live status the training writes (status.json), with 'interrupted' when it stopped updating."""
    st = _read_json(link_dir(dataset) / "status.json")
    if not st:
        return None
    if st.get("state") in LIVE and st.get("state") != "queued" and not job_for(dataset) \
            and time.time() - float(st.get("updated") or 0) > STALE_AFTER:
        st["state"], st["message"] = "interrupted", "Training stopped reporting (LichtFeld closed or the job ended)"
    return st


def solved_scenes(limit=30):
    """SplatPipe jobs with a finished camera solve (dataset/images + dataset/sparse/0), newest first."""
    root = results_dir()
    if not root:
        return []
    out = []
    for j in root.iterdir():
        model = j / "dataset" / "sparse" / "0"
        if j.name.startswith("_") or not (model / "images.bin").exists() or not (j / "dataset" / "images").is_dir():
            continue
        frames = sum(1 for p in (j / "images").glob("*.jpg")) if (j / "images").is_dir() else None
        st = link_status(j / "dataset")
        out.append({"name": j.name, "dataset": str(j / "dataset"), "placed": _placed(model), "frames": frames,
                    "solved": (model / "images.bin").stat().st_mtime, "status": st})
    out.sort(key=lambda x: -max(x["solved"], (x["status"] or {}).get("updated") or 0))
    return out[:limit]


def train_3d(dataset, start=True, steps=30000, snapshots="auto", hold_out=True, strategy="mrnf"):
    """Open a solved dataset in this window and train it (start=True), or open it and wait for Start Training.
    Progress is mirrored to <job>/lichtfeld for the SplatPipe app; the finished splat goes back into the job."""
    ds = Path(dataset).resolve()
    if not ds.is_dir():
        return {"success": False, "error": f"{ds} not found"}
    if not (ds / "sparse" / "0").is_dir():
        if (ds / "dataset" / "sparse" / "0").is_dir():          # given the job folder instead of its dataset
            ds = ds / "dataset"
        else:
            return {"success": False, "error": f"{ds} has no camera solve (sparse/0). Solve it in the SplatPipe app "
                                               "first."}
    running = job_for(ds)
    if running:
        return {"success": True, "job": running.id, "already": True, "link": running.link,
                "message": f"{running.title} is already {running.state}"}
    py, err = core._python_or_error()
    if err:
        return err
    link = link_dir(ds)
    link.mkdir(parents=True, exist_ok=True)
    name = ds.parent.name if ds.name == "dataset" else ds.name
    try:                                       # the app shows "waiting for the GPU" until the job starts
        (link / "status.json").write_text(json.dumps(
            {"state": "queued", "job": name, "dataset": str(ds), "link": str(link), "updated": time.time(),
             "started": time.time(), "step": 0, "max_steps": int(steps), "mode": "train" if start else "open",
             "message": "Waiting for the GPU (another SplatPipe job is running)" if core.GPU_LOCK.locked()
             else "Opening in LichtFeld"}, indent=1), encoding="utf-8")
    except OSError as e:
        return {"success": False, "error": f"cannot write to {link}: {e}"}
    cmd = [py, Path(core.settings()["pipeline"]) / "lichtfeld_3dgs.py", ds, link, "--steps", int(steps),
           "--snapshots", str(snapshots or "auto"), "--strategy", strategy, "--name", name]
    if start:
        cmd.append("--start")
    if not hold_out:
        cmd.append("--no-eval")
    job = core.Job(f"3DGS {name}", [("LichtFeld 3DGS", cmd)], link / "link.log")
    job.dataset, job.link, job.kind = str(ds), str(link), "3dgs"
    core.JOBS.append(job.start())
    return {"success": True, "job": job.id, "link": str(link), "name": name,
            "next": "training starts in this window" if start else "press Start Training in the Training tab"}


def snapshot_now(dataset):
    """Ask the running 3DGS job to save the splat as it is now (written to <link>/snapshots)."""
    st = link_status(dataset)
    if not st or st.get("state") not in ("training", "paused"):
        return {"success": False, "error": "nothing is training for this scene right now"}
    (link_dir(dataset) / "snapshot.request").write_text(str(time.time()), encoding="utf-8")
    return {"success": True, "message": "the splat is being saved to the snapshots folder"}


# ---------------------------------------------------------------- 4D route: camera videos from SplatPipe, trained here
STAGE_WORDS = {"scene setup": "Setting up the scene: syncing the cameras, frames, camera solve, starting splat",
               "LichtFeld moments": "Training the moments in LichtFeld",
               "spacetime training": "Training the moving splat (spacetime)",
               "score (cam00)": "Scoring the clip"}


def _write_status(link: Path, st: dict):
    st["updated"] = time.time()
    tmp = link / "status.tmp"
    tmp.write_text(json.dumps(st, indent=1), encoding="utf-8")
    os.replace(tmp, link / "status.json")


def _capture_preview(link: Path):
    """The LichtFeld viewport (External training shows the 4D training there) as the SplatPipe app's live picture."""
    import base64
    import urllib.request
    url = os.environ.get("SPLATPIPE_MCP_URL", "http://127.0.0.1:45677/mcp")

    def post(payload):
        req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.loads(r.read() or b"{}")
    try:
        post({"jsonrpc": "2.0", "id": 1, "method": "initialize",
              "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "splatpipe-4d"}}})
        r = post({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                  "params": {"name": "render_capture", "arguments": {"width": 640, "height": 360}}})
        data = ((r.get("result") or {}).get("structuredContent") or {}).get("data")
        if data:
            tmp = link / "preview.tmp"
            tmp.write_bytes(base64.b64decode(data))
            os.replace(tmp, link / "preview.png")
    except Exception:  # noqa: BLE001  (no picture is fine; the status still updates)
        pass


def _mirror_4d(link: Path, st: dict, first):
    """Follow the scene setup job and then the 4D training job, writing <job>/lichtfeld/status.json for the
    SplatPipe app until the last one ends."""
    def run():
        job, last_pic = first, 0.0
        while True:
            if getattr(job, "next_job", None) is not None:
                job = job.next_job                  # setup finished and started the training job: follow that
                continue
            handing_over = job.state == "done" and getattr(job, "then", False)
            if handing_over and str(job.detail).startswith("follow-up failed"):
                st.update(state="failed", message=f"4D training didn't start: {job.detail[17:].strip(': ')}")
                _write_status(link, st)
                return
            if handing_over and time.time() - (job.ended or time.time()) < 120:
                st.update(state="training", message="Scene ready; starting the 4D training")
                _write_status(link, st)
                time.sleep(1)
                continue
            running = job.state in ("queued", "running")
            st.update(job_id=job.id, stage=job.stage, progress=round(job.progress, 4),
                      step=int(job.progress * 1000), max_steps=1000)
            if job.state == "queued":
                st.update(state="queued", message="Waiting for the GPU (another SplatPipe job is running)")
            elif job.state == "running":
                st.update(state="training", message=STAGE_WORDS.get(job.stage, job.stage), detail=job.detail)
                if time.time() - last_pic > 8 and job.stage != "scene setup":
                    last_pic = time.time()
                    _capture_preview(link)
            elif job.state == "done":
                run_dir = getattr(job, "run_dir", "")
                st.update(state="done", step=1000, run=run_dir,
                          message="4D splat trained" if run_dir else "Scene ready (setup only)")
                try:
                    (link / "result.json").write_text(json.dumps(
                        {"kind": "4dgs", "run": run_dir, "scene": st.get("scene"), "finished": time.time(),
                         "sequence": str(Path(run_dir) / "sequence") if run_dir else ""}, indent=1),
                        encoding="utf-8")
                except OSError:
                    pass
            else:                                   # failed / stopped
                st.update(state=job.state, message=job.detail or job.state)
            try:
                _write_status(link, st)
            except OSError:
                pass
            if not running:
                return
            time.sleep(2)
    threading.Thread(target=run, daemon=True).start()


def train_4d_videos(videos, job_dir="", seconds=3.0, start=0.0, fps=30.0, width=1280, sync="auto",
                    recipe_name="v8lean", held_out="", walkaround="", base_steps=7000, train=True):
    """SplatPipe 4D route: a folder of 1-30 synced camera videos -> scene setup (sync, frames, camera solve,
    starting splat) -> 4D training (train=True), all inside a SplatPipe job folder (<job>/scene, <job>/<run>) and
    mirrored to <job>/lichtfeld/status.json so the SplatPipe app shows it live."""
    videos = Path(videos)
    if not videos.is_dir():
        return {"success": False, "error": f"{videos} is not a folder of camera videos"}
    if job_dir:
        job = Path(job_dir)
    else:
        root = results_dir()
        if not root:
            return {"success": False, "error": "SplatPipe's results folder wasn't found; set Settings > SplatPipe "
                                               "results"}
        job = root / f"{videos.name}_4d"
    link = job / "lichtfeld"
    st0 = link_status4d(job)
    if st0 and st0.get("state") in LIVE:
        return {"success": True, "already": True, "job": st0.get("job_id"), "link": str(link),
                "message": f"{job.name} is already {st0.get('state')}"}
    link.mkdir(parents=True, exist_ok=True)
    scene = job / "scene"
    r = core.prepare_4d(str(videos), str(scene), walkaround, float(seconds), float(fps), float(start), int(width),
                        held_out, sync, int(base_steps), "")
    if not r.get("success"):
        return r
    prep = core.find(r["job"])
    name = f"{job.name}_{recipe_name}"
    if train:
        prep.then = True

        def then(j):
            t = core.train_4d(scene, name, float(seconds), recipe_name, runs_dir=str(job))
            nj = core.find(t.get("job", "")) if t.get("success") else None
            if nj is None:
                raise RuntimeError(t.get("error", "4D training didn't start"))
            j.next_job = nj
        prep.on_done = then
    st = {"state": "queued", "kind": "4dgs", "job": job.name, "videos": str(videos), "scene": str(scene),
          "link": str(link), "recipe": recipe_name, "seconds": float(seconds), "started": time.time(),
          "step": 0, "max_steps": 1000, "mode": "train" if train else "setup", "message": "Starting the scene setup"}
    _write_status(link, st)
    _mirror_4d(link, st, prep)
    return {"success": True, "job": prep.id, "link": str(link), "name": job.name, "scene": str(scene),
            "run": str(job / name) if train else "",
            "next": "scene setup, then 4D training; External training shows it live" if train else
            "scene setup only; train it from the 4DGS section"}


def link_status4d(job):
    st = _read_json(Path(job) / "lichtfeld" / "status.json")
    if st and st.get("state") in LIVE and st.get("state") != "queued" \
            and time.time() - float(st.get("updated") or 0) > STALE_AFTER \
            and not any(j.state in ("queued", "running") for j in core.JOBS if j.id == st.get("job_id")):
        st["state"] = "interrupted"
    return st


def stop_link(job):
    """Stop whatever LichtFeld job mirrors to this SplatPipe job (the 4D route's setup or training)."""
    st = _read_json(Path(job) / "lichtfeld" / "status.json") or {}
    j = core.find(st.get("job_id", ""))
    if j is None or j.state not in ("queued", "running"):
        return {"success": False, "error": "nothing is running for this job"}
    j.stop()
    return {"success": True, "message": f"stopping {j.title}"}


def render_pan(source, seconds=8.0, label=""):
    """Pan video of a finished splat (a .ply, a 3DGS link folder or SplatPipe job) or a 4D run (its sequence/),
    starting from the current LichtFeld view. Written next to the source as <name>_pan.mp4."""
    py, err = core._python_or_error()
    if err:
        return err
    src = Path(source)
    if src.is_dir() and (src / "dataset").is_dir() and (src / "lichtfeld").is_dir():
        src = src / "lichtfeld"                                   # a SplatPipe job: its LichtFeld splat
    if src.is_dir() and (src / "sequence").is_dir():
        frames, out = src / "sequence", src / f"{src.name}_pan.mp4"
    elif src.is_dir():
        plys = sorted(src.glob("*_lichtfeld.ply")) or sorted(src.glob("*.ply"))
        if not plys:
            return {"success": False, "error": f"no splat (.ply) or sequence/ in {src}"}
        frames, out = plys[-1], src / f"{plys[-1].stem.replace('_lichtfeld', '')}_pan.mp4"
    elif src.suffix.lower() == ".ply" and src.exists():
        frames, out = src, src.with_name(f"{src.stem}_pan.mp4")
    else:
        return {"success": False, "error": f"{src} is not a splat, a SplatPipe job or a 4D run"}
    cmd = [py, Path(core.settings()["pipeline"]) / "pan_render.py", out, frames, "--from-view",
           "--seconds", f"{float(seconds):g}"]
    if label:
        cmd += ["--label", label]
    job = core.Job(f"pan {out.stem}", [("pan video", cmd)], out.with_suffix(".log"))
    job.output = str(out)
    core.JOBS.append(job.start())
    return {"success": True, "job": job.id, "video": str(out),
            "next": "the pan starts from the current view; the video is written when the job is done"}
