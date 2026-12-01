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
    """The SplatPipe app's results folder (ComfyUI/output/splatpipe): the setting, else what the SplatPipe nodes
    reported, else the usual install places."""
    s = core.settings().get("splatpipe_results", "")
    cands = [s] if s else []
    comfy = _read_json(shared_dir() / "comfyui.json") or {}
    if comfy.get("output"):
        cands.append(comfy["output"])
    app = _read_json(shared_dir() / "settings.json") or {}
    roots = [app.get("comfy_dir")] if app.get("comfy_dir") else []
    if os.name == "nt":
        root = Path(app.get("root") or "C:/SplatPipe")
        roots += [root / "ComfyUI_windows_portable", "C:/ComfyUI_windows_portable",
                  Path.home() / "ComfyUI_windows_portable", Path.home() / "Downloads" / "ComfyUI_windows_portable"]
        cands += [Path(r) / "ComfyUI" / "output" / "splatpipe" for r in roots]
    else:
        root = Path(app.get("root") or Path.home() / "SplatPipe")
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
