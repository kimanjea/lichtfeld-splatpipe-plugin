"""SplatPipe jobs inside LichtFeld: run the pipeline scripts as background processes, follow their progress, and
connect LichtFeld's External training view to their live sessions. Shared by the panel and the MCP capabilities.
"""
import json
import os
import re
import shlex
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

import lichtfeld as lf

HERE = Path(__file__).resolve().parent
SETTINGS = HERE / "settings.json"


def _venv_python():
    """The Python LichtFeld installed this plugin's dependencies into (<plugin>/.venv), if there is one."""
    for c in (HERE / ".venv" / "Scripts" / "python.exe", HERE / ".venv" / "bin" / "python"):
        if c.exists():
            return str(c)
    return ""


DEFAULTS = {
    # Python with torch + gsplat (SplatPipe's trainers): the plugin's own .venv when LichtFeld made one
    "python": _venv_python(),
    "pipeline": str(HERE / "pipeline"),                       # shipped with the plugin
    "runs": str(Path.home() / "SplatPipe" / "runs"),          # where training writes (use a fast drive)
    "ffmpeg": "",                                             # empty: ffmpeg on PATH
    "colmap": "",                                             # empty: colmap on PATH (a CUDA build is fastest)
    "splatpipe_results": "",                                  # empty: found from the SplatPipe app / nodes
}


def settings():
    s = dict(DEFAULTS)
    try:
        s.update({k: v for k, v in json.loads(SETTINGS.read_text(encoding="utf-8")).items() if v not in ("", None)})
    except (OSError, ValueError):
        pass
    return s


def save_settings(**kw):
    cur = {}
    try:
        cur = json.loads(SETTINGS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    cur.update({k: v for k, v in kw.items() if k in DEFAULTS})
    SETTINGS.write_text(json.dumps(cur, indent=1), encoding="utf-8")
    _export_tool_env()
    return settings()


def _host_exe():
    """The program this Python runs inside (LichtFeld-Studio.exe), asked from the OS: an embedded interpreter's
    sys.executable is not guaranteed to be it. The moments stage runs this same build headless."""
    import sys
    try:
        if os.name == "nt":
            import ctypes
            buf = ctypes.create_unicode_buffer(32768)
            if ctypes.windll.kernel32.GetModuleFileNameW(None, buf, len(buf)):
                return Path(buf.value)
        else:
            return Path(os.readlink("/proc/self/exe"))
    except Exception:  # noqa: BLE001
        pass
    return Path(sys.executable)


def _export_tool_env():
    """Tell the pipeline scripts (child processes) where their tools are: the running LichtFeld, its python modules,
    and ffmpeg / COLMAP from the settings (pipeline/_paths.py reads these)."""
    import sys
    import importlib.util
    s = settings()
    exe = _host_exe()
    if exe.name.lower().startswith("lichtfeld"):
        os.environ["SPLATPIPE_LICHTFELD"] = str(exe)
    dirs = []
    for mod in ("lichtfeld", "lichtfeld_sessions"):
        try:                                       # never let this stop the plugin from loading
            spec = importlib.util.find_spec(mod)
        except (ImportError, ValueError):
            spec = None
        if spec and spec.origin and Path(spec.origin).exists():
            d = Path(spec.origin).parent
            dirs.append(str(d.parent if mod == "lichtfeld_sessions" else d))
    if dirs:
        os.environ["SPLATPIPE_LFS_PYTHON"] = os.pathsep.join(dict.fromkeys(dirs))
    try:                                   # the MCP server of THIS LichtFeld (scene setup trains the starting splat in it)
        port = lf.ui.get_mcp_port_override() or int(lf.ui.get_mcp_preferences().get("port", 45677))
        os.environ["SPLATPIPE_MCP_URL"] = f"http://127.0.0.1:{int(port)}/mcp"
    except Exception:  # noqa: BLE001  (older LichtFeld: the pipeline's default port)
        pass
    for key, env in (("ffmpeg", "SPLATPIPE_FFMPEG"), ("colmap", "SPLATPIPE_COLMAP")):
        if s.get(key):
            os.environ[env] = s[key]
        else:
            os.environ.pop(env, None)


_export_tool_env()


def check_setup():
    """What SplatPipe needs and whether it's there: shown in the panel's Settings section."""
    import shutil
    s = settings()
    py = s["python"]
    ok_py = bool(py) and Path(py).exists()
    torch_ok = False
    if ok_py:
        try:
            r = subprocess.run([py, "-c", "import torch, gsplat; print(torch.cuda.is_available())"], capture_output=True,
                               text=True, timeout=120, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            torch_ok = r.returncode == 0 and "True" in r.stdout
        except Exception:  # noqa: BLE001
            pass
    ff = s["ffmpeg"] or shutil.which("ffmpeg") or ""
    cm = s["colmap"] or shutil.which("colmap") or ""
    return {"python": py or "(not set)", "python_ok": ok_py, "torch_gsplat_cuda": torch_ok,
            "ffmpeg": ff or "(not found)", "colmap": cm or "(not found)", "runs": s["runs"],
            "lichtfeld": os.environ.get("SPLATPIPE_LICHTFELD") or "(not found: moments need LichtFeld-Studio)"}


def _failure_reason(lines):
    """The human-readable reason in a failed script's output: SplatPipe's own message (e.g. '[base] the LichtFeld window
    has unsaved changes ...') rather than the Python traceback after it."""
    lines = [str(x).strip() for x in lines if str(x).strip()]
    tb = next((i for i, x in enumerate(lines) if x.startswith("Traceback")), len(lines))
    for x in reversed(lines[:tb]):
        if x.startswith("[") and not x.startswith("[live]"):
            return x
    for x in reversed(lines):
        if not x.startswith(("File ", "Traceback", "^", "~")) and "Error" in x:
            return x
    return lines[-1] if lines else "no output"


# recipes: the spacetime trainer's flags. v7 = the website recipe; v8 = v7 + motion-only warm-up + fast-frame top-up
V7_SHORT = ["--max-splats", "150000", "--relocate-every", "100", "--opac-reg", "0.01", "--vel-cost", "0.005",
            "--motion-weight", "4", "--clock", "--min-life", "1.0", "--footprint-min", "--near-rule"]
V7_LONG = ["--max-splats", "600000", "--relocate-every", "100", "--opac-reg", "0.01", "--vel-cost", "0.005",
           "--motion-weight", "4", "--clock", "--min-life", "1.0", "--footprint-min", "--no-overshoot"]


def recipe(name, seconds, iters=0):
    long_clip = seconds > 5
    base = list(V7_LONG if long_clip else V7_SHORT)
    steps = iters or (80000 if long_clip else 30000)
    if name == "v8fast":                 # v8 + 4 cameras per step (TRiGS-style batching), 1/4 of the steps
        steps = iters or steps // 4
        base += ["--cams-per-step", "4"]
    if name == "v8lean":                 # v8 + 4 cameras/step + coarse-to-fine + half-size SSIM, half the pictures
        steps = iters or steps // 8
        base += ["--cams-per-step", "4", "--coarse", "0.5", "--ssim-half"]
    if name in ("v8", "v8fast", "v8lean"):
        base += ["--motion-warmup", str(int(0.15 * steps)), "--fast-frames", "4"]
    return base, steps


PROGRESS = [(re.compile(r"\[4d\] moment (\d+)/(\d+)"), "LichtFeld moments"),
            (re.compile(r"\[sts\] step (\d+)/(\d+)"), "spacetime training"),
            (re.compile(r"\[base\] step (\d+)/(\d+)"), "starting splat"),
            (re.compile(r"\[frames\] (\d+) pairs"), "frames"),
            (re.compile(r"\[3dgs\] step (\d+)/(\d+)"), "LichtFeld 3DGS"),
            (re.compile(r"\[pan\] frame (\d+)/(\d+)"), "pan video")]


# Jobs and the GPU lock live outside this module, so a plugin hot reload (LichtFeld reloads it when its files change)
# never loses running jobs or lets two jobs share the GPU.
import sys as _sys  # noqa: E402
import types as _types  # noqa: E402
_STATE = _sys.modules.get("_splatpipe_state")
if _STATE is None:
    _STATE = _types.ModuleType("_splatpipe_state")
    _STATE.JOBS, _STATE.GPU_LOCK, _STATE.N = [], threading.Lock(), 0
    _sys.modules["_splatpipe_state"] = _STATE
GPU_LOCK = _STATE.GPU_LOCK       # one job at a time: they share the GPU (and a fair timing needs it alone)


class Job:
    """One background job: a list of (stage name, command) run in order, output kept in a log file. Jobs queue on
    GPU_LOCK, so several can be submitted (MCP or panel) and run one after another."""
    _n = 0

    def __init__(self, title, stages, log_path, env=None):
        _STATE.N += 1
        self.id = f"job{_STATE.N}"
        self.title, self.stages, self.log_path = title, stages, Path(log_path)
        self.env = env
        self.state, self.stage, self.progress, self.detail = "queued", "", 0.0, ""
        self.lines = deque(maxlen=200)
        self.proc = None
        self.started = time.time()
        self.ended = None
        self.cancel = False
        self.on_stage = None
        self.on_done = None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        _export_tool_env()                     # current settings + this window's MCP port, for the child processes
        self.thread.start()
        return self

    def _run(self):
        with GPU_LOCK:
            if self.cancel:
                self.state = "stopped"
                return
            self.started = time.time()
            self._run_locked()
        if self.state == "done" and self.on_done:
            try:
                self.on_done(self)
            except Exception as e:  # noqa: BLE001
                self.detail = f"follow-up failed: {e}"

    def _run_locked(self):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as log:
            for name, cmd in self.stages:
                if self.cancel:
                    break
                self.state, self.stage, self.progress = "running", name, 0.0
                log.write(f"== {name}: {' '.join(map(str, cmd))}\n")
                log.flush()
                if self.on_stage:
                    try:
                        self.on_stage(self, name)
                    except Exception:
                        pass
                flags = 0x08000000 if os.name == "nt" else 0          # CREATE_NO_WINDOW
                self.proc = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                             text=True, encoding="utf-8", errors="replace", creationflags=flags,
                                             env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1",
                                                  **(self.env or {})})
                for line in self.proc.stdout:
                    line = line.rstrip()
                    log.write(line + "\n")
                    log.flush()
                    if "Warning" in line:
                        continue
                    self.lines.append(line)
                    for rx, _ in PROGRESS:
                        m = rx.search(line)
                        if m and m.lastindex == 2:
                            self.progress = int(m.group(1)) / max(1, int(m.group(2)))
                    self.detail = line[-160:]
                    lf.ui.request_redraw()
                rc = self.proc.wait()
                if rc != 0:
                    self.state = "stopped" if self.cancel else "failed"
                    self.detail = f"{name} failed: {_failure_reason(self.lines)}" if not self.cancel else "stopped"
                    break
                self.progress = 1.0
            else:
                self.state = "done"
            if self.cancel and self.state == "running":
                self.state = "stopped"
        self.ended = time.time()
        lf.ui.request_redraw()

    def stop(self):
        self.cancel = True
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()

    def info(self):
        return {"id": self.id, "title": self.title, "state": self.state, "stage": self.stage,
                "progress": round(self.progress, 4), "detail": self.detail, "log": str(self.log_path),
                "minutes": round(((self.ended or time.time()) - self.started) / 60, 1),
                "stages": [n for n, _ in self.stages], "last_lines": list(self.lines)[-8:]}


JOBS = _STATE.JOBS


def jobs():
    return [j.info() for j in JOBS]


def clear_finished():
    """Forget stopped / failed / done jobs (their logs stay on disk); running and queued ones stay."""
    keep = [j for j in JOBS if j.state in ("running", "queued")]
    n = len(JOBS) - len(keep)
    JOBS[:] = keep
    return {"success": True, "cleared": n, "remaining": len(keep)}


def find(job_id):
    return next((j for j in JOBS if j.id == job_id), None)


# ---------------------------------------------------------------- live view: connect External training to a session
def sessions():
    from lichtfeld_sessions.transport import discover
    return discover()


def watch(label_part="", session_id=""):
    """Connect LichtFeld's External training view to the newest live session whose label contains label_part."""
    cands = [r for r in sessions() if (session_id and r.get("id", "").startswith(session_id))
             or (label_part and label_part.lower() in str(r.get("label", "")).lower())]
    if not cands:
        return {"success": False, "error": f"no live session matching '{session_id or label_part}' yet"}
    rec = max(cands, key=lambda r: r.get("started", 0))
    result = {}

    def connect():
        try:
            if lf.ui.get_content_type() == "dataset":
                result["error"] = "a training dataset is open; switch it to Edit Mode or open a new scene first"
                return
            from lfs_plugins import external_training_panel as panel
            from lfs_plugins.external_training import ExternalTraining
            if panel._current is not None and panel._current.record.get("id") == rec["id"] and not panel._current.stop.is_set():
                result["ok"] = True
                return
            if panel._current is not None:
                panel._current.close()
            panel._current = ExternalTraining(rec)
            result["ok"] = True
        except Exception as e:  # noqa: BLE001
            result["error"] = str(e)

    lf.ui.schedule_on_ui_thread(connect)
    return {"success": True, "session": rec["id"], "label": rec.get("label"), "note": "connecting on the UI thread"}


def auto_watch(label_part, timeout=600):
    """Wait (in the background) for a session with this label to appear, then connect the view to it."""
    def run():
        end = time.time() + timeout
        while time.time() < end:
            try:
                if any(label_part.lower() in str(r.get("label", "")).lower() for r in sessions()):
                    watch(label_part)
                    return
            except Exception:
                pass
            time.sleep(2)
    threading.Thread(target=run, daemon=True).start()


def _python_or_error():
    py = settings()["python"]
    if not py or not Path(py).exists():
        return None, {"success": False, "error": "SplatPipe needs a Python with torch + gsplat (CUDA): set it in the "
                      "panel's Settings (or install the plugin from the store so LichtFeld makes its .venv)"}
    Path(settings()["runs"]).mkdir(parents=True, exist_ok=True)
    return py, None


# ---------------------------------------------------------------- actions
def train_4d(job_dir, name="", seconds=3.0, recipe_name="v8lean", stages="both", iters=0, scene="", watch_live=True,
             moments_dir="", extra="", focus_boxes="", moment_iters=0, runs_dir=""):
    """Moment-by-moment LichtFeld (headless) -> SplatPipe spacetime trainer, both shown live in External training.
    runs_dir: where the moments and the run go (default: the runs folder; a SplatPipe 4D job passes its own folder)."""
    _py, _err = _python_or_error()
    if _err:
        return _err
    s = settings()
    job_dir = Path(job_dir)
    if not (job_dir / "rig.json").exists():
        return {"success": False, "error": f"{job_dir} has no rig.json (a SplatPipe multi-camera scene job)"}
    name = name or f"{job_dir.name}_{recipe_name}"
    if not scene:
        # N3DV benchmark clips score on their held-out cam00; the scorer needs the scene name, which the job's
        # rig.json records in its source video paths (.../n3dv/<scene>/camNN.mp4). Own captures: no score.
        src = str(json.loads((job_dir / "rig.json").read_text()).get("sources", "")).replace("\\\\", "/").replace("\\", "/")
        m = re.search(r"/n3dv/([A-Za-z0-9_]+)/cam\d+", src)
        scene = m.group(1) if m else ""
        if scene and "solve_images" in json.loads((job_dir / "rig.json").read_text()):
            # a scene rebuilt by prepare_4d has its own camera solve: score4d's N3DV cam00 pose doesn't line up with
            # it (garbage ~14 dB), so no cam00 score; compare with compare_moments.py on the training views instead
            scene = ""
    runs = Path(runs_dir or s["runs"])
    moments = Path(moments_dir) if moments_dir else runs / f"{name}_moments"
    out = runs / name
    py, pipe = s["python"], Path(s["pipeline"])
    flags, steps = recipe(recipe_name, float(seconds), int(iters))
    # extra: more spacetime-trainer flags on top of the recipe (e.g. "--focus-share 0.5 --move-min 0.01"); flags only
    extra = shlex.split(extra) if isinstance(extra, str) else [str(x) for x in extra]
    if extra and not extra[0].startswith("--"):
        return {"success": False, "error": f"extra must be trainer flags (--name value ...), got {extra[0]!r}"}
    flags = flags + extra
    if focus_boxes:
        # user-drawn focus boxes (save_focus_boxes): focus steps render them, relocation favours them
        if not Path(focus_boxes).exists():
            return {"success": False, "error": f"{focus_boxes} not found (save_focus_boxes writes it)"}
        flags = flags + ["--focus-boxes", str(focus_boxes)]
        if "--focus-share" not in flags:
            flags = flags + ["--focus-share", "0.5"]
    plan = []
    if stages in ("both", "moments"):
        plan.append(("LichtFeld moments", [py, pipe / "lfs_4d.py", job_dir, moments, "--seconds", seconds,
                                           "--config", pipe / "lfs_moment_config_A.json", "--gentle",
                                           *(["--iters", int(moment_iters)] if moment_iters else [])]))
    if stages in ("both", "spacetime"):
        plan.append(("spacetime training", [py, pipe / "spacetime_scratch.py", moments, out, "--iters", steps,
                                            "--init-warm", moments, *flags, "--label", f"SplatPipe spacetime 4D: {name}"]))
        if scene and (pipe / "score4d.py").exists():   # the N3DV scorer is a dev tool, not shipped with the plugin
            plan.append(("score (cam00)", [py, pipe / "score4d.py", out]))
    job = Job(f"4DGS {name} ({recipe_name}, {float(seconds):g} s)", plan, runs / f"{name}_job.log",
              env={"SCENE": scene} if scene else None)

    def follow(j, stage):
        if not watch_live:
            return
        auto_watch("4D moments (LichtFeld): " + moments.name if stage == "LichtFeld moments"
                   else "spacetime 4D: " + name)
    job.on_stage = follow
    job.run_dir = str(out)
    JOBS.append(job.start())
    return {"success": True, "job": job.id, "moments": str(moments), "out": str(out), "stages": [n for n, _ in plan],
            "watch": "External training connects automatically when each stage starts" if watch_live else "off"}


def run_script(script, args=(), title="", watch_label=""):
    """Run any SplatPipe pipeline script as a job (e.g. dual_frames.py, export_spacetime.py)."""
    _py, _err = _python_or_error()
    if _err:
        return _err
    s = settings()
    path = Path(script)
    if not path.is_absolute():
        path = Path(s["pipeline"]) / path
    if not path.exists():
        return {"success": False, "error": f"{path} not found"}
    job = Job(title or path.name, [(path.stem, [s["python"], path, *map(str, args)])],
              Path(s["runs"]) / f"{path.stem}_{int(time.time())}.log")
    if watch_label:
        job.on_stage = lambda j, st: auto_watch(watch_label)
    JOBS.append(job.start())
    return {"success": True, "job": job.id}


def load_sequence(folder, fps=30.0):
    folder = Path(folder)
    seq = folder / "sequence" if (folder / "sequence").is_dir() else folder
    if not any(seq.glob("*.ply")):
        return {"success": False, "error": f"no .ply frames in {seq}"}
    try:
        r = lf.mcp.call_tool("sequencer.load_ply_sequence", {"directory": str(seq), "fps": float(fps)})
        return {"success": True, "directory": str(seq), "result": r}
    except Exception as e:  # noqa: BLE001
        return {"success": False, "error": f"could not load the sequence: {e}"}


# ---------------------------------------------------------------- focus boxes (user-drawn 3D boxes for 4D training)
# Each box is a small orange marker splat named "Focus N" with its own crop box; the user moves, turns and resizes
# the crop box with LichtFeld's handles. save_focus_boxes writes them (in the clip's own coordinates) for
# train_4d(focus_boxes=...): focus steps render those boxes and relocated splats go there, same steps and splat count.
FOCUS_PREFIX = "Focus "


def _focus_nodes(sc):
    return [n for n in sc.get_nodes() if str(n.type).endswith("SPLAT") and n.name.startswith(FOCUS_PREFIX)]


_FOCUS_REF = {"name": ""}                      # the frame focus_scene loaded (load_file adds it, in the background)
GUIDE_PREFIX = "SplatPipe guide"
_GUIDE = {"name": "", "lo": None, "hi": None, "center": None, "what": ""}   # the guide shown to draw boxes on (bounds kept here too)
GUIDES = ["auto", "points", "base", "moment"]


def _is_type(n, kind):
    return str(n.type).upper().endswith(kind)


def _reference_node(sc):
    """What the boxes are drawn on: the guide / frame shown last, else the point-cloud guide, else the biggest splat."""
    nodes = list(sc.get_nodes())
    for n in nodes:
        if n.name and n.name in (_FOCUS_REF["name"], _GUIDE["name"]):
            return n
    for n in nodes:
        if _is_type(n, "POINTCLOUD") and n.name.startswith(GUIDE_PREFIX):
            return n
    cand = [n for n in nodes if _is_type(n, "SPLAT") and not n.name.startswith(FOCUS_PREFIX)
            and getattr(n, "gaussian_count", 0) > 0]
    return max(cand, key=lambda n: n.gaussian_count) if cand else None


def _read_points3d(model_dir, limit=300_000):
    """COLMAP sparse points (xyz, rgb uint8) from points3D.bin, keeping well-seen points (3+ views, error < 2 px)."""
    import struct
    import numpy as np
    xyz, rgb, good = [], [], []
    with open(Path(model_dir) / "points3D.bin", "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        step = max(1, n // limit)
        for i in range(n):
            _pid, x, y, z, r, g, b, err, track = struct.unpack("<Q3d3BdQ", f.read(51))
            f.seek(8 * track, 1)
            if i % step == 0:
                xyz.append((x, y, z))
                rgb.append((r, g, b))
                good.append(track >= 3 and err < 2.0)
    xyz = np.array(xyz, np.float64).reshape(-1, 3)
    rgb = np.array(rgb, np.uint8).reshape(-1, 3)
    good = np.array(good, bool)
    if good.sum() >= 500:
        xyz, rgb = xyz[good], rgb[good]
    if len(xyz) >= 50:                                   # drop far strays so the box starts at a sensible size
        lo, hi = np.percentile(xyz, 1, 0), np.percentile(xyz, 99, 0)
        keep = np.all((xyz >= lo - 0.25 * (hi - lo)) & (xyz <= hi + 0.25 * (hi - lo)), axis=1)
        xyz, rgb = xyz[keep], rgb[keep]
    return xyz, rgb


def clear_guide():
    """Remove the guide (point cloud / starting splat / moment shown to draw boxes on). The boxes stay."""
    sc = lf.get_scene()
    names = [n.name for n in sc.get_nodes() if n.name.startswith(GUIDE_PREFIX)
             or (n.name and n.name in (_GUIDE["name"], _FOCUS_REF["name"]) and not n.name.startswith(FOCUS_PREFIX))]
    for name in dict.fromkeys(names):
        try:
            sc.remove_node(name)
        except Exception:  # noqa: BLE001  (already gone)
            pass
    _GUIDE.update(name="", lo=None, hi=None, center=None, what="")
    _FOCUS_REF["name"] = ""
    sc.notify_changed()
    return {"success": True, "removed": names}


def focus_guide(job_dir="", source="auto", moments=""):
    """Show a guide to draw focus boxes on, in the same coordinates training uses:
      points  the scene's camera-solve point cloud (exists right after the camera solve; light and quick)
      base    the scene's starting splat (base/base.ply)
      moment  the middle moment of the trained LichtFeld moments (shows the subject mid-motion)
      auto    moment if the moments exist, else base, else points."""
    import numpy as np
    if source not in GUIDES:
        return {"success": False, "error": f"source must be one of {GUIDES}, got {source!r}"}
    job = Path(job_dir) if job_dir else None
    if job is None or not (job / "rig.json").exists():
        if source == "moment" and moments:
            return focus_scene(moments)
        return {"success": False, "error": "pick the scene job first (the folder with rig.json that Set up scene "
                                           "makes)"}
    rig = json.loads((job / "rig.json").read_text())
    model = Path(rig.get("model") or job / "rig_model")
    base = job / "base" / "base.ply"
    has_moments = bool(moments) and any((Path(moments) / "sequence").glob("frame_*.ply"))
    if source == "auto":
        source = "moment" if has_moments else "base" if base.exists() else "points"
    if source == "moment" and not has_moments:
        return {"success": False, "error": "no trained moments yet: train with Stages = LichtFeld moments only first, "
                                           "or use the camera-solve points"}
    if source == "base" and not base.exists():
        return {"success": False, "error": f"{base} not found: the starting splat wasn't trained (use the "
                                           "camera-solve points instead)"}
    if source == "points" and not (model / "points3D.bin").exists():
        return {"success": False, "error": f"no camera solve in {model} (points3D.bin): run Set up scene first"}
    clear_guide()
    if source == "moment":
        r = focus_scene(moments)
        if r.get("success"):
            _GUIDE["what"] = "a trained moment (the clip's middle frame)"
        return r
    if source == "base":
        lf.load_file(str(base))
        _FOCUS_REF["name"] = base.stem
        _GUIDE.update(name=base.stem, what="the starting splat")
        try:
            _set_guide_stats(_ply_xyz(base))
        except Exception:  # noqa: BLE001
            pass
        return {"success": True, "guide": "base", "shown": str(base), "node": base.stem,
                "next": "it loads in a second or two; then Add box"}
    xyz, rgb = _read_points3d(model)
    if len(xyz) == 0:
        return {"success": False, "error": f"the camera solve in {model} has no points"}
    sc = lf.get_scene()
    name = f"{GUIDE_PREFIX}: camera-solve points ({job.name})"
    nid = sc.add_point_cloud(name, lf.Tensor.from_numpy(np.ascontiguousarray(xyz, np.float32)),
                             lf.Tensor.from_numpy(np.ascontiguousarray(rgb, np.uint8)))
    if nid is None or nid < 0:
        return {"success": False, "error": "LichtFeld refused the point cloud"}
    sc.notify_changed()
    _GUIDE.update(name=name, what=f"camera-solve points ({len(xyz):,})")
    _set_guide_stats(xyz)
    return {"success": True, "guide": "points", "node": name, "points": int(len(xyz)),
            "next": "Add box, then select 'Focus N' and move/resize its crop box over the subject"}


def _ply_xyz(path, limit=400_000):
    """Splat positions from a binary little-endian PLY (float32 x, y, z among float32 properties), subsampled."""
    import numpy as np
    with open(path, "rb") as f:
        props, n = [], 0
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: no PLY header end")
            t = line.decode("ascii", "replace").strip()
            if t.startswith("format") and "binary_little_endian" not in t:
                raise ValueError(f"{path}: not a binary little-endian PLY")
            if t.startswith("element vertex"):
                n = int(t.split()[-1])
            elif t.startswith("property"):
                if t.split()[1] not in ("float", "float32"):
                    raise ValueError(f"{path}: non-float property {t}")
                props.append(t.split()[-1])
            elif t == "end_header":
                break
        d = np.fromfile(f, np.float32, count=n * len(props)).reshape(n, len(props))
    ix = [props.index(k) for k in ("x", "y", "z")]
    return d[:: max(1, n // limit), ix].astype(np.float64)


def _set_guide_stats(xyz):
    """Where a new box starts: the dense middle of the guide (median), sized from its 5-95 % spread, so far
    background points don't drag the first box off the subject."""
    import numpy as np
    xyz = np.asarray(xyz, np.float64)
    _GUIDE.update(lo=np.percentile(xyz, 5, 0), hi=np.percentile(xyz, 95, 0), center=np.median(xyz, 0))


def focus_scene(path):
    """Show one moment of a clip to draw focus boxes on: a run/moments folder (its middle frame) or a .ply.
    Adds it to the scene (it loads in the background, a second or two)."""
    p = Path(path)
    if p.is_dir():
        for sub in ("sequence", "sequence_packable"):
            frames = sorted((p / sub).glob("frame_*.ply"))
            if frames:
                p = frames[len(frames) // 2]
                break
        else:
            return {"success": False, "error": f"no sequence/ frames in {path}"}
    if not p.exists():
        return {"success": False, "error": f"{p} not found"}
    lf.load_file(str(p))
    _FOCUS_REF["name"] = p.stem
    _GUIDE.update(name=p.stem, what=f"moment {p.stem}", center=None, lo=None, hi=None)
    try:
        _set_guide_stats(_ply_xyz(p))
    except Exception:  # noqa: BLE001  (box then starts from LichtFeld's bounds)
        pass
    return {"success": True, "shown": str(p), "node": p.stem,
            "next": "add_focus_box, move/resize it, then save_focus_boxes"}




def guide_info():
    return _GUIDE["what"]


def _start_box(sc, ref):
    """(centre, lo, hi) a new box starts from: the guide's dense middle when known, else the node's bounds."""
    import numpy as np
    if ref.name == _GUIDE["name"] and _GUIDE["center"] is not None:
        return np.array(_GUIDE["center"]), np.array(_GUIDE["lo"]), np.array(_GUIDE["hi"])
    b = None
    try:
        b = sc.get_node_bounds(ref.id)
    except Exception:  # noqa: BLE001
        pass
    if b is None:
        raise RuntimeError(f"LichtFeld has no bounds for '{ref.name}' yet (still loading?): try again in a moment")
    lo, hi = (np.array(v, dtype=np.float64) for v in b)
    return (lo + hi) / 2, lo, hi


def add_focus_box(size=0.0, center=None, job_dir=""):
    """Add a focus box (marker + crop box) at the middle of the guide (or `center`), `size` = half side, or
    [hx, hy, hz] half sizes per axis (default 15% of the guide's bounds). With nothing shown and a job_dir, shows
    the scene's camera-solve points first, so there is always something to draw on."""
    import numpy as np
    sc = lf.get_scene()
    ref = _reference_node(sc)
    if ref is None and job_dir:
        g = focus_guide(job_dir, "points")
        if not g.get("success"):
            return g
        ref = _reference_node(sc)
    if ref is None:
        return {"success": False, "error": "nothing to draw on: pick the scene job and press Show guide first"}
    mid, lo, hi = _start_box(sc, ref)
    c = np.array(center if center is not None else mid, dtype=np.float64)
    h = np.array(size, np.float64) if isinstance(size, (list, tuple)) else np.full(3, float(size))
    if not h.any():
        h = np.full(3, 0.15 * float(np.max(hi - lo)))
    taken = {n.name for n in _focus_nodes(sc)}
    k = 1
    while f"{FOCUS_PREFIX}{k}" in taken:
        k += 1
    name = f"{FOCUS_PREFIX}{k}"
    sg = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float64)
    pts = c + 0.98 * h * sg                                      # 8 orange dots on the corners: easy to spot
    n = len(pts)

    def ten(x):
        return lf.Tensor.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    nid = sc.add_splat(name, ten(pts), ten(np.tile([[[1.7, 0.6, -1.7]]], (n, 1, 1))), ten(np.zeros((n, 0, 3))),
                       ten(np.full((n, 3), np.log(0.01 * h.max() + 1e-6))), ten(np.tile([1.0, 0, 0, 0], (n, 1))),
                       ten(np.full((n, 1), 4.0)))
    if nid < 0:
        return {"success": False, "error": "LichtFeld refused the marker splat"}
    cb = sc.get_or_create_cropbox_for_splat(nid)
    d = sc.get_cropbox_data(cb)
    # min/max live in the crop box's own frame (LichtFeld centres that frame on the marker): convert the centre
    cl = np.linalg.inv(np.array(sc.get_node_by_id(cb).world_transform, np.float64)) @ np.append(c, 1.0)
    d.min, d.max = tuple(cl[:3] - h), tuple(cl[:3] + h)
    d.enabled, d.inverse, d.color = False, False, (1.0, 0.55, 0.0)
    sc.set_cropbox_data(cb, d)
    sc.notify_changed()
    return {"success": True, "box": name, "center": c.tolist(), "half_size": h.tolist(),
            "next": f"select '{name}' and move/resize its crop box over the area to focus on"}


def auto_focus_box(src, out="", by="auto", pad=0.25, job_dir=""):
    """Boxes around where the clip moves most (pipeline/motion_box.py on a moments folder): by "cameras" (where the
    real videos change in nearly every camera; best for side-by-side rigs), "splats" (splats that travel), or "auto".
    Each box is placed in the scene as 'Focus N' to check or adjust, and all are saved for train_4d(focus_boxes=...)."""
    _py, _err = _python_or_error()
    if _err:
        return _err
    if not Path(src).is_dir():
        return {"success": False, "error": f"{src} not found: train the LichtFeld moments first (Stages = LichtFeld "
                                           "moments only), or draw the box yourself with Add box"}
    s = settings()
    tmp = Path(s["runs"]) / "_motion_box.json"
    tmp.unlink(missing_ok=True)
    r = subprocess.run([s["python"], "-I", str(Path(s["pipeline"]) / "motion_box.py"), str(src), str(tmp),
                        "--by", str(by), "--pad", str(float(pad))],
                       capture_output=True, text=True, timeout=600,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode or not tmp.exists():
        return {"success": False, "error": (r.stdout + r.stderr)[-600:]}
    boxes = json.loads(tmp.read_text())["boxes"]
    sc = lf.get_scene()
    if _reference_node(sc) is None:
        g = focus_guide(job_dir, "points") if job_dir else {"success": False}
        if not g.get("success"):
            focus_scene(src)
            return {"success": False, "error": "the clip is loading: press Auto box again in a moment"}
    names = []
    for box in boxes:
        half = [float(box["axes"][i][i]) for i in range(3)]
        added = add_focus_box(half, box["center"])
        if not added.get("success"):
            return added
        names.append(added["box"])
    saved = save_focus_boxes(out)
    return {**saved, "box": ", ".join(names), "how": [ln for ln in r.stdout.splitlines() if ln.startswith("[motion box]")]}


def trim_base(job_dir, keep=200000):
    """Trim the scene's starting splat to its `keep` most visible splats (fewer splats = faster LichtFeld moments).
    The original stays as base/base_<count>.ply."""
    _py, _err = _python_or_error()
    if _err:
        return {"success": False, "message": _err["error"], "error": _err["error"]}
    if not (Path(job_dir) / "base" / "base.ply").exists():
        msg = "no starting splat to trim yet (Set up scene makes base/base.ply)"
        return {"success": False, "message": msg, "error": msg}
    s = settings()
    r = subprocess.run([s["python"], "-I", str(Path(s["pipeline"]) / "trim_base.py"), str(job_dir), "--keep",
                        str(int(keep))], capture_output=True, text=True, timeout=600,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    out = (r.stdout + r.stderr).strip()
    return {"success": r.returncode == 0 or "already" in out, "message": out[-400:]}


def base_count(job_dir):
    """How many splats the scene's starting splat has (0 if none yet)."""
    p = Path(job_dir) / "base" / "base.ply"
    try:
        with open(p, "rb") as f:
            for line in f:
                if line.startswith(b"element vertex"):
                    return int(line.split()[-1])
                if line.startswith(b"end_header"):
                    break
    except OSError:
        pass
    return 0


def save_focus_boxes(out=""):
    """Write every 'Focus N' crop box as an oriented box (centre + 3 half-axes) in the clip's coordinates."""
    import numpy as np
    sc = lf.get_scene()
    ref = _reference_node(sc)
    nodes = _focus_nodes(sc)
    if not nodes:
        return {"success": False, "error": "no focus boxes in the scene (add_focus_box)"}
    to_clip = np.linalg.inv(np.array(ref.world_transform, np.float64)) if ref is not None else np.eye(4)
    boxes = []
    for n in sorted(nodes, key=lambda n: n.name):
        cb = sc.get_cropbox_for_splat(n.id)
        if cb < 0:
            continue
        d = sc.get_cropbox_data(cb)
        M = to_clip @ np.array(sc.get_node_by_id(cb).world_transform, np.float64)   # crop-box local -> clip
        lo, hi = np.array(d.min, np.float64), np.array(d.max, np.float64)
        ctr = M @ np.append((lo + hi) / 2, 1.0)
        axes = [(M[:3, :3] @ (np.eye(3)[i] * (hi - lo)[i] / 2)).tolist() for i in range(3)]
        boxes.append({"name": n.name, "center": ctr[:3].tolist(), "axes": axes})
    path = Path(out) if out else Path(settings()["runs"]) / "focus_boxes.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"boxes": boxes, "reference": ref.name if ref is not None else ""}, indent=1))
    return {"success": True, "file": str(path), "boxes": [b["name"] for b in boxes]}


def export_web(run, scene_from, out_dir, name, sh=3):
    s = settings()
    return run_script(Path(s["pipeline"]) / "export_spacetime.py",
                      [run, scene_from, out_dir, "--name", name, "--sh", sh], title=f"web export {name}")


def open_dataset(path, output=""):
    """3DGS: open a posed dataset (COLMAP) in LichtFeld for native training (watchable in the viewport)."""
    p = Path(path)
    if not p.exists():
        return {"success": False, "error": f"{p} not found"}
    out = output or str(Path(settings()["runs"]) / p.name)
    lf.load_file(str(p), is_dataset=True, output_path=out)
    return {"success": True, "dataset": str(p), "output": out,
            "next": "start training from the Training panel (or MCP training_start)"}


def prepare_4d(videos, out="", walkaround="", seconds=3.0, fps=30.0, start=0.0, width=1280, held_out="", sync="auto",
               base_steps=7000, then_recipe=""):
    """Scene setup from 1-30 camera videos: sync, extract, camera solve, starting splat (trained in the LichtFeld
    window, watchable). then_recipe (v8 / v7): start train_4d on the result when it succeeds."""
    _py, _err = _python_or_error()
    if _err:
        return _err
    s = settings()
    videos = Path(videos)
    if not videos.is_dir():
        return {"success": False, "error": f"{videos} is not a folder of videos"}
    out = Path(out) if out else Path(s["runs"]) / f"{videos.name}_scene"
    if (videos / "intri.yml").exists() and (videos / "images").is_dir():
        # an already calibrated, frame-synced capture (EasyMocap / ENeRF): no sync or camera solve needed
        script = "import_calibrated.py"
        args = [videos, out, "--seconds", seconds, "--fps", fps, "--start-frame", int(round(float(start) * float(fps))),
                "--width", width, "--base-steps", base_steps] + (["--held-out", held_out] if held_out else [])
    else:
        script = "prepare_4d.py"
        args = [videos, out, "--seconds", seconds, "--fps", fps, "--start", start, "--width", width, "--sync", sync,
                "--base-steps", base_steps]
        if walkaround:
            args += ["--walkaround", walkaround]
        if held_out:
            args += ["--held-out", held_out]
    job = Job(f"prepare 4D {videos.name} ({float(seconds):g} s)",
              [("scene setup", [s["python"], Path(s["pipeline"]) / script, *args])],
              Path(s["runs"]) / f"{out.name}_prepare.log")
    if then_recipe:
        job.on_done = lambda j: train_4d(out, f"{out.name}_{then_recipe}", float(seconds), then_recipe)
    JOBS.append(job.start())
    return {"success": True, "job": job.id, "out": str(out),
            "then": f"train_4d ({then_recipe}) starts when setup succeeds" if then_recipe else "stops after setup"}
