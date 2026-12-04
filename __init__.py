"""SplatPipe for LichtFeld Studio.

Panel: SplatPipe (main panel tab). MCP: every action is a plugin capability, called with
`plugin_invoke {"capability": "splatpipe.<name>", "args": {...}}` (list them with `plugin_list`):

  splatpipe.train_4d       {job_dir, name?, seconds?, recipe?: v8lean|focus|v8fast|v8|v7, stages?: both|moments|spacetime, iters?, scene?, watch?, moments?, extra?, focus_boxes?,
                           moment_iters?, moment_splats?, motion?: recycle25|recycle50|off, use_flow?, fix_calibration?, drop_moments?}
  splatpipe.focus_guide    {job_dir, source?: auto|points|base|moment, moments?}   point cloud / splat to draw boxes on
  splatpipe.clear_guide    {}                    remove the guide (boxes stay)
  splatpipe.focus_scene    {path}   splatpipe.add_focus_box {size?, center?, job_dir?}
  splatpipe.save_focus_boxes {out?}   exactly the boxes in the scene (also while a 4D training runs: it switches to them)
  splatpipe.auto_focus_box {src, out?, by?: auto|cameras|splats, pad?, job_dir?}
  splatpipe.trim_base      {job_dir, keep?}      splatpipe.settings {python?, runs?, ffmpeg?, colmap?}   splatpipe.check_setup {}
  splatpipe.prepare_4d     {videos, out?, walkaround?, seconds?, fps?, start?, width?, held_out?, sync?: auto|timestamps|audio|motion|events|none, event_times?, base_steps?, then_recipe?: v8lean|v8fast|v8|v7}
  splatpipe.status         {}                    every job: stage, progress, last lines, log path
  splatpipe.stop           {job}
  splatpipe.clear          {}                    forget finished jobs (running/queued stay)
  splatpipe.watch          {label? | session?}   connect External training to a live SplatPipe session
  splatpipe.sessions       {}                    live training sessions LichtFeld can show
  splatpipe.load_sequence  {folder, fps?}        play a trained clip (its sequence/ PLYs) in the sequencer
  splatpipe.sequences      {}                    trained clips' sequence folders on disk, newest first
  splatpipe.export_web     {run, scene_from, out_dir, name, sh?}   F4ST web clip
  splatpipe.run_script     {script, args?, title?, watch_label?}   any pipeline script as a job
  splatpipe.open_dataset   {path, output?}       3DGS: open a posed dataset for native (watchable) training

  3D route (video solved in the SplatPipe app, trained here; progress mirrored to <job>/lichtfeld for the app):
  splatpipe.solved_scenes  {}                    SplatPipe jobs with a finished camera solve, newest first
  splatpipe.train_3d       {dataset, start?, steps?, snapshots?: auto|none|"10000,20000", hold_out?, strategy?}
  splatpipe.link_status    {dataset}             the live status the SplatPipe app shows
  splatpipe.snapshot_3d    {dataset}             save the training splat as it is now
  splatpipe.render_pan     {source, seconds?, label?}   pan video of a splat / SplatPipe job / 4D run, from this view

  4D route (camera videos picked in the SplatPipe app; setup + training here, mirrored to <job>/lichtfeld):
  splatpipe.train_4d_videos {videos, job_dir?, seconds?, start?, fps?, width?, sync?, recipe?, held_out?, walkaround?, base_steps?, train?}
  splatpipe.stop_link      {job}                 stop the setup / training of that SplatPipe job
"""
import lichtfeld as lf
from lfs_plugins.capabilities import CapabilityRegistry, CapabilitySchema

from . import bridge, core
from .panel import SplatPipePanel

_NAME = "splatpipe"
_classes = [SplatPipePanel]


def _cap(name, fn, desc, props=None, required=()):
    def handler(args, ctx):
        try:
            unknown = sorted(set(args or {}) - set(props or {}))
            if unknown:                                # a misspelt argument must not silently fall back to a default
                raise ValueError(f"unknown argument(s) {unknown}; {name} takes {sorted(props or {})}")
            r = fn(args or {})
            return r if isinstance(r, dict) else {"success": True, "result": r}
        except Exception as e:  # noqa: BLE001
            return {"success": False, "error": str(e)}
    CapabilityRegistry.instance().register(name=f"{_NAME}.{name}", handler=handler, description=desc,
                                           schema=CapabilitySchema(properties=props or {}, required=list(required)),
                                           plugin_name=_NAME, requires_gui=False)


def on_load():
    for cls in _classes:
        lf.register_class(cls)
    S, N, B = {"type": "string"}, {"type": "number"}, {"type": "boolean"}
    _cap("train_4d", lambda a: core.train_4d(a["job_dir"], a.get("name", ""), float(a.get("seconds", 3)),
                                              a.get("recipe", "v8lean"), a.get("stages", "both"), int(a.get("iters", 0)),
                                              a.get("scene", ""), bool(a.get("watch", True)),
                                              a.get("moments", ""), a.get("extra", ""), a.get("focus_boxes", ""),
                                              int(a.get("moment_iters", 0)), runs_dir="",
                                              drop_moments=bool(a.get("drop_moments", False)),
                                              moment_splats=int(a["moment_splats"]) if "moment_splats" in a else None,
                                              motion=a.get("motion") or None, use_flow=bool(a.get("use_flow", False)),
                                              fix_calibration=bool(a.get("fix_calibration", True))),
         "Train a spacetime 4DGS: LichtFeld moments then the SplatPipe spacetime trainer, shown live",
         {"job_dir": S, "name": S, "seconds": N, "recipe": S, "stages": S, "iters": N, "scene": S, "watch": B,
          "moments": S, "extra": S, "focus_boxes": S, "moment_iters": N, "drop_moments": B,
          "moment_splats": N, "motion": S, "use_flow": B, "fix_calibration": B},
         ["job_dir"])
    _cap("focus_scene", lambda a: core.focus_scene(a["path"]),
         "Show one moment of a clip (run/moments folder or .ply) to draw focus boxes on (replaces the scene)",
         {"path": S}, ["path"])
    _cap("add_focus_box", lambda a: core.add_focus_box(a.get("size", 0), a.get("center"), a.get("job_dir", "")),
         "Add a focus box (orange marker + crop box) to move/resize over where 4D training should focus; with "
         "job_dir and nothing shown, shows the scene's camera-solve points first",
         {"size": {"type": ["number", "array"]}, "center": {"type": "array", "items": N}, "job_dir": S})
    _cap("focus_guide", lambda a: core.focus_guide(a["job_dir"], a.get("source", "auto"), a.get("moments", "")),
         "Show a guide to draw focus boxes on (camera-solve points, starting splat, a trained moment, or auto: the "
         "best available), with the scene's saved boxes back in place",
         {"job_dir": S, "source": S, "moments": S}, ["job_dir"])
    _cap("clear_guide", lambda a: core.clear_guide(), "Remove the focus-box guide from the scene (boxes stay)")
    _cap("settings", lambda a: {"success": True, "settings": core.save_settings(**a) if a else core.settings()},
         "Read SplatPipe's settings, or set them: python (torch + gsplat), runs folder, ffmpeg, colmap, "
         "splatpipe_results (the SplatPipe app's results folder; found automatically when empty)",
         {"python": S, "runs": S, "ffmpeg": S, "colmap": S, "splatpipe_results": S})
    _cap("check_setup", lambda a: {"success": True, **core.check_setup()},
         "Check SplatPipe's tools: Python with torch + gsplat + CUDA, ffmpeg, COLMAP, runs folder")
    _cap("trim_base", lambda a: core.trim_base(a["job_dir"], int(a.get("keep", 200000))),
         "Trim a scene's starting splat to its N most visible splats (faster moments); original kept",
         {"job_dir": S, "keep": N}, ["job_dir"])
    _cap("auto_focus_box", lambda a: core.auto_focus_box(a["src"], a.get("out", ""), a.get("by", "auto"),
                                                          float(a.get("pad", 0.25)), a.get("job_dir", "")),
         "Box around where the clip moves most (run or moments folder): placed as 'Focus N' and saved",
         {"src": S, "out": S, "by": S, "pad": N, "job_dir": S}, ["src"])
    _cap("save_focus_boxes", lambda a: core.save_focus_boxes(a.get("out", "")),
         "Save exactly the 'Focus N' boxes in the scene to JSON for train_4d(focus_boxes=...). A running 4D training "
         "picks up the saved file within 100 steps", {"out": S})
    _cap("prepare_4d", lambda a: core.prepare_4d(a["videos"], a.get("out", ""), a.get("walkaround", ""),
                                                  float(a.get("seconds", 3)), float(a.get("fps", 30)),
                                                  float(a.get("start", 0)), int(a.get("width", 1280)),
                                                  a.get("held_out", ""), a.get("sync", "auto"),
                                                  int(a.get("base_steps", 7000)), a.get("then_recipe", ""),
                                                  a.get("event_times", "")),
         "Scene setup from 1-30 camera videos: sync (timestamps/audio/motion, or events: the clap's time in each video), "
         "frames, camera solve, sync_check.jpg, starting splat (LichtFeld window); optionally then train_4d",
         {"videos": S, "out": S, "walkaround": S, "seconds": N, "fps": N, "start": N, "width": N, "held_out": S,
          "sync": S, "base_steps": N, "then_recipe": S, "event_times": S}, ["videos"])
    _cap("clear", lambda a: core.clear_finished(), "Forget stopped/failed/done jobs (logs stay on disk)")
    _cap("status", lambda a: {"success": True, "jobs": core.jobs()}, "All SplatPipe jobs and their progress")
    _cap("stop", lambda a: (core.find(a["job"]).stop() or {"success": True}) if core.find(a["job"])
         else {"success": False, "error": "no such job"}, "Stop a job", {"job": S}, ["job"])
    _cap("watch", lambda a: core.watch(a.get("label", ""), a.get("session", "")),
         "Show a live SplatPipe training session in External training", {"label": S, "session": S})
    _cap("sessions", lambda a: {"success": True, "sessions": [
        {k: r.get(k) for k in ("id", "label", "state", "iteration", "iterations")} for r in core.sessions()]},
        "Live training sessions LichtFeld can show")
    _cap("load_sequence", lambda a: core.load_sequence(a["folder"], float(a.get("fps", 30))),
         "Play a trained clip's PLY frames in the sequencer", {"folder": S, "fps": N}, ["folder"])
    _cap("sequences", lambda a: {"success": True, "sequences": core.trained_sequences()},
         "Trained 4D clips (sequence folders, one PLY per frame) in the runs folder, newest first")
    _cap("export_web", lambda a: core.export_web(a["run"], a["scene_from"], a["out_dir"], a["name"], int(a.get("sh", 3))),
         "Export a spacetime run as an F4ST web clip", {"run": S, "scene_from": S, "out_dir": S, "name": S, "sh": N},
         ["run", "scene_from", "out_dir", "name"])
    _cap("run_script", lambda a: core.run_script(a["script"], a.get("args", []), a.get("title", ""), a.get("watch_label", "")),
         "Run a SplatPipe pipeline script as a background job", {"script": S, "args": {"type": "array"}, "title": S,
                                                                  "watch_label": S}, ["script"])
    _cap("open_dataset", lambda a: core.open_dataset(a["path"], a.get("output", "")),
         "3DGS: open a posed dataset in LichtFeld for native training", {"path": S, "output": S}, ["path"])
    _cap("solved_scenes", lambda a: {"success": True, "results": str(bridge.results_dir() or ""),
                                     "scenes": bridge.solved_scenes()},
         "SplatPipe app jobs whose camera solve is done (ready to train here), newest first")
    _cap("train_3d", lambda a: bridge.train_3d(a["dataset"], bool(a.get("start", True)), int(a.get("steps", 30000)),
                                               str(a.get("snapshots", "auto")), bool(a.get("hold_out", True)),
                                               a.get("strategy", "mrnf")),
         "Open a solved 3DGS dataset (SplatPipe job or images + sparse/0) here and train it (start=false: open and "
         "wait for Start Training). Progress and the finished splat go back to the SplatPipe job.",
         {"dataset": S, "start": B, "steps": N, "snapshots": S, "hold_out": B, "strategy": S}, ["dataset"])
    _cap("link_status", lambda a: {"success": True, "status": bridge.link_status(a["dataset"])},
         "Live status of a dataset's LichtFeld training (what the SplatPipe app shows)", {"dataset": S}, ["dataset"])
    _cap("snapshot_3d", lambda a: bridge.snapshot_now(a["dataset"]),
         "Save the splat of a running 3DGS training as it is now", {"dataset": S}, ["dataset"])
    _cap("render_pan", lambda a: bridge.render_pan(a["source"], float(a.get("seconds", 8)), a.get("label", "")),
         "Pan video of a finished splat (.ply), SplatPipe job or 4D run, starting from the current view",
         {"source": S, "seconds": N, "label": S}, ["source"])
    _cap("train_4d_videos", lambda a: bridge.train_4d_videos(
            a["videos"], a.get("job_dir", ""), float(a.get("seconds", 3)), float(a.get("start", 0)),
            float(a.get("fps", 30)), int(a.get("width", 1280)), a.get("sync", "auto"), a.get("recipe", "v8lean"),
            a.get("held_out", ""), a.get("walkaround", ""), int(a.get("base_steps", 7000)), bool(a.get("train", True))),
         "SplatPipe 4D route: a folder of 1-30 synced camera videos -> scene setup -> 4D training, inside a SplatPipe "
         "job folder and mirrored live to the SplatPipe app",
         {"videos": S, "job_dir": S, "seconds": N, "start": N, "fps": N, "width": N, "sync": S, "recipe": S,
          "held_out": S, "walkaround": S, "base_steps": N, "train": B}, ["videos"])
    _cap("stop_link", lambda a: bridge.stop_link(a["job"]),
         "Stop the LichtFeld job working on a SplatPipe job folder (4D route)", {"job": S}, ["job"])
    bridge.write_beacon()
    lf.log.info("SplatPipe plugin loaded")


def on_unload():
    for j in core.JOBS:
        if j.state == "running":
            lf.log.warn(f"SplatPipe job {j.id} keeps running in the background")
    CapabilityRegistry.instance().unregister_all_for_plugin(_NAME)
    for cls in reversed(_classes):
        lf.unregister_class(cls)
