"""SplatPipe panel: one path from top to bottom, as few controls as possible. SplatPipe picks everything else."""
import os
import time

import lichtfeld as lf

from . import bridge, core

# hover help for every control, by label (the part before "##")
TIPS = {
    "Setup": "Where SplatPipe finds COLMAP and ffmpeg, and where it writes. Opens by itself when something is missing.",
    "Runs folder": "Where scenes and training runs are written. Use a fast drive with room: a 10-second clip writes "
                   "tens of GB.",
    "ffmpeg": "ffmpeg.exe, to read the videos. Empty = the ffmpeg on your PATH.",
    "COLMAP": "colmap.exe, to find where the cameras are. Empty = the colmap on your PATH.",
    "Save and check": "Save these paths and check every tool SplatPipe needs. Each line below should say ok.",
    "3D: one video": "A splat of a still scene. The SplatPipe app turns your video into a solved scene; train it here.",
    "Scene": "The scene to train.",
    "Other folder": "Train any COLMAP dataset instead: a folder with images/ and sparse/0/.",
    "Use the app's scenes": "Go back to the scenes the SplatPipe app solved.",
    "Train 3D": "Train the scene in this window (30,000 steps). Stop it any time in the Training tab: what it has "
                "reached is saved.",
    "Save snapshot now": "Save the splat as it is now, without stopping.",
    "Show files": "Open the folder with the finished splat and the training log.",
    "4D: moving splat from camera videos": "A splat that moves: from 1 to 30 cameras filming the same moment.",
    "Camera videos": "A folder with one video per camera (cam01.mp4, cam02.mp4, ...) and nothing else.",
    "Walkaround video": "Optional: one camera walked slowly around the still scene. Needed with 1 to 5 cameras.",
    "Clip length (s)": "How many seconds to turn into a moving splat. 3 for a first try.",
    "Start at (s)": "Where in the videos the clip starts.",
    "Clap times": "Only if the sync check shows different poses: when one clap happens in each video, in seconds "
                  "from that video's start, e.g. cam01=2.40,cam02=3.15. Then press Set up scene again.",
    "Set up scene": "Line the cameras up, take the frames, find the cameras and train the still scene here. "
                    "3 to 10 minutes.",
    "Open sync check": "Every camera at the same moment. In sync, the subject has the same pose in every picture.",
    "Change scene": "Pick another scene folder (one Set up scene made).",
    "Show scene": "Show the scene to draw on, with the boxes you saved.",
    "Add box": "Add an orange box. Select 'Focus N' in the scene list and move, turn and size it around what moves.",
    "Save boxes": "Save the boxes you see. Training uses exactly these. While training runs, it switches to them "
                  "within a minute.",
    "Train 4D": "Train the moving splat: the whole clip, concentrated in your boxes. Watch it in External training.",
    "Stop": "Stop this job.",
    "Play result": "Play the finished moving splat in the sequencer.",
    "Play latest": "Play the newest trained clip in the sequencer.",
    "Load sequence": "Pick any trained clip and play it in the sequencer: a run folder, its sequence folder, or a "
                     "snapshot (snapshots/step_...).",
    "Open folder": "Open the newest clip's folder: one PLY per frame.",
    "Copy path": "Copy the newest clip's folder path, for your next steps.",
    "Play step": "Play the clip as it was at that step of training.",
    "Render pan": "A pan video of the finished splat, starting from the current view.",
    "Open video": "Play the pan video.",
    "Clear finished": "Remove finished jobs from this list. Their files stay.",
    "Browse": "Pick it with a file browser.",
    "OK": "Hide this message.",
}

_STATE_WORDS = {"queued": "Waiting for the GPU", "opening": "Opening", "waiting": "Open: press Start Training",
                "training": "Training", "paused": "Paused", "saving": "Saving", "done": "Done",
                "stopped": "Stopped", "failed": "Failed", "interrupted": "Interrupted"}


def _open_path(p):
    try:
        if os.name == "nt":
            os.startfile(str(p))                      # noqa: S606  (the user's own file, opened on request)
        else:
            import subprocess
            subprocess.Popen(["open" if os.uname().sysname == "Darwin" else "xdg-open", str(p)])
        return {"success": True}
    except OSError as e:
        return {"success": False, "error": f"could not open {p}: {e}"}


class _Tipped:
    """Wraps the panel's ui: after every control, its hover help from TIPS. Also notes the panel's shape (which
    controls, in which order) so the panel can be rebuilt in order when the shape changes (see SplatPipePanel.draw)."""
    WIDGETS = {"button", "button_styled", "checkbox", "combo", "input_int", "input_float", "slider_float",
               "input_text_with_hint", "collapsing_header"}

    def __init__(self, ui, shape):
        self._ui = ui
        self._shape = shape

    def __getattr__(self, name):
        fn = getattr(self._ui, name)
        if not callable(fn):
            return fn

        def call(*a, **k):
            first = str(a[0]) if a else ""
            self._shape.append(name + ("##" + first.split("##", 1)[1] if "##" in first else ""))
            out = fn(*a, **k)
            if name == "row":
                return _TippedRow(out, self._shape)
            if name in self.WIDGETS:
                label = first.split("##")[0]
                tip = TIPS.get(label) or next((v for key, v in TIPS.items() if label.startswith(key)), None)
                if tip and self._ui.is_item_hovered():
                    self._ui.set_tooltip(tip)
            return out
        return call


class _TippedRow:
    """`with ui.row() as row:` keeps working, and the row's buttons get their hover help too."""

    def __init__(self, cm, shape):
        self._cm = cm
        self._shape = shape

    def __enter__(self):
        return _Tipped(self._cm.__enter__(), self._shape)

    def __exit__(self, *exc):
        return self._cm.__exit__(*exc)


def _run_dir(title):
    """The run folder of a '4DGS <name> (...)' job."""
    return core.Path(core.settings()["runs"]) / title.split("4DGS ", 1)[1].split(" (", 1)[0]


class SplatPipePanel(lf.ui.Panel):
    id = "splatpipe.panel"
    label = "SplatPipe"
    space = lf.ui.PanelSpace.MAIN_PANEL_TAB
    order = 60

    def __init__(self):
        st = core.settings()
        self.msg = ""
        self.err = False
        # setup
        self.set_runs, self.set_ffmpeg, self.set_colmap = st["runs"], st["ffmpeg"], st["colmap"]
        self.setup = None
        self.setup_msg = ""
        self._setup_open = not core.tools_ready()
        # 3D
        self.scenes, self._scenes_at, self.scene_idx, self.custom_ds = [], 0.0, 0, ""
        # 4D
        self.videos, self.walk, self.clap = "", "", ""
        self.prep_seconds, self.prep_start = 3.0, 0.0
        self.scene = core.latest_scene()
        self.seqs, self._seqs_at = [], 0.0       # trained clips on disk, newest first (re-read every 5 s)
        self._open = {}                # section label -> open/closed (kept when the panel is rebuilt)
        self._gen = 0                  # panel build number: a new one rebuilds the panel in order
        self._shape = None             # the controls drawn last frame, in order

    # ------------------------------------------------------------------ helpers
    def open_section(self, label, is_open=True):
        """Open (or close) a collapsible section on the next frame, e.g. Setup when a tool is missing."""
        self._open[label] = is_open
        self._gen += 1                 # headers only take their open state when made: rebuild

    def _header(self, ui, label, default_open):
        """A collapsible section; its open state survives rebuilds and open_section."""
        self._open[label] = ui.collapsing_header(label, default_open=self._open.setdefault(label, default_open))
        return self._open[label]

    def _act(self, fn, *a, ok=None, **k):
        """Run a panel action: any failure becomes a readable message in the panel (never a broken panel)."""
        try:
            r = fn(*a, **k)
        except Exception as e:  # noqa: BLE001
            r = {"success": False, "error": f"{type(e).__name__}: {e}"}
            lf.log.error(f"SplatPipe: {getattr(fn, '__name__', 'action')} failed: {e}")
        if not isinstance(r, dict):
            r = {"success": True, "result": r}
        self.err = not r.get("success", True)
        if self.err:
            self.msg = "Error: " + str(r.get("error") or r.get("message") or "failed")
            if any(w in self.msg.lower() for w in ("python", "colmap", "ffmpeg", "torch", "gsplat")):
                self.open_section("Setup")                     # a tool problem: show where to fix it
        elif ok:
            self.msg = ok(r) if callable(ok) else ok
        return r

    def _message(self, ui):
        if self.msg:
            ui.text_wrapped(self.msg)

    def _boxes(self):
        return core._saved_boxes(core.Path(self.scene) / "focus_boxes.json") if self.scene else []

    def _window_busy(self):
        """A job is training in this window (the still scene or the LichtFeld moments): leave the window alone."""
        return any(j.state == "running" and j.stage in ("scene setup", "LichtFeld moments") for j in core.JOBS)

    def _moments(self):
        return str(core.Path(core.settings()["runs"]) / f"{core.Path(self.scene).name}_focus_moments") \
            if self.scene else ""

    # ------------------------------------------------------------------ draw
    def draw(self, ui):
        # LichtFeld matches a panel's controls to last frame's by position, and puts any it has to make anew at the
        # bottom: when the panel's shape changes (a section opens, a job finishes) controls end up out of order. So
        # every control's id carries the panel's build number, and a new shape gets a fresh, in-order build.
        shape = []
        ui.push_id(f"splatpipe_build_{self._gen}")
        try:
            self._draw(_Tipped(ui, shape))
        except Exception as e:  # noqa: BLE001
            ui.text_wrapped(f"SplatPipe panel error: {type(e).__name__}: {e} (details in the LichtFeld log)")
            if getattr(self, "_logged", None) != str(e):
                self._logged = str(e)
                import traceback
                lf.log.error("SplatPipe panel: " + traceback.format_exc())
        finally:
            ui.pop_id()
        if self._shape is not None and shape != self._shape:
            self._gen += 1
            lf.ui.request_redraw()
        self._shape = shape

    def _draw(self, ui):
        failed = [j for j in core.JOBS if j.state == "failed"]
        if failed and getattr(self, "_seen_fail", None) != failed[-1].id:
            ui.text_wrapped(f"FAILED: {failed[-1].title}: {failed[-1].detail}")
            if ui.button("OK##failseen"):
                self._seen_fail = failed[-1].id
        ui.heading("SplatPipe")
        self._draw_setup(ui)
        self._draw_3d(ui)
        self._draw_4d(ui)
        self._draw_jobs(ui)

    def _draw_setup(self, ui):
        if not self._header(ui, "Setup", self._setup_open):
            return
        _, self.set_colmap = ui.input_text_with_hint("COLMAP", "empty = colmap on PATH", self.set_colmap)
        _, self.set_ffmpeg = ui.input_text_with_hint("ffmpeg", "empty = ffmpeg on PATH", self.set_ffmpeg)
        _, self.set_runs = ui.input_text_with_hint("Runs folder", "where training writes (a fast drive)",
                                                   self.set_runs)
        if ui.button("Save and check", (-1, 0)):
            core.save_settings(runs=self.set_runs, ffmpeg=self.set_ffmpeg, colmap=self.set_colmap)
            bridge.write_beacon()
            self._scenes_at = 0.0
            self.setup = c = core.check_setup()
            ok = c["python_ok"] and c["torch_gsplat_cuda"] and "not found" not in (
                c["ffmpeg"] + c["colmap"] + c.get("compiler", ""))
            self.setup_msg = "Everything is ready." if ok else "Something is missing: see the lines below."
        if self.setup_msg:
            ui.text_wrapped(self.setup_msg)
        if self.setup:
            c = self.setup
            ui.text_disabled(f"COLMAP: {c['colmap']}")
            ui.text_disabled(f"ffmpeg: {c['ffmpeg']}")
            ui.text_disabled(f"Training: {'ok' if c['python_ok'] and c['torch_gsplat_cuda'] else 'not ready'}"
                             f" | first build: {c.get('compiler', '?')}")
            ui.text_disabled(f"Runs: {c['runs']}")

    # ------------------------------------------------------------------ 3D
    def _dataset(self):
        if self.custom_ds:
            return self.custom_ds
        if self.scenes:
            return self.scenes[min(self.scene_idx, len(self.scenes) - 1)]["dataset"]
        return ""

    def _draw_3d(self, ui):
        if not self._header(ui, "3D: one video", False):
            return
        if time.time() - self._scenes_at > 5:
            try:
                self.scenes = bridge.solved_scenes()
            except Exception as e:  # noqa: BLE001
                self.scenes, self.msg = [], f"Error: could not read the SplatPipe app's scenes: {e}"
            self._scenes_at = time.time()
        if self.custom_ds:
            ui.text_wrapped(f"Scene: {self.custom_ds}")
            if ui.button("Use the app's scenes##3d"):
                self.custom_ds = ""
        elif self.scenes:
            def label(sc):
                st = sc.get("status") or {}
                return sc["name"] + (f" ({_STATE_WORDS.get(st.get('state'), st.get('state'))})" if st else "")
            self.scene_idx = min(self.scene_idx, len(self.scenes) - 1)
            _, self.scene_idx = ui.combo("Scene##3d", self.scene_idx, [label(sc) for sc in self.scenes])
        else:
            ui.text_wrapped("No scenes yet. In the SplatPipe app, choose New > 3D in LichtFeld. Or pick a COLMAP "
                            "dataset with Other folder.")
        if ui.button("Other folder##3d"):
            p = lf.ui.open_folder_dialog("COLMAP dataset (images + sparse/0)", self._dataset())
            if p:
                self.custom_ds = p

        ds = self._dataset()
        st = bridge.link_status(ds) if ds else None
        live = bool(st) and st.get("state") in bridge.LIVE
        if ds and not live:
            if ui.button_styled("Train 3D##3d", "primary", (-1, 0)):
                self._act(bridge.train_3d, ds, True, ok="Training in this window. Watch it in the viewport.")
        if st:
            word = _STATE_WORDS.get(st.get("state"), st.get("state", ""))
            step, mx = int(st.get("step") or 0), int(st.get("max_steps") or 0)
            line = word + (f": step {step:,} of {mx:,}" if st.get("state") in ("training", "paused", "saving",
                                                                              "done") and mx else "")
            if st.get("state") == "training" and st.get("eta_min") is not None:
                line += f", about {st['eta_min']:g} min left"
            ui.label(line)
            if live and mx:
                ui.progress_bar(min(1.0, step / mx), f"{int(100 * step / mx)}%")
            if st.get("state") in ("failed", "interrupted") and st.get("message"):
                ui.text_wrapped(st["message"])
            with ui.row() as row:
                if st.get("state") in ("training", "paused") and row.button("Save snapshot now##3d"):
                    self._act(bridge.snapshot_now, ds, ok=lambda r: r["message"])
                if st.get("state") == "done" and row.button("Render pan##3d"):
                    self._act(bridge.render_pan, str(bridge.link_dir(ds)),
                              ok=lambda r: f"Pan video started from this view: {r['video']}")
                if row.button("Show files##3d"):
                    self._act(_open_path, bridge.link_dir(ds))
            if live:
                lf.ui.request_redraw(1.0)

    # ------------------------------------------------------------------ 4D
    def _draw_4d(self, ui):
        if not self._header(ui, "4D: moving splat from camera videos", True):
            return
        # 1. scene
        ui.label("1. Scene")
        _, self.videos = ui.input_text_with_hint("Camera videos", "folder with one video per camera", self.videos)
        ui.same_line()
        if ui.button("Browse##vids"):
            p = lf.ui.open_folder_dialog("Folder of camera videos", self.videos)
            if p:
                self.videos = p
        _, self.walk = ui.input_text_with_hint("Walkaround video", "optional", self.walk)
        ui.same_line()
        if ui.button("Browse##walk"):
            p = lf.ui.open_video_file_dialog()
            if p:
                self.walk = p
        _, self.prep_seconds = ui.input_float("Clip length (s)", self.prep_seconds, 1.0, 5.0, "%.1f")
        _, self.prep_start = ui.input_float("Start at (s)", self.prep_start, 1.0, 10.0, "%.1f")
        has_check = bool(self.scene) and (core.Path(self.scene) / "sync_check.jpg").exists()
        if has_check or self.clap:
            _, self.clap = ui.input_text_with_hint("Clap times", "only if the sync check is off", self.clap)
        try:
            busy = lf.get_scene().node_count() > 0
        except Exception:  # noqa: BLE001
            busy = False
        if busy:
            ui.text_disabled("Set up scene needs an empty window: File > New Project first.")
        if ui.button_styled("Set up scene", "primary", (-1, 0)):
            sync = "events" if self.clap.strip() else "auto"
            r = self._act(core.prepare_4d, self.videos, "", self.walk, self.prep_seconds, 30.0, self.prep_start,
                          1280, "", sync, 7000, "", self.clap.strip(),
                          ok="Setting up: watch the job below. The still scene trains in the viewport at the end.")
            if r.get("success"):
                self.scene = r["out"]
        if self.scene:
            ui.text_disabled(f"Scene: {core.Path(self.scene).name}")
            with ui.row() as row:
                if has_check and row.button("Open sync check"):
                    self._act(_open_path, core.Path(self.scene) / "sync_check.jpg")
                if row.button("Change scene"):
                    p = lf.ui.open_folder_dialog("Scene folder", self.scene)
                    if p:
                        self.scene = p

        # 2. boxes
        ui.separator()
        ui.label("2. Box what moves")
        saved = self._boxes()
        ui.text_disabled(f"Saved: {', '.join(b.get('name', '') for b in saved)}" if saved else
                         "No box yet: Show scene, Add box, fit it around what moves, Save boxes.")
        with ui.row() as row:
            if row.button("Show scene"):
                if self._window_busy():
                    self.msg = "Wait: this window is training. Boxes can be drawn once the job says spacetime training."
                else:
                    self._act(core.focus_guide, self.scene, "auto", self._moments(),
                              ok=lambda r: "Shown" + (f", with {', '.join(r['boxes_restored'])}" if r.get(
                                  "boxes_restored") else "") + ". Next: Add box, or select a box and adjust it.")
            if row.button("Add box"):
                if self._window_busy():
                    self.msg = "Wait: this window is training. Boxes can be drawn once the job says spacetime training."
                else:
                    self._act(core.add_focus_box, job_dir=self.scene,
                              ok=lambda r: f"{r['box']} added. Select it in the scene list, fit it around what "
                                           "moves, then Save boxes.")
            if row.button("Save boxes"):
                running = any(j.state == "running" and "4DGS" in j.title for j in core.JOBS)
                self._act(core.save_focus_boxes, str(core.Path(self.scene) / "focus_boxes.json") if self.scene else "",
                          ok=lambda r: f"Saved {', '.join(r['boxes'])}." + (
                              " The running training switches to them within a minute." if running
                              else " Next: Train 4D."))

        # 3. train
        ui.separator()
        ui.label("3. Train")
        if ui.button_styled("Train 4D", "primary", (-1, 0)):
            if not self.scene:
                self.msg = "Error: set up a scene first (1. Scene)."
            elif not saved:
                self.msg = "Error: draw a box first (2. Box what moves)."
            else:
                self._act(core.train_4d, self.scene, f"{core.Path(self.scene).name}_focus", 0, "focus",
                          focus_boxes=str(core.Path(self.scene) / "focus_boxes.json"),
                          ok="Training: watch the job below and the External training tab.")

        # 4. watch: found on disk, so it is still here after Clear finished or a restart
        ui.separator()
        ui.label("4. Watch")
        if time.time() - self._seqs_at > 5:
            self.seqs, self._seqs_at = core.trained_sequences(), time.time()
        latest = self.seqs[0] if self.seqs else ""
        if latest:
            ui.text_wrapped(f"Latest: {latest}")
        else:
            ui.text_disabled("No trained clip yet. When Train 4D is done, it shows here.")
        with ui.row() as row:
            if latest and row.button("Play latest"):
                self._act(core.load_sequence, latest, ok="Playing in the sequencer: press play, orbit, zoom.")
            if row.button("Load sequence"):
                p = lf.ui.open_folder_dialog("A trained clip: its folder, its sequence folder or a snapshot",
                                             latest or core.settings()["runs"])
                if p:
                    self._act(core.load_sequence, p, ok=lambda r: f"Playing {r['directory']} in the sequencer.")
            if latest and row.button("Open folder"):
                self._act(_open_path, latest)
            if latest and row.button("Copy path"):
                lf.ui.set_clipboard_text(latest)
                self.msg = f"Copied: {latest}"
        self._message(ui)

    # ------------------------------------------------------------------ jobs
    def _draw_jobs(self, ui):
        ui.separator()
        ui.heading("Jobs")
        if not core.JOBS:
            ui.text_disabled("Nothing running.")
        for j in reversed(core.JOBS[-6:]):
            i = j.info()
            ui.label(f"{i['title']}  [{i['state']}]  {i['minutes']} min")
            ui.progress_bar(i["progress"], f"{i['stage']} {int(i['progress'] * 100)}%")
            if i["detail"]:
                if i["state"] == "failed":
                    ui.text_wrapped(i["detail"][-400:])
                elif i["state"] == "done":
                    ui.text_wrapped(i["detail"])              # e.g. the full "Saved to <folder>"
                else:
                    d = i["detail"]
                    ui.text_disabled(d if len(d) <= 110 else "..." + d[-110:].split(" ", 1)[-1])
            kind = getattr(j, "kind", "")
            is4d = "4DGS" in i["title"]
            with ui.row() as row:
                if i["state"] == "running" and row.button(f"Stop##{i['id']}"):
                    j.stop()
                if i["state"] == "done" and is4d and row.button(f"Play result##{i['id']}"):
                    run = _run_dir(i["title"])
                    self._act(core.load_sequence, str(run), ok="Playing in the sequencer: press play, orbit, zoom.")
                if i["state"] == "done" and is4d:
                    snaps = _run_dir(i["title"]) / "snapshots"
                    for snap in sorted(snaps.glob("step_*")) if snaps.is_dir() else []:
                        step = int(snap.name.split("_")[-1])
                        if row.button(f"Play step {step:,}##{i['id']}{step}"):
                            self._act(core.load_sequence, str(snap), ok=f"Playing the clip as it was at step {step:,}.")
                if i["state"] == "done" and (is4d or kind == "3dgs") and row.button(f"Render pan##{i['id']}"):
                    src = j.link if kind == "3dgs" else str(_run_dir(i["title"]))
                    self._act(bridge.render_pan, src, ok=lambda r: f"Pan video started from this view: {r['video']}")
                if i["state"] == "done" and getattr(j, "output", "") and row.button(f"Open video##{i['id']}"):
                    self._act(_open_path, j.output)
        if any(j.state not in ("running", "queued") for j in core.JOBS):
            if ui.button("Clear finished"):
                core.clear_finished()
        if any(j.state == "running" for j in core.JOBS):
            lf.ui.request_redraw(1.0)
