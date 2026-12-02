"""SplatPipe panel: start 4DGS training with every setting as a control, follow every job, watch it live."""
import os
import time

import lichtfeld as lf

from . import bridge, core

RECIPES = ["v8lean", "v8fast", "v8", "v7"]
STAGES = ["both", "moments", "spacetime"]
FIND_BY = ["auto", "cameras", "splats"]


# hover help for every control, by label (the part before "##")
TIPS = {
    "Settings (tools)": "Where SplatPipe finds its tools. Check setup tells you what's missing.",
    "Python": "A python.exe that has torch, gsplat and CUDA. Installed from the store, this is the plugin's own "
              ".venv; set it only if you use another environment.",
    "Runs folder": "Where every scene and training run is written. Use a fast local drive: a 10-second clip writes "
                   "tens of GB.",
    "ffmpeg": "ffmpeg.exe used to read the videos. Empty = the ffmpeg on your PATH.",
    "COLMAP": "colmap.exe used to solve where the cameras are. Empty = the colmap on your PATH. A CUDA build is "
              "much faster.",
    "Save settings": "Save the four tool settings above (kept in the plugin's settings.json).",
    "Check setup": "Test the Python (torch + gsplat + CUDA), ffmpeg, COLMAP and the runs folder, and show the result.",
    "1. Scene setup (from camera videos)": "Step 1: turn camera videos into a scene SplatPipe can train: frames, a "
                                           "camera solve and a starting splat.",
    "Camera videos": "A folder with one video per camera, all filming the same moment (1-30 cameras). Only the "
                     "cameras go in this folder.",
    "Walkaround video": "Optional: a slow walk around the still scene with one camera (nothing moving). Gives the "
                        "background many more angles. Needed for 1-5 cameras. Keep it outside the camera folder.",
    "Scene name": "Name of the scene folder in the runs folder. Empty = <camera folder>_scene.",
    "Clip length (s)": "How many seconds of the videos to use. Start with 3 s to test, then 10 s.",
    "Start at (s)": "Where in the videos the clip starts, in seconds.",
    "Held-out camera": "Optional: one camera file (e.g. cam00.mp4) kept out of training, to check quality on a view "
                       "the trainer never saw.",
    "Sync": "How the cameras are lined up in time. auto tries timestamps, then the soundtrack, then motion. "
            "none = they already start on the same frame.",
    "Starting splat steps": "Training steps for the starting splat (the still scene) in this window. 2,000-7,000.",
    "Set up scene": "Run step 1. Needs an empty LichtFeld window (File > New first if something is loaded). Takes a "
                    "few minutes; the starting splat trains live here.",
    "Scene job": "The scene folder from step 1 (it has rig.json). Filled in for you after Set up scene.",
    "Run name": "Name for this training run. Empty = <scene>_<recipe>. Use a new name to keep earlier runs.",
    "Moments folder": "Where the LichtFeld moments go (or come from when Stages = 4D only). Empty = <run name>_moments.",
    "Seconds": "Clip length to train; same as the scene's clip length.",
    "Recipe": "Trainer settings. v8 lean is the fast default.",
    "Stages": "both = LichtFeld moments then 4D. Moments only, then 4D only, lets you set the focus box in between.",
    "Speed": "Settings that decide how long training takes.",
    "4D steps": "Steps of the 4D (spacetime) training. 7,000 is a good default; 0 = the recipe's own.",
    "Steps per moment": "LichtFeld training steps for every moment (frame) of the clip. Fewer = faster moments. 300.",
    "Base splats": "Size of the starting splat. Every moment trains all of these splats, so fewer = faster moments. "
                   "200,000 works well.",
    "Trim base to": "Shrink the scene's starting splat to Base splats now, keeping the most visible ones. The "
                    "original is kept next to it.",
    "Focus box": "A box around what moves (the actor, what they hold, a pet): spare splats and focus steps go there.",
    "Train with focus boxes": "Use the saved focus boxes in the 4D training.",
    "Find the box by": "cameras: where the real videos change in nearly every camera (best for fixed cameras). "
                       "splats: splats that travel in the LichtFeld moments. auto picks for you.",
    "Box margin": "Extra room around the found motion, as a share of the box size, so arms and hands stay inside.",
    "Auto box: where it moves most": "Find the box from the trained LichtFeld moments and place it in the scene "
                                     "(orange) so you can check or adjust it.",
    "Guide": "What to show here as a guide for drawing boxes. camera-solve points: the scene's point cloud, ready "
             "right after Set up scene. starting splat: the still scene as splats. a trained moment: the subject "
             "mid-motion (after the LichtFeld moments). auto: the best one that exists. All share training's "
             "coordinates, so a box drawn on any of them lands in the right place.",
    "Show guide": "Show the chosen guide in the viewport. Orbit around it to see where the subject is, then Add box.",
    "Clear guide": "Remove the guide from the scene. Your boxes stay.",
    "Add box": "Add a box (orange corners + crop box) in the middle of the guide (shows the camera-solve points "
               "first if nothing is shown). Select 'Focus N' in the scene list and move/resize its crop box over "
               "the subject, from at least two viewing angles.",
    "Save boxes": "Save every 'Focus N' box to <scene job>/focus_boxes.json for training. Save again after every "
                  "change.",
    "Motion only inside the box": "Only splats inside the box get moving copies, so the subject gets many more of "
                                  "them for the same splat count.",
    "Moving if it travels (share of scene)": "Without box-only motion: how far a splat must travel (share of the "
                                             "scene) to count as moving.",
    "Copy overlap": "How long each moving copy stays visible, as a share of the gap to the next one. 0.6 keeps fast "
                    "arms from turning see-through between copies.",
    "Keep the subject solid (no opacity penalty in the box)": "Inside the box, splats aren't pushed toward "
                                                              "transparency, so the subject stays solid.",
    "Box preference": "Freed splats land in the box this many times as often as elsewhere. 2 is a good balance; "
                      "higher piles splats up and slows training.",
    "Focus share": "Share of training steps that draw only the box instead of the whole picture.",
    "Focus from step 1 (also the half-size first part)": "Focus steps from the first step, not only in the "
                                                         "full-size second half.",
    "Train 4DGS": "Start training with everything above. Watch it in External training.",
    "Clear finished": "Remove finished and failed jobs from this list (their logs stay on disk).",
    "Stop": "Stop this job.",
    "Watch": "Show this job's live training in External training.",
    "Play result": "Load the finished 4D splat into the sequencer: orbit, zoom and scrub.",
    "Browse": "Pick it with a file browser.",
    "Clear": "Remove the walkaround video.",
    "OK": "Hide this message. The failed job and its log stay in the Jobs list.",
    # 3D route: a video solved in the SplatPipe app, trained here
    "3D: train a scene solved in the SplatPipe app": "One video to one splat. The SplatPipe app pulls sharp frames "
        "and solves the cameras; this window trains, edits and renders. The SplatPipe app shows the same training "
        "live, and the finished splat goes back to it.",
    "Solved scene": "Scenes the SplatPipe app has solved (frames + camera positions), newest first. The numbers are "
                    "pictures placed by the camera solve / sharp frames taken.",
    "Refresh": "Look for newly solved scenes in the SplatPipe results folder.",
    "Other folder": "Pick any COLMAP dataset folder (it holds images/ and sparse/0/) instead of a SplatPipe scene.",
    "Use the list": "Go back to the scenes the SplatPipe app solved.",
    "Training steps": "How long LichtFeld trains. 30,000 is LichtFeld's standard and gives a sharp splat; 7,000 is a "
                      "quick preview; 100,000 for a large room. The refine schedule scales with it.",
    "Snapshots at": "Steps at which the splat is also saved, e.g. 10000,20000. auto = at 1/4, 1/2 and 3/4 of the "
                    "steps. none = only the finished splat.",
    "Hold out pictures for scoring": "Keep some pictures out of training and score the splat against them (PSNR). "
                                     "Turn off for a final build so every picture is used.",
    "Open in LichtFeld": "Load the scene into this window and stop there: check or change the Training tab, then "
                         "press Start Training. The SplatPipe app follows it from the moment you start.",
    "Train 3DGS": "Load the scene into this window and start training right away with the settings above. Pause or "
                  "stop it in the Training tab; whatever it has reached is saved and sent back to SplatPipe.",
    "Save snapshot now": "Save the splat as it is right now into the scene's lichtfeld/snapshots folder, without "
                         "stopping training.",
    "Render pan": "Make a pan video of the finished splat, starting from the current view: frame a good view "
                  "first. The video is written next to the splat.",
    "Show files": "Open the folder with the finished splat, snapshots, previews and the training log.",
    "Open video": "Play the finished pan video.",
    "SplatPipe results": "The SplatPipe app's results folder (ComfyUI/output/splatpipe). Empty = found "
                         "automatically.",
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
    """Wraps the panel's ui: after every control, its hover help from TIPS."""
    WIDGETS = {"button", "button_styled", "checkbox", "combo", "input_int", "input_float", "slider_float",
               "input_text_with_hint", "collapsing_header"}

    def __init__(self, ui):
        self._ui = ui

    def __getattr__(self, name):
        fn = getattr(self._ui, name)
        if name == "row":
            return lambda *a, **k: _TippedRow(fn(*a, **k))
        if name not in self.WIDGETS:
            return fn

        def call(*a, **k):
            out = fn(*a, **k)
            label = str(a[0]).split("##")[0] if a else ""
            tip = TIPS.get(label) or next((v for key, v in TIPS.items() if label.startswith(key)), None)
            if tip and self._ui.is_item_hovered():
                self._ui.set_tooltip(tip)
            return out
        return call


class _TippedRow:
    """`with ui.row() as row:` keeps working, and the row's buttons get their hover help too."""

    def __init__(self, cm):
        self._cm = cm

    def __enter__(self):
        return _Tipped(self._cm.__enter__())

    def __exit__(self, *exc):
        return self._cm.__exit__(*exc)



def _tip(ui, text):
    if ui.is_item_hovered():
        ui.set_tooltip(text)


class SplatPipePanel(lf.ui.Panel):
    id = "splatpipe.panel"
    label = "SplatPipe"
    space = lf.ui.PanelSpace.MAIN_PANEL_TAB
    order = 60

    def __init__(self):
        self.job_dir = ""
        self.name = ""
        self.moments = ""
        self.seconds = 3.0
        self.recipe = 0
        self.stage = 0
        self.steps = 7000              # 4D (spacetime) training steps; 0 = the recipe's own
        self.moment_iters = 300        # LichtFeld steps per moment
        self.base_keep = 200000        # starting splat size for the moments
        self.msg = ""
        # focus box
        self.use_boxes = True
        self.boxes_file = ""
        self.find_by = 0
        self.box_pad = 0.25
        self.box_only = True           # only splats inside the box get moving copies (--move-min 1.0)
        self.move_min = 0.01           # when not box-only: how far a splat must travel to count as moving
        self.warm_life = 0.6           # copy overlap
        self.box_solid = True
        self.box_boost = 2.0
        self.focus_share = 0.5
        self.focus_from_start = True
        self.time_offsets = False      # learn a timing correction per camera (cameras not genlocked)
        # scene setup (prepare_4d)
        self.videos = ""
        self.walk = ""
        self.scene_name = ""
        self.prep_seconds = 3.0
        self.prep_start = 0.0
        self.held_out = ""
        self.sync = 0
        self.base_steps = 7000
        st = core.settings()
        self.set_python, self.set_runs = st["python"], st["runs"]
        self.set_ffmpeg, self.set_colmap = st["ffmpeg"], st["colmap"]
        self.setup = None
        self.guide = 0                 # focus-box guide: auto / points / base / moment
        self.err = False
        # 3D route (SplatPipe app -> this window)
        self.scenes, self._scenes_at, self.scene_idx, self.custom_ds = [], 0.0, 0, ""
        self.steps3d, self.snaps3d, self.holdout = 30000, "auto", True
        self.set_results = st.get("splatpipe_results", "")
        self._set_open = {}            # section label -> open/closed on the next frame
        self._hdr = {}                 # section label -> (id generation, forced state)

    def open_section(self, label, is_open=True):
        """Open (or close) a collapsible section on the next frame, e.g. Settings when a tool is missing."""
        self._set_open[label] = is_open

    def _header(self, ui, label, default_open):
        """A collapsible section that open_section can open/close: LichtFeld's panels only take default_open when a
        header is first made, so a request gives the header a fresh id (same visible label) with the wanted state."""
        gen, want = self._hdr.get(label, (0, None))
        if label in self._set_open:
            gen, want = gen + 1, self._set_open.pop(label)
            self._hdr[label] = (gen, want)
        return ui.collapsing_header(f"{label}##{gen}" if gen else label,
                                    default_open=default_open if want is None else want)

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
            if any(w in self.msg.lower() for w in ("python", "colmap", "ffmpeg", "settings", "torch", "gsplat")):
                self.open_section("Settings (tools)")        # a tool problem: show where to fix it
        elif ok:
            self.msg = ok(r) if callable(ok) else ok
        return r

    # ------------------------------------------------------------------ helpers
    def _moments_dir(self):
        if self.moments:
            return self.moments
        if not self.job_dir:
            return ""
        name = self.name or f"{core.Path(self.job_dir).name}_{RECIPES[self.recipe]}"
        return str(core.Path(core.settings()["runs"]) / f"{name}_moments")

    def _extra(self):
        f = []
        if self.use_boxes and self.boxes_file:
            f += ["--move-min", "1.0" if self.box_only else f"{self.move_min:g}",
                  "--warm-life", f"{self.warm_life:g}", "--box-boost", f"{self.box_boost:g}",
                  "--focus-share", f"{self.focus_share:g}"]
            if self.box_solid:
                f.append("--box-solid")
            if self.focus_from_start:
                f.append("--focus-coarse")
        else:
            f += ["--move-min", f"{self.move_min:g}", "--warm-life", f"{self.warm_life:g}"]
        if self.time_offsets:
            f.append("--time-offsets")
        return " ".join(f)

    # ------------------------------------------------------------------ 3D route
    def _dataset(self):
        if self.custom_ds:
            return self.custom_ds
        if self.scenes:
            return self.scenes[min(self.scene_idx, len(self.scenes) - 1)]["dataset"]
        return ""

    def _draw_3d(self, ui):
        if not self._header(ui, "3D: train a scene solved in the SplatPipe app", True):
            return
        ui.text_disabled("The SplatPipe app pulls sharp frames from your video and solves the cameras. Train the "
                         "scene here: the SplatPipe app shows the same training live, and the finished splat goes "
                         "back to it.")
        if time.time() - self._scenes_at > 5:
            try:
                self.scenes = bridge.solved_scenes()
            except Exception as e:  # noqa: BLE001
                self.scenes, self.msg = [], f"Error: could not read the SplatPipe results: {e}"
            self._scenes_at = time.time()
        if self.custom_ds:
            ui.text_wrapped(f"Dataset: {self.custom_ds}")
            if ui.button("Use the list##3d"):
                self.custom_ds = ""
        elif self.scenes:
            def label(sc):
                placed = f"{sc['placed']}/{sc['frames']} placed" if sc.get("placed") is not None else "solved"
                st = sc.get("status") or {}
                state = f", {_STATE_WORDS.get(st.get('state'), st.get('state'))}" if st else ""
                return f"{sc['name']} ({placed}{state})"
            self.scene_idx = min(self.scene_idx, len(self.scenes) - 1)
            _, self.scene_idx = ui.combo("Solved scene", self.scene_idx, [label(sc) for sc in self.scenes])
        else:
            where = bridge.results_dir()
            ui.text_wrapped("No solved scenes yet" + (f" in {where}" if where else " (SplatPipe results folder not "
                            "found: set it under Settings (tools))") + ". In the SplatPipe app, run the workflow "
                            "SplatPipe 3D -> LichtFeld, or pick a COLMAP dataset with Other folder.")
        with ui.row() as row:
            if row.button("Refresh##3d"):
                self._scenes_at = 0.0
            if row.button("Other folder##3d"):
                p = lf.ui.open_folder_dialog("COLMAP dataset (images + sparse/0)", self._dataset())
                if p:
                    self.custom_ds = p

        ds = self._dataset()
        st = bridge.link_status(ds) if ds else None
        live = bool(st) and st.get("state") in bridge.LIVE
        _, self.steps3d = ui.input_int("Training steps", self.steps3d, 1000, 10000)
        _, self.snaps3d = ui.input_text_with_hint("Snapshots at", "auto, none, or e.g. 10000,20000", self.snaps3d)
        _, self.holdout = ui.checkbox("Hold out pictures for scoring", self.holdout)
        if ds and not live:
            if ui.button_styled("Train 3DGS##3d", "primary", (-1, 0)):
                self._act(bridge.train_3d, ds, True, int(self.steps3d), self.snaps3d, self.holdout,
                          ok=lambda r: "training starts in this window; the SplatPipe app shows it live too")
            if ui.button("Open in LichtFeld##3d", (-1, 0)):
                self._act(bridge.train_3d, ds, False, int(self.steps3d), self.snaps3d, self.holdout,
                          ok=lambda r: "opening the scene: check the Training tab, then press Start Training")
        if st:
            word = _STATE_WORDS.get(st.get("state"), st.get("state", ""))
            step, mx = int(st.get("step") or 0), int(st.get("max_steps") or 0)
            line = word
            if st.get("state") in ("training", "paused", "saving", "done") and mx:
                line += f": step {step:,} of {mx:,}"
            if st.get("splats"):
                line += f", {int(st['splats']):,} splats"
            if st.get("state") == "training" and st.get("eta_min") is not None:
                line += f", about {st['eta_min']:g} min left"
            ui.label(line)
            if live and mx:
                ui.progress_bar(min(1.0, step / mx), f"{int(100 * step / mx)}%")
            if st.get("message"):
                if st.get("state") in ("failed", "interrupted"):
                    ui.text_wrapped(st["message"])
                else:
                    ui.text_disabled(st["message"])
            with ui.row() as row:
                if st.get("state") in ("training", "paused") and row.button("Save snapshot now##3d"):
                    self._act(bridge.snapshot_now, ds, ok=lambda r: r["message"])
                if st.get("state") == "done" and row.button("Render pan##3d"):
                    self._act(bridge.render_pan, str(bridge.link_dir(ds)),
                              ok=lambda r: f"pan video started from this view: {r['video']}")
                if row.button("Show files##3d"):
                    self._act(_open_path, bridge.link_dir(ds))
            if st.get("state") == "waiting":
                ui.text_wrapped("Next: the Training tab > Start Training.")
            if live:
                lf.ui.request_redraw(1.0)

    # ------------------------------------------------------------------ draw
    def draw(self, ui):
        try:
            self._draw(_Tipped(ui))
        except Exception as e:  # noqa: BLE001
            ui.text_wrapped(f"SplatPipe panel error: {type(e).__name__}: {e} (details in the LichtFeld log)")
            if getattr(self, "_logged", None) != str(e):
                self._logged = str(e)
                import traceback
                lf.log.error("SplatPipe panel: " + traceback.format_exc())

    def _draw(self, ui):
        failed = [j for j in core.JOBS if j.state == "failed"]
        if failed and getattr(self, "_seen_fail", None) != failed[-1].id:
            ui.text_wrapped(f"FAILED: {failed[-1].title}: {failed[-1].detail}")
            if ui.button("OK##failseen"):
                self._seen_fail = failed[-1].id
        ui.heading("SplatPipe")
        self._draw_3d(ui)
        ui.separator()
        ui.heading("4DGS: moving splats from 1-30 cameras")
        ui.text_disabled("LichtFeld moments, then the SplatPipe 4D (spacetime) trainer. Both show live in External "
                         "training.")
        if self._header(ui, "1. Scene setup (from camera videos)", not self.job_dir):
            ui.text_disabled("A folder with one video per camera, all filming the same moment (1-30 cameras). Optional: a "
                             "walkaround video of the still scene (needed for 1-5 cameras). Syncs, extracts frames, "
                             "solves the cameras (COLMAP) and trains the starting splat here in LichtFeld.")
            _, self.videos = ui.input_text_with_hint("Camera videos", "folder of videos (cam01.mp4, cam02.mp4, ...)",
                                                     self.videos)
            ui.same_line()
            if ui.button("Browse##vids"):
                p = lf.ui.open_folder_dialog("Folder of camera videos", self.videos)
                if p:
                    self.videos = p
            _, self.walk = ui.input_text_with_hint("Walkaround video", "optional: a slow walk around the still scene",
                                                   self.walk)
            ui.same_line()
            if ui.button("Browse##walk"):
                p = lf.ui.open_video_file_dialog()
                if p:
                    self.walk = p
            if self.walk:
                ui.same_line()
                if ui.button("Clear##walk"):
                    self.walk = ""
            _, self.scene_name = ui.input_text_with_hint("Scene name", "default: <videos folder>_scene", self.scene_name)
            _, self.prep_seconds = ui.input_float("Clip length (s)", self.prep_seconds, 1.0, 5.0, "%.1f")
            _, self.prep_start = ui.input_float("Start at (s)", self.prep_start, 1.0, 10.0, "%.1f")
            _, self.held_out = ui.input_text_with_hint("Held-out camera", "optional: e.g. cam00.mp4 (kept for scoring, "
                                                       "not trained)", self.held_out)
            _, self.sync = ui.combo("Sync", self.sync, ["auto (timestamps, then audio, then motion)", "timestamps",
                                                        "audio", "motion", "none (already in sync)"])
            _, self.base_steps = ui.input_int("Starting splat steps", self.base_steps, 1000, 5000)
            try:
                busy = lf.get_scene().node_count() > 0
            except Exception:  # noqa: BLE001
                busy = False
            if busy:
                ui.text_wrapped("Note: the LichtFeld window has something loaded. The starting splat needs an empty "
                                "window: use File > New (save first if you need it), then Set up scene.")
            if ui.button_styled("Set up scene", "primary", (-1, 0)):
                out = str(core.Path(core.settings()["runs"]) / self.scene_name) if self.scene_name else ""
                r = self._act(core.prepare_4d, self.videos, out, self.walk, self.prep_seconds, 30.0, self.prep_start,
                              1280, self.held_out, ["auto", "timestamps", "audio", "motion", "none"][self.sync],
                              int(self.base_steps),
                              ok=lambda r: f"started {r['job']}: scene setup -> {r['out']} (then train below)")
                if r.get("success"):
                    self.job_dir, self.seconds = r["out"], self.prep_seconds
        ui.separator()
        ui.heading("2. Train")
        _, self.job_dir = ui.input_text_with_hint("Scene job", "multi-camera scene folder (has rig.json)", self.job_dir)
        ui.same_line()
        if ui.button("Browse##job"):
            p = lf.ui.open_folder_dialog("SplatPipe scene job", self.job_dir)
            if p:
                self.job_dir = p
        _, self.name = ui.input_text_with_hint("Run name", "default: <scene>_<recipe>", self.name)
        _, self.moments = ui.input_text_with_hint("Moments folder", "default: <run name>_moments (reused if it "
                                                  "exists and Stages = 4D only)", self.moments)
        _, self.seconds = ui.input_float("Seconds", self.seconds, 1.0, 5.0, "%.1f")
        _, self.recipe = ui.combo("Recipe", self.recipe, ["v8 lean (coarse-to-fine, half the pictures)",
                                                          "v8 fast (4 cameras/step, 1/4 steps)",
                                                          "v8 (motion warm-up + fast frames)", "v7 (website recipe)"])
        _, self.stage = ui.combo("Stages", self.stage, ["both", "LichtFeld moments only", "4D (spacetime) only"])

        if self._header(ui, "Settings (tools)", not core.settings()["python"]):
            ui.text_disabled("SplatPipe runs its trainers in a Python with torch + gsplat (CUDA). Installed from the "
                             "store, that's the plugin's own .venv. ffmpeg and COLMAP come from PATH unless set here.")
            _, self.set_python = ui.input_text_with_hint("Python", "python.exe with torch + gsplat", self.set_python)
            _, self.set_runs = ui.input_text_with_hint("Runs folder", "where training writes (a fast drive)",
                                                       self.set_runs)
            _, self.set_ffmpeg = ui.input_text_with_hint("ffmpeg", "empty = ffmpeg on PATH", self.set_ffmpeg)
            _, self.set_colmap = ui.input_text_with_hint("COLMAP", "empty = colmap on PATH", self.set_colmap)
            _, self.set_results = ui.input_text_with_hint("SplatPipe results", "empty = found automatically: "
                                                          f"{bridge.results_dir() or 'not found'}", self.set_results)
            with ui.row() as row:
                if row.button("Save settings"):
                    core.save_settings(python=self.set_python, runs=self.set_runs, ffmpeg=self.set_ffmpeg,
                                       colmap=self.set_colmap, splatpipe_results=self.set_results)
                    bridge.write_beacon()
                    self._scenes_at = 0.0
                    self.msg = "settings saved"
                if row.button("Check setup"):
                    self.setup = core.check_setup()
                    c = self.setup
                    ok = c["python_ok"] and c["torch_gsplat_cuda"] and "not found" not in (c["ffmpeg"] + c["colmap"])
                    self.msg = "setup ok" if ok else "Error: setup incomplete: see the lines under Check setup"
            if self.setup:
                c = self.setup
                ui.text_disabled(f"Python: {c['python']} ({'ok' if c['python_ok'] else 'missing'}), torch + gsplat + "
                                 f"CUDA: {'ok' if c['torch_gsplat_cuda'] else 'NOT ready'}")
                ui.text_disabled(f"ffmpeg: {c['ffmpeg']} | COLMAP: {c['colmap']} | runs: {c['runs']}")
                ui.text_disabled(f"LichtFeld (for the moments): {c.get('lichtfeld', '?')}")

        if self._header(ui, "Speed", True):
            _, self.steps = ui.input_int("4D steps", self.steps, 500, 5000)
            _tip(ui, "Spacetime training steps. 0 = the recipe's own (v8 lean: 3,750 for 3 s, 10,000 for 10 s).")
            _, self.moment_iters = ui.input_int("Steps per moment", self.moment_iters, 50, 500)
            _tip(ui, "LichtFeld steps for each moment (LichtFeld's own default here is 500). Fewer = faster moments.")
            base_n = core.base_count(self.job_dir) if self.job_dir else 0
            _, self.base_keep = ui.input_int("Base splats", self.base_keep, 10000, 100000)
            _tip(ui, "Each LichtFeld moment trains every splat of the starting splat: fewer = faster moments.")
            if ui.button(f"Trim base to {self.base_keep:,} (now {base_n:,})##trim", (-1, 0)):
                self._act(core.trim_base, self.job_dir, self.base_keep, ok=lambda r: r.get("message", "trimmed"))

        if self._header(ui, "Focus box", True):
            ui.text_disabled("A box around the subject (actor, what he handles, a dog): spare splats move there and "
                             "training draws just the box in its focus steps. Same steps, same splat count.")
            _, self.use_boxes = ui.checkbox("Train with focus boxes", self.use_boxes)
            _, self.find_by = ui.combo("Find the box by", self.find_by,
                                       ["auto", "cameras (where the videos change; side-by-side rigs)",
                                        "splats (splats that travel)"])
            _, self.box_pad = ui.slider_float("Box margin", self.box_pad, 0.0, 0.6)
            _, self.guide = ui.combo("Guide", self.guide, ["auto (best available)",
                                                         "camera-solve points (right after Set up scene)",
                                                         "starting splat", "a trained moment"])
            with ui.row() as row:
                if row.button("Show guide"):
                    self._act(core.focus_guide, self.job_dir, core.GUIDES[self.guide], self._moments_dir(),
                              ok=lambda r: f"guide shown: {core.guide_info() or r.get('shown', '')}. Orbit to find "
                                           "the subject, then Add box")
                if row.button("Clear guide"):
                    self._act(core.clear_guide, ok="guide removed (boxes kept)")
            if core.guide_info():
                ui.text_disabled(f"guide: {core.guide_info()}")
            with ui.row() as row:
                if row.button("Add box"):
                    self._act(core.add_focus_box, job_dir=self.job_dir,
                              ok=lambda r: f"{r['box']} added: select it in the scene list and move/resize its crop "
                                           "box over the subject, then Save boxes")
                if row.button("Save boxes"):
                    out = core.Path(self.job_dir) / "focus_boxes.json" if self.job_dir else ""
                    r = self._act(core.save_focus_boxes, str(out) if out else "",
                                  ok=lambda r: f"saved {len(r['boxes'])} box(es) to {r['file']}")
                    if r.get("success"):
                        self.boxes_file, self.use_boxes = r["file"], True
            if ui.button("Auto box: where it moves most", (-1, 0)):
                out = core.Path(self.job_dir) / "focus_boxes.json" if self.job_dir else ""
                r = self._act(core.auto_focus_box, self._moments_dir(), str(out), FIND_BY[self.find_by],
                              self.box_pad, job_dir=self.job_dir,
                              ok=lambda r: f"{r['box']} placed around the motion; check it, adjust, then Save boxes")
                if r.get("success"):
                    self.boxes_file, self.use_boxes = r["file"], True
            if not self.boxes_file and self.job_dir and (core.Path(self.job_dir) / "focus_boxes.json").exists():
                self.boxes_file = str(core.Path(self.job_dir) / "focus_boxes.json")
            ui.text_disabled(f"boxes: {self.boxes_file or 'none yet'}")
            _, self.box_only = ui.checkbox("Motion only inside the box", self.box_only)
            _tip(ui, "Only splats inside the box get moving copies, so the budget gives the subject many more copies "
                     "(--move-min 1.0). Off: anything that travels farther than 'Moving if it travels' moves.")
            if not self.box_only:
                _, self.move_min = ui.slider_float("Moving if it travels (share of scene)", self.move_min, 0.0, 0.05)
            _, self.warm_life = ui.slider_float("Copy overlap", self.warm_life, 0.42, 0.9)
            _tip(ui, "How long each moving copy stays visible, as a share of the gap to the next copy. 0.42 lets fast "
                     "limbs look see-through between copies; 0.6 overlaps them.")
            _, self.box_solid = ui.checkbox("Keep the subject solid (no opacity penalty in the box)", self.box_solid)
            _, self.box_boost = ui.slider_float("Box preference", self.box_boost, 1.0, 6.0)
            _tip(ui, "Freed splats land in the box this many times as often as elsewhere. High values pile splats "
                     "up and slow training (4 was ~2x slower than 2).")
            _, self.focus_share = ui.slider_float("Focus share", self.focus_share, 0.0, 1.0)
            _tip(ui, "Share of steps that draw only the box instead of the whole picture.")
            _, self.focus_from_start = ui.checkbox("Focus from step 1 (also the half-size first part)",
                                                   self.focus_from_start)

        _, self.time_offsets = ui.checkbox("Learn camera timing", self.time_offsets)
        _tip(ui, "For cameras that weren't started together (phones): the 4D training learns how far each camera's "
                 "frames are off in time, up to half a frame, after scene setup lined them up. Trains one camera per "
                 "step, so it is slower. Leave off for genlocked rigs and datasets.")
        ui.text_disabled(f"4D flags: {self._extra()}")
        if ui.button_styled("Train 4DGS", "primary", (-1, 0)):
            self._act(core.train_4d, self.job_dir, self.name, self.seconds, RECIPES[self.recipe], STAGES[self.stage],
                      iters=int(self.steps), moments_dir=self._moments_dir(), extra=self._extra(),
                      focus_boxes=self.boxes_file if (self.use_boxes and self.boxes_file) else "",
                      moment_iters=int(self.moment_iters),
                      ok=lambda r: f"started {r['job']}: {', '.join(r['stages'])}")
        if self.msg:
            ui.text_wrapped(self.msg)

        ui.separator()
        ui.heading("Jobs")
        if any(j.state not in ("running", "queued") for j in core.JOBS):
            if ui.button("Clear finished"):
                core.clear_finished()
        if not core.JOBS:
            ui.text_disabled("No jobs yet. MCP: plugin_invoke splatpipe.train_4d / splatpipe.status")
        for j in reversed(core.JOBS[-6:]):
            i = j.info()
            ui.label(f"{i['title']}  [{i['state']}]  {i['minutes']} min")
            ui.progress_bar(i["progress"], f"{i['stage']} {int(i['progress'] * 100)}%")
            if i["detail"]:
                if i["state"] == "failed":
                    ui.text_wrapped(i["detail"][-400:])
                else:
                    ui.text_disabled(i["detail"][-110:])
            with ui.row() as row:
                if i["state"] == "running" and row.button(f"Stop##{i['id']}"):
                    j.stop()
                if i["state"] == "done" and "4DGS" in i["title"] and row.button(f"Play result##{i['id']}"):
                    run = i["title"].split("4DGS ", 1)[1].split(" (", 1)[0]
                    self._act(core.load_sequence, str(core.Path(core.settings()["runs"]) / run),
                              ok=f"playing {run} in the sequencer: orbit, zoom, scrub")
                kind = getattr(j, "kind", "")
                if i["state"] == "done" and ("4DGS" in i["title"] or kind == "3dgs") \
                        and row.button(f"Render pan##{i['id']}"):
                    src = j.link if kind == "3dgs" else \
                        str(core.Path(core.settings()["runs"]) / i["title"].split("4DGS ", 1)[1].split(" (", 1)[0])
                    self._act(bridge.render_pan, src, ok=lambda r: f"pan video started from this view: {r['video']}")
                if i["state"] == "done" and getattr(j, "output", "") and row.button(f"Open video##{i['id']}"):
                    self._act(_open_path, j.output)
                if kind != "3dgs" and not getattr(j, "output", "") and row.button(f"Watch##{i['id']}"):
                    label = "spacetime 4D" if "spacetime" in i["stage"] else "4D moments"
                    self._act(core.watch, label, ok=lambda r: f"External training: connecting to {r.get('label') or label}")
        if any(j.state == "running" for j in core.JOBS):
            lf.ui.request_redraw(1.0)
