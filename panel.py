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
    "Walkaround video": "Optional: one camera walked slowly around the still scene. Without one, SplatPipe makes one from the cameras' first pictures.",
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
    "Train 4D": "Train the moving splat with the Recipe in Training settings (default Focus boxes: the whole clip, "
                "concentrated in your boxes). Watch it in External training.",
    # scene settings
    "Scene settings": "How the videos are lined up and turned into pictures. The defaults suit most captures. "
                      "Change one, then press Set up scene again.",
    "Sync": "How the camera videos are lined up in time. Auto: the recording times in the video files if every video "
            "has one, otherwise the sound. Audio: match the sound (a clap, speech or music every camera hears). "
            "Motion: match the movement in the pictures; try it when the sync check shows different poses. "
            "Timestamps: only the recording times in the files. Clap times: you type when one clap happens in each "
            "video. None: the videos already start together.",
    "Frames per second": "Moments taken from each second of video (30 = every frame of 30 fps footage). Lower is "
                         "faster and lighter to train, but the motion is coarser. Clip length x this = the moments "
                         "trained. Default 30.",
    "Picture width (px)": "Width of the pictures taken from the videos. Wider is sharper but slower and uses more GPU "
                          "memory. Default 1280.",
    "Starting splat steps": "Steps spent training the still starting scene at the end of Set up scene. More gives a "
                            "cleaner start and a slower setup. Default 7,000.",
    "Camera solve": "How COLMAP finds where the cameras are. Automatic (recommended): the normal solve, and if it "
                    "misses a camera, the global solve. Normal: COLMAP's usual one-camera-at-a-time solve; best with "
                    "many cameras that see the same things. Loose: accepts a weaker first pair of pictures and adds "
                    "cameras with fewer matches; positions can be less exact. Normal, then loose: retries Loose if "
                    "cameras are missed. Global + guided: solves all cameras together from several moments of each, "
                    "with guided matching; for few cameras that share little of the scene, where one-by-one solving "
                    "misses a camera. It reports how steady the cameras stay between moments.",
    "Solve moments": "Global solve: pictures of each camera, spread over up to 10 s of the video. 0 = automatic: 12. "
                     "More give a steadier layout and a longer solve; with too few the camera layout can change "
                     "from one run to the next.",
    "Allowed camera drift (%)": "Global solve: the cameras do not move, so a camera's solved position should be the "
                                "same in every moment's picture. Setup reports how many of each camera's pictures "
                                "agree, ignores stray ones the solve placed elsewhere, and stops only if a camera's "
                                "typical picture is off by more than this share of the distance between cameras: "
                                "the layout can't then be trusted. Default 25. 0 = never stop.",
    "Convert HDR videos": "HDR video (HLG or PQ, often recorded by phones) looks washed out when read as normal "
                          "video, and the same scene then has different colours in different cameras. On: it is "
                          "converted to normal colour while the pictures are taken (a little slower). Videos that "
                          "are not HDR are left alone.",
    "Features per picture": "How many SIFT features COLMAP looks for in each picture. 0 = COLMAP's own, 8,192. More "
                            "can give more matches between cameras that share little of the scene, but the solve "
                            "takes longer and uses more GPU memory.",
    "Guided matching": "After the first matching, COLMAP matches again using the geometry it found, which can add "
                       "matches between cameras that see the same thing from different sides. Slower. Off by "
                       "default.",
    "Walkaround frames": "How many pictures of the walkaround go into the camera solve. Default 100. With no "
                         "walkaround video, the cameras' first pictures are repeated up to this many.",
    "Walkaround from the cameras": "With no walkaround video: build one from the first picture of every camera, "
                                   "as the Neural 3D Video scenes were set up. Unticked: use 3 moments (start, "
                                   "middle, end) of every camera instead.",
    # training settings
    "Training settings": "How the clip is trained. Parts to run decides what is shown: the moments (LichtFeld trains one "
                         "splat per frame, the recommended frame-by-frame recipe) and/or the 4D training that starts "
                         "from them. The recommended values are already filled in; Reset to recommended puts them back.",
    "Recipe": "The 4D training's recipe (Parts to run: Moments + training, or Training only). Focus boxes: SplatPipe's fast-motion recipe; spends the splats and steps inside your boxes and needs "
              "them (2). Lean: about 1/8 of the steps with 4 cameras per step and coarse-to-fine; a quick first look. "
              "Fast: 1/4 of the steps with 4 cameras per step. Full: every step, with a motion-only warm-up. "
              "Website (v7): the website recipe. Lean, Fast, Full and Website ignore your boxes.\n"
              "Steps for a clip up to 5 s (over 5 s): Focus 30,000 (60,000), Lean 3,750 (10,000), Fast 7,500 "
              "(20,000), Full and Website 30,000 (80,000).",
    "Parts to run": "Moments only (recommended): LichtFeld trains one splat per frame, frame by frame: the best-tested "
                    "recipe, about 7.5 minutes for a 10 s clip (20 cameras, RTX 4060 Ti). Moments + training: then the 4D "
                    "training starts from those moments (a different route: it was built for the starting splat's "
                    "full size, about 200,000 splats, and 300-500 steps per moment, so raise those below when you "
                    "use it). Training only: skip the moments and train from an earlier run's (give "
                    "that run's name in Run name).",
    "Splats per moment": "How many splats LichtFeld trains for every moment (frame). The starting splat is first cut "
                         "to its strongest N, then trained at that size: fewer splats = smaller files and faster. "
                         "Tested on a 10 s clip: 10,000 (recommended) keeps the subject and the action clear with a "
                         "softer background; 30,000 and 20,000 look close to 200,000 with a soft background; 100,000 is "
                         "very close to 200,000; 5,000 starts to smear the subject's face. 0 = the starting splat's own size (about 200,000, "
                         "50 MB per moment).",
    "Recycling": "Lets splats that stopped helping jump to where the picture still has errors, so splats can follow "
                 "fast motion instead of smearing it. Every 25 steps (recommended): the setting the best results "
                 "were made with (splat movement is also 10 times freer). Every 50 steps: the same with fewer "
                 "recycles. Off: splats only nudge a little each moment, the old setting: a fast-moving subject "
                 "smears or vanishes (in our swing test the subject was about 2.8 dB worse than with recycling "
                 "every 50 steps).",
    "Use optical flow": "Before each moment trains, the splats inside your focus box are moved by the motion measured "
                        "between the two photos (optical flow, fitted to one 3D move across the cameras), so training "
                        "starts close to where the subject is now. In our fast-swing test it helped late in the swing. Needs a saved focus "
                        "box (2. Box what moves); without one it is skipped. The flow is measured once per scene "
                        "(about 1 MB per camera per moment, in the scene's flow folder) and reused. Needs OpenCV, "
                        "which the plugin installs.",
    "Fix photo calibration": "On (recommended): LichtFeld's per-photo calibration and exposure corrections are "
                             "switched off while the moments train, so every moment is judged against the photos "
                             "as they are. Off: LichtFeld's own training behaviour.",
    "Run name": "Names this run's folder. Empty = scene name + recipe. The same name reuses that run's trained "
                "moments for the same clip, which skips the slow first part; a new name trains them again.",
    "Training steps": "Steps of the 4D training. 0 = the recipe's own (see the line under Recipe). More steps give "
                      "more detail and a longer run.",
    "Steps per moment": "LichtFeld steps spent on each moment, starting from the previous moment's splat. 200 is "
                        "recommended with 10,000 splats; 100 is faster but the background is a little softer; more "
                        "steps sharpen everything a little and cost time in proportion. With a 4D training after "
                        "the moments, 300 (Focus boxes) or 500 were its settings.",
    "Splat budget": "4D training only: the most splats it may use. 0 = the recipe's own: 150,000 for clips up to 5 s, 600,000 "
                    "for longer. More splats mean more detail, and more GPU memory and time.",
    "Cameras per step": "How many cameras are drawn of the same moment in each training step. 0 = the recipe's own: "
                        "4 for Focus, Lean and Fast, 1 for Full and Website. More cameras give steadier steps, so "
                        "fewer are needed, but use more GPU memory.",
    "Focus share": "Share of the full-size steps that draw only a box around what moves, so the effort goes where "
                   "the motion is (0.5 = half). 0 = the recipe's own: 0.5 for Focus boxes, none for the others. "
                   "With Focus boxes it draws your boxes; for the others it finds the moving area itself.",
    "Motion weight": "Extra weight on the pixels that move in the video (hands, a flame): 4 means they count 5 "
                     "times. 0 = the recipe's own (4). Higher counts moving pixels more against still ones.",
    "Still cost": "A cost on moving, so still things stay still. 0 = the recipe's own (0.005). Higher keeps still "
                  "things still; lower lets splats move more freely.",
    "Snapshot every (steps)": "Also save the clip every N steps, to snapshots/step_N, playable like the final one "
                              "(Play step in Jobs). 0 = the recipe's own: Focus boxes saves at 1/3 and 2/3 of the "
                              "run, the others only the final clip. Each snapshot takes disk space: about 1.6 GB per "
                              "2 s of clip.",
    "Learn camera timing": "For cameras that are not hardware-synced: learns a small timing correction for each "
                           "camera (up to half a moment), starting after 25% of the training. Try it when the sync "
                           "check is slightly off. Off by default.",
    "Delete moments when done": "Delete this run's moments folder once the clip is trained, to save disk (about "
                                "100 MB per moment). Training the same clip again then has to train the moments "
                                "again.",
    "Extra trainer flags": "Any other flags of the 4D trainer, added after everything above, e.g. --coarse 0.6 or "
                           "--focus-pad 64. For advanced use: an unknown flag stops the run as it starts.",
    "Reset to recommended": "Put every training setting back: the moments to the recommended recipe (10,000 splats, "
                            "200 steps, recycling every 25, flow and calibration on) and the 4D training to its "
                            "recipe's own values.",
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
        # scene settings (the defaults suit most captures)
        self.sync_idx, self.fps, self.width, self.base_steps = 0, 30.0, 1280, 7000
        # camera solve (COLMAP): normal thresholds, its own 8192 features (0), plain matching, walkaround built if none
        self.solve_idx, self.max_features, self.guided, self.walk_frames, self.auto_walk = 0, 0, False, 100, True
        self.solve_moments, self.max_drift, self.hdr_convert = 0, 25.0, True
        # training settings: 0 / unticked / empty = the chosen recipe's own value
        self.recipe_idx, self.run_name = 0, ""
        self.stage_idx = [k for k, _ in core.STAGE_CHOICES].index(core.DEFAULT_STAGES)
        self.steps = 0
        # the moments (frame by frame): the recommended recipe, shown as real numbers
        self.moment_splats, self.moment_steps, self.motion_idx = core.MOMENT_SPLATS, core.MOMENT_STEPS, 0
        self.use_flow, self.fix_calib = True, True
        self.max_splats, self.cams_step, self.save_every = 0, 0, 0
        self.focus_share, self.motion_w, self.still_cost = 0.0, 0.0, 0.0
        self.learn_timing, self.drop_moments, self.extra_flags = False, False, ""
        self._rig_secs = ("", 3.0, 0.0)          # (scene, seconds the scene was set up with, read at)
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
    def _trainer_extra(self):
        return core.trainer_extra(self.max_splats, self.cams_step, self.focus_share, self.motion_w, self.still_cost,
                                  self.save_every, self.learn_timing, self.extra_flags)

    def _scene_seconds(self):
        """The clip length the scene was set up with (training takes all of it); re-read every 5 s."""
        scene, secs, at = self._rig_secs
        if scene != self.scene or time.time() - at > 5:
            secs = 3.0
            try:
                secs = float(core.json.loads((core.Path(self.scene) / "rig.json").read_text()).get("seconds") or 3.0)
            except (OSError, ValueError, TypeError):
                pass
            self._rig_secs = (self.scene, secs, time.time())
        return secs

    def _draw_train_settings(self, ui):
        _, self.stage_idx = ui.combo("Parts to run", self.stage_idx, [lbl for _, lbl in core.STAGE_CHOICES])
        stage = core.STAGE_CHOICES[self.stage_idx][0]
        makes_moments, trains = stage != "spacetime", stage != "moments"
        _, self.run_name = ui.input_text_with_hint("Run name", "empty = scene name + recipe", self.run_name)
        if makes_moments:
            ui.text_disabled("Moments (LichtFeld, one splat per frame)")
            _, self.moment_splats = ui.input_int("Splats per moment", self.moment_splats, 1000, 10000)
            _, self.moment_steps = ui.input_int("Steps per moment", self.moment_steps, 50, 100)
            _, self.motion_idx = ui.combo("Recycling", self.motion_idx, [lbl for _, lbl, _ in core.MOTION_MODES])
            _, self.use_flow = ui.checkbox("Use optical flow", self.use_flow)
            if self.use_flow and not self._boxes():
                ui.text_disabled("No focus box saved yet: flow is skipped.")
            _, self.fix_calib = ui.checkbox("Fix photo calibration", self.fix_calib)
        if trains:
            ui.text_disabled("4D training (starts from the moments)")
            _, self.recipe_idx = ui.combo("Recipe", self.recipe_idx, [lbl for _, lbl in core.RECIPES])
            key = core.RECIPES[self.recipe_idx][0]
            try:
                extra = self._trainer_extra()
                steps, splats = core.recipe_summary(key, self._scene_seconds(), int(self.steps), extra)
                ui.text_disabled(f"Trains {steps:,} steps" + (f", up to {splats:,} splats" if splats else "")
                                 + (": needs your boxes (2)" if key == "focus" else ": ignores your boxes"))
            except ValueError as e:                   # the extra flags box is not valid flags
                ui.text_wrapped(f"Extra flags: {e}")
            _, self.steps = ui.input_int("Training steps", self.steps, 1000, 10000)
            _, self.max_splats = ui.input_int("Splat budget", self.max_splats, 10000, 50000)
            _, self.cams_step = ui.input_int("Cameras per step", self.cams_step, 1, 2)
            _, self.focus_share = ui.slider_float("Focus share", self.focus_share, 0.0, 1.0)
            _, self.motion_w = ui.input_float("Motion weight", self.motion_w, 1.0, 2.0, "%.1f")
            _, self.still_cost = ui.input_float("Still cost", self.still_cost, 0.001, 0.005, "%.4f")
            _, self.save_every = ui.input_int("Snapshot every (steps)", self.save_every, 1000, 10000)
            _, self.learn_timing = ui.checkbox("Learn camera timing", self.learn_timing)
            _, self.drop_moments = ui.checkbox("Delete moments when done", self.drop_moments)
            _, self.extra_flags = ui.input_text_with_hint("Extra trainer flags", "e.g. --coarse 0.6", self.extra_flags)
        if ui.button("Reset to recommended"):
            self.steps = self.max_splats = self.cams_step = self.save_every = 0
            self.focus_share = self.motion_w = self.still_cost = 0.0
            self.learn_timing = self.drop_moments = False
            self.moment_splats, self.moment_steps, self.motion_idx = core.MOMENT_SPLATS, core.MOMENT_STEPS, 0
            self.use_flow = self.fix_calib = True
            self.stage_idx = [k for k, _ in core.STAGE_CHOICES].index(core.DEFAULT_STAGES)
            self.run_name, self.extra_flags = "", ""
        # no negatives: for the 4D training 0 already means "the recipe's own"; 0 splats = the starting splat's own size
        for f in ("steps", "moment_steps", "moment_splats", "max_splats", "cams_step", "save_every"):
            setattr(self, f, max(0, getattr(self, f)))
        self.motion_w, self.still_cost = max(0.0, self.motion_w), max(0.0, self.still_cost)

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
        if self._header(ui, "Scene settings", False):
            _, self.sync_idx = ui.combo("Sync", self.sync_idx, [lbl for _, lbl in core.SYNC_MODES])
            _, self.fps = ui.input_float("Frames per second", self.fps, 5.0, 10.0, "%.0f")
            _, self.width = ui.input_int("Picture width (px)", self.width, 160, 320)
            _, self.base_steps = ui.input_int("Starting splat steps", self.base_steps, 1000, 5000)
            _, self.hdr_convert = ui.checkbox("Convert HDR videos", self.hdr_convert)
            self.fps = min(120.0, max(1.0, self.fps))
            self.width = min(3840, max(320, self.width))
            self.base_steps = max(500, self.base_steps)
            ui.text_disabled("Camera solve (COLMAP)")
            _, self.solve_idx = ui.combo("Camera solve", self.solve_idx, [lbl for _, lbl in core.SOLVE_MODES])
            _, self.solve_moments = ui.input_int("Solve moments", self.solve_moments, 2, 6)
            _, self.max_drift = ui.input_float("Allowed camera drift (%)", self.max_drift, 5.0, 10.0, "%.0f")
            _, self.max_features = ui.input_int("Features per picture", self.max_features, 2048, 8192)
            _, self.guided = ui.checkbox("Guided matching", self.guided)
            _, self.walk_frames = ui.input_int("Walkaround frames", self.walk_frames, 10, 50)
            _, self.auto_walk = ui.checkbox("Walkaround from the cameras", self.auto_walk)
            self.max_features = max(0, self.max_features)
            self.solve_moments = max(0, self.solve_moments)
            self.max_drift = max(0.0, self.max_drift)
            self.walk_frames = max(1, self.walk_frames)
        if has_check or self.clap or core.SYNC_MODES[self.sync_idx][0] == "events":
            _, self.clap = ui.input_text_with_hint("Clap times", "only if the sync check is off", self.clap)
        try:
            busy = lf.get_scene().node_count() > 0
        except Exception:  # noqa: BLE001
            busy = False
        if busy:
            ui.text_disabled("Set up scene needs an empty window: File > New Project first.")
        if ui.button_styled("Set up scene", "primary", (-1, 0)):
            sync = core.SYNC_MODES[self.sync_idx][0]
            if sync == "auto" and self.clap.strip():
                sync = "events"                      # clap times typed in: that is the sync
            r = self._act(core.prepare_4d, self.videos, "", self.walk, self.prep_seconds, self.fps, self.prep_start,
                          self.width, "", sync, self.base_steps, "", self.clap.strip(),
                          core.SOLVE_MODES[self.solve_idx][0], int(self.max_features), self.guided,
                          int(self.walk_frames), self.auto_walk, int(self.solve_moments), float(self.max_drift),
                          self.hdr_convert,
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
        if self._header(ui, "Training settings", False):
            self._draw_train_settings(ui)
        recipe_key = core.RECIPES[self.recipe_idx][0]
        stage = core.STAGE_CHOICES[self.stage_idx][0]
        if ui.button_styled("Train 4D", "primary", (-1, 0)):
            extra = None
            if not self.scene:
                self.msg = "Error: set up a scene first (1. Scene)."
            elif recipe_key == "focus" and stage != "moments" and not saved:
                self.msg = ("Error: draw a box first (2. Box what moves), or pick another Recipe in "
                            "Training settings.")
            else:
                try:
                    extra = self._trainer_extra()
                except ValueError as e:                  # e.g. an unclosed quote in the extra flags box
                    self.msg = f"Error: Extra trainer flags: {e}"
            if extra is not None:
                name = self.run_name.strip() or (f"{core.Path(self.scene).name}_{recipe_key}" if stage != "moments"
                                                 else f"{core.Path(self.scene).name}_frames")
                flow = self.use_flow and stage != "spacetime" and bool(saved)    # flow moves the splats inside a box
                note = " No focus box saved, so no optical flow." if self.use_flow and stage != "spacetime" \
                    and not saved else ""
                self._act(core.train_4d, self.scene, name, 0, recipe_key, stage, int(self.steps), extra=extra,
                          focus_boxes=str(core.Path(self.scene) / "focus_boxes.json")
                          if recipe_key == "focus" and stage != "moments" else "",
                          moment_iters=int(self.moment_steps), moment_splats=int(self.moment_splats),
                          motion=core.MOTION_MODES[self.motion_idx][0], use_flow=flow,
                          fix_calibration=self.fix_calib, drop_moments=self.drop_moments,
                          ok="Training: watch the job below and the External training tab." + note)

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
