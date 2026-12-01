"""SplatPipe panel: start 4DGS training with every setting as a control, follow every job, watch it live."""
import lichtfeld as lf

from . import core

RECIPES = ["v8lean", "v8fast", "v8", "v7"]
STAGES = ["both", "moments", "spacetime"]
FIND_BY = ["auto", "cameras", "splats"]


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
        return " ".join(f)

    # ------------------------------------------------------------------ draw
    def draw(self, ui):
        ui.heading("SplatPipe 4DGS")
        ui.text_disabled("LichtFeld moments, then the SplatPipe 4D (spacetime) trainer. Both show live in External "
                         "training.")
        if ui.collapsing_header("1. Scene setup (from camera videos)", default_open=not self.job_dir):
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
            if ui.button_styled("Set up scene", "primary", (-1, 0)):
                out = str(core.Path(core.settings()["runs"]) / self.scene_name) if self.scene_name else ""
                r = core.prepare_4d(self.videos, out, self.walk, self.prep_seconds, 30.0, self.prep_start, 1280,
                                    self.held_out, ["auto", "timestamps", "audio", "motion", "none"][self.sync],
                                    int(self.base_steps))
                if r.get("success"):
                    self.job_dir, self.seconds = r["out"], self.prep_seconds
                self.msg = r.get("error") or f"started {r['job']}: scene setup -> {r['out']} (then train below)"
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

        if ui.collapsing_header("Settings (tools)", default_open=not core.settings()["python"]):
            ui.text_disabled("SplatPipe runs its trainers in a Python with torch + gsplat (CUDA). Installed from the "
                             "store, that's the plugin's own .venv. ffmpeg and COLMAP come from PATH unless set here.")
            _, self.set_python = ui.input_text_with_hint("Python", "python.exe with torch + gsplat", self.set_python)
            _, self.set_runs = ui.input_text_with_hint("Runs folder", "where training writes (a fast drive)",
                                                       self.set_runs)
            _, self.set_ffmpeg = ui.input_text_with_hint("ffmpeg", "empty = ffmpeg on PATH", self.set_ffmpeg)
            _, self.set_colmap = ui.input_text_with_hint("COLMAP", "empty = colmap on PATH", self.set_colmap)
            with ui.row() as row:
                if row.button("Save settings"):
                    core.save_settings(python=self.set_python, runs=self.set_runs, ffmpeg=self.set_ffmpeg,
                                       colmap=self.set_colmap)
                    self.msg = "settings saved"
                if row.button("Check setup"):
                    self.setup = core.check_setup()
            if self.setup:
                c = self.setup
                ui.text_disabled(f"Python: {c['python']} ({'ok' if c['python_ok'] else 'missing'}), torch + gsplat + "
                                 f"CUDA: {'ok' if c['torch_gsplat_cuda'] else 'NOT ready'}")
                ui.text_disabled(f"ffmpeg: {c['ffmpeg']} | COLMAP: {c['colmap']} | runs: {c['runs']}")

        if ui.collapsing_header("Speed", default_open=True):
            _, self.steps = ui.input_int("4D steps", self.steps, 500, 5000)
            _tip(ui, "Spacetime training steps. 0 = the recipe's own (v8 lean: 3,750 for 3 s, 10,000 for 10 s).")
            _, self.moment_iters = ui.input_int("Steps per moment", self.moment_iters, 50, 500)
            _tip(ui, "LichtFeld steps for each moment (LichtFeld's own default here is 500). Fewer = faster moments.")
            base_n = core.base_count(self.job_dir) if self.job_dir else 0
            _, self.base_keep = ui.input_int("Base splats", self.base_keep, 10000, 100000)
            _tip(ui, "Each LichtFeld moment trains every splat of the starting splat: fewer = faster moments.")
            if ui.button(f"Trim base to {self.base_keep:,} (now {base_n:,})##trim", (-1, 0)):
                r = core.trim_base(self.job_dir, self.base_keep)
                self.msg = r["message"]

        if ui.collapsing_header("Focus box", default_open=True):
            ui.text_disabled("A box around the subject (actor, what he handles, a dog): spare splats move there and "
                             "training draws just the box in its focus steps. Same steps, same splat count.")
            _, self.use_boxes = ui.checkbox("Train with focus boxes", self.use_boxes)
            _, self.find_by = ui.combo("Find the box by", self.find_by,
                                       ["auto", "cameras (where the videos change; side-by-side rigs)",
                                        "splats (splats that travel)"])
            _, self.box_pad = ui.slider_float("Box margin", self.box_pad, 0.0, 0.6)
            if ui.button("Auto box: where it moves most", (-1, 0)):
                src = self._moments_dir()
                if src and core.Path(src).exists():
                    out = core.Path(self.job_dir) / "focus_boxes.json"
                    r = core.auto_focus_box(src, str(out), FIND_BY[self.find_by], self.box_pad)
                    if r.get("success"):
                        self.boxes_file, self.use_boxes = r["file"], True
                    self.msg = r.get("error") or f"{r['box']} placed around the motion; adjust, then Save"
                else:
                    self.msg = "train the LichtFeld moments first (the box is found from them)"
            with ui.row() as row:
                if row.button("Show a moment##focus"):
                    src = self._moments_dir()
                    p = src if src and core.Path(src).exists() else lf.ui.open_folder_dialog("Clip folder", "")
                    if p:
                        self.msg = str(core.focus_scene(p).get("error") or "moment shown: add or adjust boxes")
                if row.button("Add box"):
                    r = core.add_focus_box()
                    self.msg = r.get("error") or f"{r['box']} added: select it and move/resize its crop box"
                if row.button("Save boxes"):
                    out = core.Path(self.job_dir) / "focus_boxes.json" if self.job_dir else ""
                    r = core.save_focus_boxes(str(out) if out else "")
                    if r.get("success"):
                        self.boxes_file, self.use_boxes = r["file"], True
                    self.msg = r.get("error") or f"saved {len(r['boxes'])} box(es) to {r['file']}"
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

        ui.text_disabled(f"4D flags: {self._extra()}")
        if ui.button_styled("Train 4DGS", "primary", (-1, 0)):
            r = core.train_4d(self.job_dir, self.name, self.seconds, RECIPES[self.recipe], STAGES[self.stage],
                              iters=int(self.steps), moments_dir=self._moments_dir(), extra=self._extra(),
                              focus_boxes=self.boxes_file if (self.use_boxes and self.boxes_file) else "",
                              moment_iters=int(self.moment_iters))
            self.msg = r.get("error") or f"started {r['job']}: {', '.join(r['stages'])}"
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
                ui.text_disabled(i["detail"][-110:])
            with ui.row() as row:
                if i["state"] == "running" and row.button(f"Stop##{i['id']}"):
                    j.stop()
                if i["state"] == "done" and "4DGS" in i["title"] and row.button(f"Play result##{i['id']}"):
                    run = i["title"].split("4DGS ", 1)[1].split(" (", 1)[0]
                    r = core.load_sequence(str(core.Path(core.settings()["runs"]) / run))
                    self.msg = r.get("error") or f"playing {run} in the sequencer: orbit, zoom, scrub"
                if row.button(f"Watch##{i['id']}"):
                    label = "spacetime 4D" if "spacetime" in i["stage"] else "4D moments"
                    self.msg = str(core.watch(label))
        if any(j.state == "running" for j in core.JOBS):
            lf.ui.request_redraw(1.0)
