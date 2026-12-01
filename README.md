# SplatPipe for LichtFeld Studio

Two routes, both shown live:

- **3D, one video**: the SplatPipe app (ComfyUI) pulls sharp frames and solves the cameras; LichtFeld trains, edits
  and renders. The SplatPipe app follows the training live, and the finished splat goes back to it.
- **4D, 1 to 30 synced cameras**: moving Gaussian splats trained inside LichtFeld Studio.

## 3D: one video, solved in the SplatPipe app, trained here

SplatPipe does only what needs SplatPipe: sharp frames and the camera solve. Everything after that happens in
LichtFeld.

1. In the SplatPipe app, run the workflow **SplatPipe LichtFeld 3D** on your video. It stops after the camera solve
   and sends the scene here: LichtFeld starts if it isn't running, opens the scene and trains it.
2. Or pick it here: **SplatPipe** tab > **3D: train a scene solved in the SplatPipe app** > **Solved scene** >
   **Train 3DGS** (starts now) or **Open in LichtFeld** (you press **Start Training** in the Training tab).
3. Watch it in the viewport. The SplatPipe app's Home shows the same training live (the viewport picture, step,
   splats, time left), with **Pause**, **Stop & Save**, **Save Snapshot** and **Watch Live**.
4. When it finishes, the splat goes back into the SplatPipe job: `<job>/lichtfeld/<job>_lichtfeld.ply`, a web file
   `<job>/<job>.sog`, and the job's `latest.json`, so **Review** in the SplatPipe app opens it.
5. Edit it here as usual, and press **Render pan** for a pan video that starts from the current view.

| Control | What it does |
|---|---|
| **Training steps** | 30,000 is LichtFeld's standard; 7,000 a quick preview; 100,000 a large room |
| **Snapshots at** | `auto` saves the splat at 1/4, 1/2 and 3/4 of the steps; `none`; or a list like `10000,20000` |
| **Hold out pictures for scoring** | scores the splat (PSNR) on pictures it never trained on; off for a final build |
| **Save snapshot now** | saves the splat as it is, without stopping |
| **Render pan** | pan video of the finished splat, from the current view |

Stopping training early (Training tab > Stop, or **Stop & Save** in the SplatPipe app) still saves what it reached
and sends it back.

## 4D: what it does

1. **Scene setup**: turns a folder of camera videos into a trainable scene.
   - Syncs the cameras by timestamps, audio (GCC-PHAT) or motion.
   - Extracts the same moments from every camera.
   - Solves where the cameras are with COLMAP.
   - Trains a starting splat live in the LichtFeld window.
   - Calibrated captures (EasyMocap / ENeRF: `intri.yml`, `extri.yml`, `images/<cam>/`) import directly, with no
     sync or solve.
2. **4D training**: LichtFeld trains the clip moment by moment, then SplatPipe's spacetime trainer turns it into one
   4D splat, where every splat has its own moment, lifetime and motion. Both stages stream into LichtFeld's
   **External training** panel.
3. **Focus box**: a box around the subject (the actor, what they handle, a pet). Spare splats move into the box,
   and the focus steps draw only the box: sharper motion with the same steps and splat count. Draw the box on a
   point-cloud guide, or let SplatPipe find it from the motion.
4. **Playback and export**: plays the result as a PLY sequence in the sequencer, and exports a compact web clip
   (F4ST, MCP only).

Every control has hover help. Every failure shows in the panel in plain words, and the full output is in the job's
log.

## Requirements

| What | Notes |
|---|---|
| LichtFeld Studio 0.5 or later | tested on 0.5.5, commit 7953aead9 |
| NVIDIA GPU with CUDA | 8 GB is enough for a 10-second, 20-camera clip |
| CUDA toolkit 13.x + a C++ compiler | gsplat compiles its CUDA kernels on first use. On Windows, install Visual Studio Build Tools (Desktop development with C++). |
| COLMAP | a CUDA build is fastest |
| ffmpeg | with ffprobe next to it |
| Disk | a fast drive with room: a 10-second clip writes tens of GB |

LichtFeld installs the Python dependencies (torch with CUDA 13.0, gsplat, numpy, pillow, scipy) into the plugin's own
`.venv` from `pyproject.toml`. The first load downloads about 3 GB and takes several minutes.

## Install

Pick one of three ways:

- **Marketplace:** LichtFeld > **Tools > Plugin Marketplace** > find **SplatPipe 4DGS** > **Install**.
- **From GitHub:** in the Plugin Marketplace, paste `https://github.com/kimanjea/lichtfeld-splatpipe-plugin` into the
  URL field > **Install**.
- **From a local folder (development):** close LichtFeld, then link the folder into LichtFeld's plugins folder:
  - Windows (cmd): `mklink /J "%USERPROFILE%\.lichtfeld\plugins\splatpipe" "<path to this folder>"`
  - Linux: `ln -s <path to this folder> ~/.lichtfeld/plugins/splatpipe`

  Start LichtFeld, open **Tools > Plugin Marketplace**, find SplatPipe under **Installed**, and press **Load**. Turn
  on **Load on Startup** so it loads every time. Edits to the code reload automatically (hot reload).

When the plugin is loaded, the **SplatPipe** tab appears next to **Training** and **External training** in the right
panel.

## First-time setup

1. Open the **SplatPipe** tab, then **Settings (tools)**.
2. Fill in the paths:
   - **Python:** leave it as is; it is the plugin's `.venv`.
   - **COLMAP:** set `colmap.exe` if COLMAP isn't on your PATH.
   - **ffmpeg:** set `ffmpeg.exe` if ffmpeg isn't on your PATH.
   - **Runs folder:** a fast drive.
3. Press **Save settings**, then **Check setup**. Every line should be `ok` or show a path, and the LichtFeld line
   should show the running `LichtFeld-Studio.exe`.
4. LichtFeld's MCP server must be on (it is by default). The status bar shows **MCP Local**; if it shows **MCP Off**,
   click it and choose **Turn on**. Scene setup trains the starting splat in this window through it.

## Train a 4DGS, end to end

**What you need:** a folder with one video per camera, all filming the same moment (`cam01.mp4`, `cam02.mp4`, ...),
with only the camera videos in it. For 1 to 5 cameras, also film a slow walk around the still scene with one camera
(the walkaround video), and keep that file outside the camera folder.

### 1. Scene setup (about 3 to 10 minutes)

1. **File > New Project** so the window is empty; save first if you need what's open. Scene setup refuses to touch a
   window with unsaved changes, and the panel tells you if something is loaded.
2. In **1. Scene setup**:
   - **Camera videos:** **Browse** to the camera folder.
   - **Walkaround video:** optional; **Browse** to the walk.
   - **Clip length:** 3 s for a first test, then 10 s.
   - **Start at:** where in the videos the clip starts.
   - **Sync:** leave it on auto.
3. Press **Set up scene**. The job appears under **Jobs**. The camera solve runs in the background, then the starting
   splat trains live in the viewport.
4. When it's done, **Scene job** under **2. Train** is filled in: `<runs>/<camera folder>_scene`.

### 2. Focus box (optional, recommended for people and animals)

1. Under **Focus box**, choose a **Guide**:
   - **camera-solve points:** the scene's point cloud, ready as soon as the camera solve finishes.
   - **starting splat:** the still scene, as splats.
   - **a trained moment:** the subject mid-motion; available after the moments stage.
   - **auto:** the best one that exists.

   Press **Show guide**. All guides share training's coordinates, so a box drawn on any of them lands in the right
   place.
2. Press **Add box**. An orange box appears in the middle of the guide.
3. Select **Focus 1** in the scene list. Move, rotate and resize its crop box with the gizmo until it surrounds the
   subject and everything they reach for. Check it from at least two angles. Add more boxes for more subjects.
4. Press **Save boxes**. They are written to `<scene job>/focus_boxes.json`, and **Train with focus boxes** turns on.
5. Press **Clear guide** to remove the guide; the boxes stay.

Or let SplatPipe find the box: set **Stages** to **LichtFeld moments only**, press **Train 4DGS**, and when that job
finishes press **Auto box: where it moves most**. Check the box, adjust it, **Save boxes**, then set **Stages** to
**4D (spacetime) only** and train again; the moments are reused.

### 3. Train (about 15 minutes for a 3-second, 20-camera clip on an RTX 4060 Ti)

1. In **2. Train**, check **Scene job** and **Seconds** (the same as the clip length).
2. Set **Recipe**: **v8 lean** is the fast default.
3. Set **Stages**: **both** runs LichtFeld moments, then 4D.
4. Under **Speed**:
   - **4D steps:** 7,000.
   - **Steps per moment:** 300.
   - **Base splats:** 200,000. Press **Trim base to ...** once to shrink the starting splat; fewer splats means
     faster moments.
5. Press **Train 4DGS**. Open the **External training** tab to watch: it connects to each stage as it starts. You
   can also press **Watch** on the job.
6. The first run compiles gsplat's CUDA kernels, which takes a few minutes once.

### 4. Watch the result

When the job says `done`, press **Play result** on it. The 4D splat loads into the sequencer: press play, scrub,
orbit and zoom.

## Where things go

All of these are inside the runs folder:

| Path | What it is |
|---|---|
| `<scene>/` | the scene job: `rig.json`, frames, the camera solve (`rig_model/`), starting splat (`base/base.ply`), `focus_boxes.json` |
| `<run>_moments/` | the LichtFeld moments (`sequence/frame_*.ply`) |
| `<run>/sequence/frame_*.ply` | the 4D result, one PLY per frame |
| `<run>/spacetime.pt` | the 4D model (for web export) |
| `<scene>_prepare.log`, `<run>_job.log` | full logs of each job |
| `<run>/<run>_pan.mp4` | a pan video (**Render pan**) |

3D jobs live in the SplatPipe app's results folder (`ComfyUI/output/splatpipe/<job>/`):

| Path | What it is |
|---|---|
| `dataset/` | the sharp frames and camera solve LichtFeld trains on (`images/`, `sparse/0/`) |
| `lichtfeld/status.json`, `lichtfeld/preview.png` | the live status and viewport picture the SplatPipe app shows |
| `lichtfeld/snapshots/` | the splat at the snapshot steps |
| `lichtfeld/<job>_lichtfeld.ply`, `<job>.sog` | the finished splat and its web file |
| `lichtfeld/train/` | LichtFeld's own training output (checkpoints, `metrics.csv`) |
| `lichtfeld/link.log` | the full log of the training job |

The plugin finds this folder by itself (the SplatPipe nodes report it in `%LOCALAPPDATA%\SplatPipe\comfyui.json`);
set **Settings (tools) > SplatPipe results** only if it doesn't. In return the plugin writes
`%LOCALAPPDATA%\SplatPipe\lichtfeld.json` (this LichtFeld's program and MCP address), so the SplatPipe app can start
LichtFeld and reach it on any port.

## When something fails

The panel shows `FAILED: <job>: <reason>` at the top, and the job keeps its reason under **Jobs**. The full output is
in the job's log.

| Message | What to do |
|---|---|
| `the LichtFeld window has unsaved changes` | **File > New Project** (save first if needed), then **Set up scene** again |
| `LichtFeld loaded N of the M placed cameras` | some cameras have an invalid pose or focal length; check LichtFeld's log, or retake with more overlap |
| `camera solve: few pictures placed` | more overlap or texture, a slower walkaround, or fewer, closer cameras |
| `torch + gsplat + CUDA: NOT ready` | the `.venv` install failed or is still running; press **Reload** on the plugin, or set **Python** to another python.exe that has torch (CUDA) and gsplat |
| gsplat build error on the first training | install Visual Studio Build Tools (C++) and a CUDA toolkit with the same major version as torch (13.x) |
| `colmap` / `ffmpeg` not found | set them in **Settings (tools)**, then **Check setup** |
| External training stays empty | the stage hasn't started its session yet; press **Watch** on the job |
| `SplatPipe panel error: ...` | the panel caught an internal error; the traceback is in LichtFeld's log (`%USERPROFILE%\.lichtfeld\logs`) |

Only one job uses the GPU at a time; the others wait in the list. **Stop** ends a job, and **Clear finished** tidies
the list (logs stay on disk).

## Automation (MCP)

Every action is also an MCP capability. Call it with `plugin_invoke {"capability": "splatpipe.<name>", "args": {...}}`
on LichtFeld's MCP server (`http://127.0.0.1:45677/mcp`), and list them with `plugin_list`. Misspelt arguments are
rejected, not ignored.

| Capability | Arguments |
|---|---|
| `prepare_4d` | `videos`, `out?`, `walkaround?`, `seconds?`, `fps?`, `start?`, `width?`, `held_out?`, `sync?`, `base_steps?`, `then_recipe?` |
| `train_4d` | `job_dir`, `name?`, `seconds?`, `recipe?` (v8lean, v8fast, v8, v7), `stages?` (both, moments, spacetime), `iters?`, `moment_iters?`, `moments?`, `extra?`, `focus_boxes?`, `watch?` |
| `focus_guide` | `job_dir`, `source?` (auto, points, base, moment), `moments?` |
| `clear_guide` | none |
| `add_focus_box` | `size?`, `center?`, `job_dir?` |
| `save_focus_boxes` | `out?` |
| `auto_focus_box` | `src`, `out?`, `by?`, `pad?`, `job_dir?` |
| `trim_base` | `job_dir`, `keep?` |
| `status` | none |
| `stop` | `job` |
| `clear` | none |
| `watch` | `label?` or `session?` |
| `sessions` | none |
| `load_sequence` | `folder`, `fps?` |
| `export_web` | `run`, `scene_from`, `out_dir`, `name`, `sh?` |
| `settings` | `python?`, `runs?`, `ffmpeg?`, `colmap?` |
| `check_setup` | none |
| `run_script` | `script`, `args?`, `title?`, `watch_label?` |
| `open_dataset` | `path`, `output?` |
| `solved_scenes` | none |
| `train_3d` | `dataset`, `start?` (default true), `steps?`, `snapshots?`, `hold_out?`, `strategy?` |
| `link_status` | `dataset` |
| `snapshot_3d` | `dataset` |
| `render_pan` | `source` (a `.ply`, a SplatPipe job, or a 4D run), `seconds?`, `label?` |

The pipeline scripts read their tools from environment variables that the plugin sets for them:
`SPLATPIPE_FFMPEG`, `SPLATPIPE_COLMAP`, `SPLATPIPE_LICHTFELD`, `SPLATPIPE_LFS_PYTHON` and `SPLATPIPE_MCP_URL` (this
window's MCP server, so a changed MCP port works).

## License

GPL-3.0 (see `LICENSE`), the same licence as LichtFeld Studio.
