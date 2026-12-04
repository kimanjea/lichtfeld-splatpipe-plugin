# SplatPipe for LichtFeld Studio

A LichtFeld Studio plugin with two routes, both shown live:

- **4D, 1 to 30 synced cameras**: moving Gaussian splats trained inside LichtFeld Studio, from a folder of camera
  videos. Needs only this plugin.
- **3D, one video**: the SplatPipe app pulls sharp frames and solves the cameras; LichtFeld trains, edits and renders.
  The SplatPipe app follows the training live, and the finished splat goes back to it. You can also train any COLMAP
  dataset (`images/` + `sparse/0/`) here without the app.

## Quick start

1. Check the [requirements](#requirements): an NVIDIA GPU, LichtFeld Studio 0.5 or later, COLMAP, ffmpeg, and a
   CUDA toolkit with a C++ compiler.
2. In LichtFeld: **Tools > Plugin Marketplace**. In **GitHub URL or shorthand**, paste
   `https://github.com/kimanjea/lichtfeld-splatpipe-plugin` and press **Install**. The first install downloads about
   3 GB of Python packages (torch, gsplat), so it takes several minutes. Wait until it says **Installed**.
3. In the Plugin Marketplace, set **Filter** to **Installed**, find **splatpipe** and turn on **Load on Startup**.
4. In the right panel, open the **SplatPipe** tab. If the **Setup** section is open, something is missing: see
   [first-time setup](#first-time-setup). If it's closed, you're ready.
5. Make sure the status bar at the bottom shows **MCP Local**. If it shows **MCP Off**, click it and choose **Turn
   on**.
6. Train something:
   - **A moving splat from camera videos:** [Train a 4DGS, step by step](#train-a-4dgs-step-by-step).
   - **A still splat from one video:** [3D: one video](#3d-one-video).

Every control has hover help. If something fails, the panel says why in plain words; see
[When something fails](#when-something-fails).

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

SplatPipe isn't in the marketplace's catalog yet, so install it from its GitHub address. Pick one way:

- **From GitHub (recommended):**
  1. LichtFeld > **Tools > Plugin Marketplace**.
  2. In **GitHub URL or shorthand**, paste `https://github.com/kimanjea/lichtfeld-splatpipe-plugin` (or
     `github:kimanjea/lichtfeld-splatpipe-plugin`) and press **Install**.
  3. Wait for **Installed**. LichtFeld creates the plugin's own Python (`.venv`) and installs torch with CUDA,
     gsplat, numpy, pillow and scipy into it: about 3 GB and several minutes on the first install. The plugin loads
     when it's done.
  4. Set **Filter** to **Installed**, find **splatpipe** and turn on **Load on Startup**, so it loads every time
     LichtFeld starts.
- **From a local folder (development):** close LichtFeld, then link the folder into LichtFeld's plugins folder:
  - Windows (cmd): `mklink /J "%USERPROFILE%\.lichtfeld\plugins\splatpipe" "<path to this folder>"`
  - Linux: `ln -s <path to this folder> ~/.lichtfeld/plugins/splatpipe`

  Start LichtFeld, open **Tools > Plugin Marketplace**, set **Filter** to **Installed**, find **splatpipe** and press
  **Load** (the first load installs the Python packages, as above). Turn on **Load on Startup**. Edits to the `.py`
  files reload the plugin automatically (hot reload); don't edit them while a job is running.

When the plugin is loaded, the **SplatPipe** tab appears next to **Training** and **External training** in the right
panel. If it doesn't, check LichtFeld's log (`%USERPROFILE%\.lichtfeld\logs`) for `SplatPipe plugin loaded` or the
error that stopped it.

**Update:** in the Plugin Marketplace, find **splatpipe** under **Installed** and press **Update** (a local folder:
`git pull` in it). The Python packages and your **Setup** paths are kept. **Uninstall:** the same card's
**Uninstall**. Neither touches your runs folder.

## First-time setup

The **Setup** section at the top of the **SplatPipe** tab opens by itself only when something is missing.

| Do | You'll see |
|---|---|
| **COLMAP**: the full path to `colmap.exe`, if COLMAP isn't on your PATH | |
| **ffmpeg**: the full path to `ffmpeg.exe`, if ffmpeg isn't on your PATH (`ffprobe.exe` must be next to it) | |
| **Runs folder**: a fast drive with tens of GB free (the default is `%USERPROFILE%\SplatPipe\runs`) | |
| Press **Save and check** (the check can take a minute the first time) | `Everything is ready.` and one line per tool: `COLMAP: ...`, `ffmpeg: ...`, `Training: ok`, `Runs: ...` |

`Something is missing` means one of those lines says `not found` or `not ready`; see
[When something fails](#when-something-fails). The paths are kept in LichtFeld's plugin data folder
(`%USERPROFILE%\.lichtfeld\data\plugin_data\splatpipe\settings.json`), so updating the plugin keeps them.

LichtFeld's MCP server must be on (it is by default): the status bar at the bottom shows **MCP Local**. If it shows
**MCP Off**, click it and choose **Turn on**. SplatPipe trains the still scene and the moments in this window
through it.

## Recommended settings

The panel's **Train 4D** opens on the best-tested recipe, frame by frame: **Parts to run: Moments only**, 10,000
splats, 200 steps per moment, splats recycled every 25 steps, optical flow on (when you saved a focus box) and photo
calibration fixed. Every one of these is a control under **Training settings** with hover help, and **Reset to
recommended** puts them back. The starting splat is first cut to its 10,000 strongest splats (each scored by how much it
shows in every camera), then trained at that size: training small looks much better than cutting a big result down
afterwards, because training spends the splats on what moves. Tested on the 10-second flame steak, RTX 4060 Ti:

| Splats, steps per moment | Training (10 s clip) | What you see |
|---|---|---|
| 200,000, 200 | 18.2 min | reference |
| 100,000, 100 | 8.9 min | very close to the reference |
| 30,000, 100 | 6.5 min | subject intact, background a little softer |
| 20,000, 150 | 7.3 min | about the same as 30,000 |
| **10,000, 200** | **7.5 min** | **subject and flame clear, background soft** |
| 5,000, 50 | 4.3 min | the subject's face starts to smear |

Recycling every 25 steps lets splats that stopped helping jump to where the subject now is: with it off, a fast-moving
subject smears or vanishes. Optical flow is measured once per scene (about 1 MB per camera per moment) and needs
OpenCV, which the plugin installs with its other dependencies. **Parts to run: Moments + training** adds the 4D trainer
on top (it was built for about 200,000 splats and 300-500 steps per moment, so raise those two settings when you use
it).

## Results

### Preview: the next 4D recipe, on the fastest motion in each clip

These three 1-second clips show the frame-by-frame recipe, now the panel's default (**Train 4D**, Parts to run:
Moments only): in LichtFeld Studio, each moment starting from the previous one, 200 LichtFeld steps per moment, faded
splats recycled to where the picture is wrong every 25 steps, and an optical-flow head start that moves the splats in
your focus box before each moment trains. See [Recommended settings](#recommended-settings) for the splat count (these
clips used 200,000) and every setting, all with hover help in the panel.

Each clip is the second with the most motion in the footage. Left: the real camera. Right: the trained splat seen from
that same camera (a training camera, not a new viewpoint). RTX 4060 Ti (8 GB), 200,000 splats.

**Coffee martini** (17 cameras), 0.0 to 1.0 s, cam1: 31 moments in 1.6 minutes (3.0 s per moment).
[Full-quality MP4](docs/showcase/n3dv_coffee_martini.mp4)

![Coffee martini: real camera (left) and SplatPipe 4D (right)](docs/showcase/n3dv_coffee_martini.gif)

**Flame steak** (20 cameras), 5.5 to 6.5 s, cam1: 38 moments in 2.3 minutes (3.5 s per moment), started from the
still scene at 5.2 s. [Full-quality MP4](docs/showcase/n3dv_flame_steak.mp4)

![Flame steak: real camera (left) and SplatPipe 4D (right)](docs/showcase/n3dv_flame_steak.gif)

**Flame steak, cameras out of sync** (21 cameras, each started up to 1.5 s late, synced by **Set up scene** from the
motion, see [Tested on unsynchronized cameras](#tested-on-unsynchronized-cameras)), 0.6 to 1.5 s, cam20: 38 moments
in 2.4 minutes (3.9 s per moment), started from the still scene at 0.3 s.
[Full-quality MP4](docs/showcase/n3dv_flame_steak_autosynced.mp4)

![Flame steak, auto-synced cameras: real camera (left) and SplatPipe 4D (right)](docs/showcase/n3dv_flame_steak_autosynced.gif)

What it costs today: every moment is saved as a full splat, about 50 MB, so one second of video is about 1.5 GB on
disk and a 20-second clip about 30 GB. In our tests, fast moves (a swinging prop) still blur for a few frames.

Footage: Neural 3D Video dataset, Meta Reality Labs Research (Li et al., CVPR 2022), CC BY-NC 4.0. See
[Datasets and credits](#datasets-and-credits).

A 3-second, 20-camera clip ([Neural 3D Video](https://github.com/facebookresearch/Neural_3D_Video) *flame steak*)
trained with this plugin in LichtFeld Studio 0.5.5 on an RTX 4060 Ti (8 GB):

![Flame steak, 3 seconds, trained with the plugin's v8 lean recipe and a focus box](docs/flame_steak_3s_focus_box.gif)

The same clip, our earlier recipe (left: 80,000 steps, 68 minutes) next to the plugin's settings with a focus box
(right: 7,000 steps, about 15 minutes in all). The focus box spends spare splats and steps on the cook and the torch:

![Earlier recipe (left) and the plugin's settings with a focus box (right), same clip](docs/flame_steak_3s_old_vs_focus_box.gif)

These came from SplatPipe's earlier **v8 lean** recipe (MCP `train_4d(recipe="v8lean")`) with a focus box: 300
LichtFeld steps per moment, a 200,000-splat still scene, 7,000 4D steps, two boxes (the cook, and the pan with the
torch); moments 5.4 minutes, 4D 9.3 minutes. The panel's **Train 4D** now uses the **focus** recipe (30,000 4D steps
on your boxes, at most 150,000 splats); its results on this clip will replace these.

A 10-second, 18-camera clip (ENeRF-Outdoor *actor*) with 500 steps per moment, 500,000 base splats, 10,000 4D steps
and focus boxes took about an hour on the same card (moments 28 minutes, 4D 37 minutes).

Footage: Neural 3D Video dataset, Meta Reality Labs Research (Li et al., CVPR 2022), CC BY-NC 4.0. See
[Datasets and credits](#datasets-and-credits).

## Train a 4DGS, step by step

Open **4D: moving splat from camera videos** in the **SplatPipe** tab. There are four steps, top to bottom.
Every row says what to do and what you should see. If you see something else, the message at the bottom of the 4D
section says why; see [When something fails](#when-something-fails).

**What you need:** a folder with one video per camera, all filming the same moment (`cam01.mp4`, `cam02.mp4`, ...),
and nothing else in it. With 1 to 5 cameras, also film a slow walk around the still scene with one camera (the
walkaround video), and keep it outside the camera folder.

**No footage yet?** Download *flame_steak* from [Neural 3D Video](https://github.com/facebookresearch/Neural_3D_Video),
unzip it, and move `poses_bounds.npy` out so only the `camNN.mp4` videos are left. That's the clip in
[Results](#results).

### 1. Scene (3 to 10 minutes)

| Do | You'll see |
|---|---|
| **File > New Project**. If LichtFeld asks about unsaved changes, press **Continue without saving** (or **Save Project As...** to keep them) | An empty window. The still scene trains here. |
| **Camera videos > Browse**, pick the camera folder | The folder's path |
| **Walkaround video > Browse** (only with 1 to 5 cameras) | The video's path |
| **Clip length**: 3 for a first try. **Start at**: where the clip starts in the videos | |
| Press **Set up scene** | `Setting up: watch the job below ...`. Under **Jobs**: `prepare 4D <folder> (3 s) [running]`. Above the buttons: `Scene: <folder>_<start>-<end>s`, e.g. `flame_steak_0-3s`: each stretch of the videos gets its own scene. |
| Wait | The job's last line goes through the sync, the frames and the camera solve. Then the still scene trains in the viewport. The job says `[done]`. |
| Press **Open sync check** | Every camera at the same moment. The person should be in the same pose in every picture. |
| Poses differ? Type **Clap times** (when one clap happens in each video, e.g. `cam01=2.40,cam02=3.15`) and press **Set up scene** again | A new setup, lined up on the clap |

### 2. Box what moves (2 to 5 minutes)

| Do | You'll see |
|---|---|
| Press **Show scene** | The still scene, and any boxes you saved. `Shown. Next: Add box ...` |
| Press **Add box** | Eight orange dots in the middle of the scene. `Focus 1 added. Select it in the scene list ...` |
| Select **Focus 1** in the scene list. Move, turn and size its box with the gizmo around what moves: the person, what they hold, where their arms reach. Check from two sides. | The orange box around the subject |
| Something else moves (a pet, a second person)? Press **Add box** again | `Focus 2 added ...` |
| Press **Save boxes** | `Saved Focus 1. Next: Train 4D.` The line under **2. Box what moves** lists the saved boxes. |

Training uses exactly the boxes on screen when you press **Save boxes**. To remove a box, delete it in the scene list
and save again.

### 3. Train

| Do | You'll see |
|---|---|
| Press **Train 4D** | `Training: watch the job below and the External training tab.` Under **Jobs**: `4DGS <scene>_frames (frame by frame, 3 s) [running]` |
| Open the **External training** tab | Each moment of the clip trains in turn in this window (about 1.5 s per moment with 4 cameras). The job's bar first says `optical flow` (once per scene, when you saved a box), then `LichtFeld moments`. |
| Wait for `[done]` | Under the job: `Saved to <runs>\<scene>_frames_moments\sequence`, the folder with one PLY per frame |

**Train 4D** opens on the recommended recipe, **Parts to run: Moments only** (see
[Recommended settings](#recommended-settings)): LichtFeld trains one 10,000-splat moment after another, 200 steps
each, with splats recycled every 25 steps and an optical-flow head start inside your box. Every setting is under
**Training settings** with hover help. **Parts to run: Moments + training** adds SplatPipe's 4D trainer afterwards
(the **focus** recipe spends its splats and 30,000 steps on your boxes, at most 150,000 splats; it was built for
200,000-splat moments, so raise **Splats per moment** to 200,000 and **Steps per moment** to 300 for it). The first
time, gsplat builds its CUDA kernels (a few minutes at 0%). The 4D training saves the clip at steps 10,000 and 20,000
along the way (about 1.6 GB each for 2 seconds).

### While it trains: fix a weak area

Once the job's bar says `spacetime training`, you can draw in the window again.

| Do | You'll see |
|---|---|
| Press **Show scene** | The person mid-motion, with your boxes |
| **Add box** and fit it over the weak area (a blurry hand, a smeared prop), or adjust a box | |
| Press **Save boxes** | `Saved ... The running training switches to them within a minute.` Then the job's line says `focus boxes updated, now N box(es)`. |

From then on, training works on the new boxes too. A box added during training gets its splats as training moves
spare ones there; it doesn't get the head start the first boxes get.

### 4. Watch the result

**4. Watch** shows `Latest: <folder>`, the newest trained clip. It reads the runs folder, so it stays after
**Clear finished** or a restart of LichtFeld.

| Do | You'll see |
|---|---|
| Press **Play latest** | `Playing in the sequencer ...`. The clip in the sequencer at the bottom: press play, orbit, zoom. |
| Press **Load sequence**, pick a trained run's folder (or its `sequence` folder) and press Select | `Playing <folder> in the sequencer.` Use this for an older clip. |
| Press **Load sequence** and pick `snapshots\step_010000` (or `step_020000`) inside a run | The clip as it was at that step, to compare with the result |
| Press **Open folder** or **Copy path** | The clip's folder (one PLY per frame) in Explorer, or its path on the clipboard, for your next steps |

While the finished job is still in **Jobs**, its own buttons do the same: **Play result**, **Play step 10,000** /
**Play step 20,000**, and **Render pan** (a pan video from the current view; **Open video** plays it).

## 4D: what it does

1. **Scene setup**: turns a folder of camera videos into a trainable scene.
   - Syncs the cameras by timestamps, sound or motion (see [Camera sync](#camera-sync)).
   - Extracts the same moments from every camera.
   - Solves where the cameras are with COLMAP.
   - Trains a starting splat live in the LichtFeld window.
   - Calibrated captures (EasyMocap / ENeRF: `intri.yml`, `extri.yml`, `images/<cam>/`) import directly, with no
     sync or solve.
2. **4D training**: LichtFeld trains the clip moment by moment, then SplatPipe's spacetime trainer turns it into one
   4D splat, where every splat has its own moment, lifetime and motion. Both stages stream into LichtFeld's
   **External training** panel.
3. **Focus boxes and the focus recipe**: SplatPipe is built for fast motion. You draw a box around what moves (the
   actor, what they handle, a pet), and the **focus** recipe spends the splats and steps there: only splats inside a
   box move, half the steps draw only the boxes, spare splats are sent into them, and the subject stays solid. The
   still scene comes from the LichtFeld moments. The result stays light (at most 150,000 splats for a short clip,
   from the first step) and the
   motion gets long training (30,000 steps). Boxes can be added while it trains, over areas that look weak.
4. **Playback and export**: plays the result as a PLY sequence in the sequencer, and exports a compact web clip
   (F4ST, MCP only).

Every control has hover help. Every failure shows in the panel in plain words, and the full output is in the job's
log.

From the SplatPipe app: choose **New > 4D in LichtFeld** and pick the camera folder. The app sends it here
(`splatpipe.train_4d_videos`): scene setup and training run in LichtFeld inside the app's job folder, and the app
shows the progress and the viewport live, with **Stop**.

## Camera sync

Cameras that weren't started together (several phones) are lined up before any frames are taken. **Set up scene**
picks the best way the videos allow, in this order:

| Way | When | How exact |
|---|---|---|
| **Timestamps** | every video has a start time: a capture app's `frame_timecodes.csv`, or a timecode track | exact, to the timestamps' precision |
| **Sound** | every video has a soundtrack | to about a millisecond (GCC-PHAT on the first minute of sound) |
| **Motion** | no shared timestamps or sound | within a frame or two when the cameras see a sharp event; steady movement can be off by several frames |
| **Event times** | you choose it: type when one clap (or flash) happens in each video, e.g. `cam01=2.40,cam02=3.15` | as exact as your reading, the dependable fallback |
| **None** | the cameras were already in sync (genlocked rigs, datasets like Neural 3D Video) | no change |

Motion sync lines up every pair of cameras and solves one start time per camera from all the pairs together, so a
camera that sees the action poorly from camera 1's side is placed by its neighbours.

**Check it:** scene setup writes `sync_check.jpg` in the scene folder: every camera at the same moment of the clip
(the one with the most motion), one labelled tile each. In sync, the subject is in the same pose in every tile.
Press **Open sync check** under **1. Scene setup**. The setup log's first lines give each camera's offset and how well
it matched.

### Tested on unsynchronized cameras

The test set follows Sync-NeRF's benchmark: Meta's Neural 3D Video *flame steak* (21 genlocked cameras), each camera's
video started a random 0 to 1.5 seconds late, so the right answer is known. **Set up scene** (no
sound, so motion):

| | Result |
|---|---|
| Offsets found | all 21 cameras, delays up to 1.5 s |
| Error | 17.7 ms on average (about half a frame), 56 ms at worst (under two frames) |
| Camera solve | 60 of 60 pictures placed |

![sync_check.jpg from that run: 20 training cameras and the held-out one at the same moment](docs/sync_check_flame_steak_unsync.jpg)

Other checks with known offsets:

- **Sound:** delays from 0.04 to 5 seconds came back exact (0.0 ms error).
- **Motion on a steady scene** (Neural 3D Video *coffee martini*, a slow pour with no sharp event): most cameras
  within a few frames, but some were off by more. Scene setup always warns when it falls back to motion: check the
  sync check picture, and if it's off, type **Clap times**.

**For your own capture:** record sound on every camera if you can. Either way, clap once in view of every camera
after they're all recording.

What sync doesn't do:

- **Within a frame:** frames are taken on each camera's own frame grid, so cameras that aren't genlocked can still be
  up to half a frame apart (17 ms at 30 fps). The 4D trainer can learn a timing correction per camera: turn on
  with MCP: `train_4d(extra="--time-offsets")`. It trains one camera per step,
  so it is slower.
- **Distance to the sound:** sound takes about 3 ms per metre, so cameras far from the sound lag a little.
- **Rolling shutter** and clocks that drift during a long recording aren't corrected.
- Calibrated imports (EasyMocap / ENeRF) are taken as already in sync.

## 3D: one video

The SplatPipe app pulls sharp frames from your video and works out the cameras. LichtFeld trains the splat.

| Do | You'll see |
|---|---|
| In the SplatPipe app, choose **New > 3D in LichtFeld** and add your video | When the camera solve is done, the app starts LichtFeld if needed and the training starts in the viewport |
| Or here: open **3D: one video**, pick the **Scene**, press **Train 3D** | `Training in this window. Watch it in the viewport.` A line with the step and the time left, and a progress bar |
| Wait for `Done` | The splat goes back to the SplatPipe app (`<job>/lichtfeld/<job>_lichtfeld.ply` and a web file `<job>/<job>.sog`), so **Review** in the app opens it |
| Press **Render pan** | A pan video starting from the current view |

**Save snapshot now** saves the splat without stopping. Stopping early (Training tab > Stop, or **Stop & Save** in the
SplatPipe app) still saves what it reached and sends it back.

**Without the SplatPipe app:** any COLMAP dataset works (a folder with `images/` and `sparse/0/`). Press **Other
folder**, pick it, then **Train 3D**. The splat and its log go to `<runs folder>/<dataset folder name>_lichtfeld/`
(**Show files** opens it).

## Where things go

All of these are inside the runs folder:

| Path | What it is |
|---|---|
| `<scene>/` | the scene job: `rig.json`, frames, the camera solve (`rig_model/`), starting splat (`base/base.ply`), `sync_check.jpg`, `focus_boxes.json` |
| `<run>_moments/` | the LichtFeld moments (`sequence/frame_*.ply`) |
| `<run>/sequence/frame_*.ply` | the 4D result, one PLY per frame |
| `<run>/spacetime.pt` | the 4D model (for web export) |
| `<run>/snapshots/step_N/` | the clip saved at steps 10,000 and 20,000 of **Train 4D** (other recipes: MCP `train_4d(extra="--save-every 10000")`); **Play step N** on the job plays it |
| `<scene>_prepare.log`, `<run>_job.log` | full logs of each job |
| `<run>/<run>_pan.mp4` | a pan video (**Render pan**) |

Jobs sent from the SplatPipe app live in its results folder (`C:\SplatPipe\Results\<job>\` by default, or an
earlier ComfyUI's `output\splatpipe\<job>\`). For a 3D job:

| Path | What it is |
|---|---|
| `dataset/` | the sharp frames and camera solve LichtFeld trains on (`images/`, `sparse/0/`) |
| `lichtfeld/status.json`, `lichtfeld/preview.png` | the live status and viewport picture the SplatPipe app shows |
| `lichtfeld/snapshots/` | the splat at the snapshot steps |
| `lichtfeld/<job>_lichtfeld.ply`, `<job>.sog` | the finished splat and its web file |
| `lichtfeld/train/` | LichtFeld's own training output (checkpoints, `metrics.csv`) |
| `lichtfeld/link.log` | the full log of the training job |

A 4D job keeps its scene in `<job>/scene/`, the trained clip in `<job>/<job>_<recipe>/`, and the live status in
`<job>/lichtfeld/status.json` (with `preview.png`).

The plugin finds this folder by itself (the SplatPipe app reports it in `%LOCALAPPDATA%\SplatPipe\comfyui.json`);
set it with MCP `settings(splatpipe_results=...)` only if it doesn't. In return the plugin writes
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
| gsplat build error on the first training (`Ninja is required`, `cl` not found) | **Setup > Save and check**: the `first build` line shows what's missing. Install Visual Studio Build Tools (Desktop development with C++) and a CUDA toolkit with the same major version as torch (13.x), then train again |
| `colmap` / `ffmpeg` not found | set them in **Setup**, then **Save and check** |
| External training stays empty | the stage hasn't started yet; it connects by itself a few seconds after the job's bar changes |
| `SplatPipe panel error: ...` | the panel caught an internal error; the traceback is in LichtFeld's log (`%USERPROFILE%\.lichtfeld\logs`) |

Only one job uses the GPU at a time; the others wait in the list. **Stop** ends a job, and **Clear finished** tidies
the list (logs and trained clips stay on disk; **4. Watch** still finds them).

## Automation (MCP)

Every action is also an MCP capability. Call it with `plugin_invoke {"capability": "splatpipe.<name>", "args": {...}}`
on LichtFeld's MCP server (`http://127.0.0.1:45677/mcp`), and list them with `plugin_list`. Misspelt arguments are
rejected, not ignored.

| Capability | Arguments |
|---|---|
| `prepare_4d` | `videos`, `out?`, `walkaround?`, `seconds?`, `fps?`, `start?`, `width?`, `held_out?`, `sync?` (auto, timestamps, audio, motion, events, none), `event_times?`, `base_steps?`, `then_recipe?` |
| `train_4d` | `job_dir`, `name?`, `seconds?`, `recipe?` (v8lean (default), focus (needs `focus_boxes`), v8fast, v8, v7), `stages?` (both, moments, spacetime), `iters?`, `moment_iters?`, `moment_splats?`, `motion?` (recycle25, recycle50, off), `use_flow?`, `fix_calibration?`, `moments?`, `scene?`, `extra?`, `focus_boxes?`, `watch?` |
| `focus_guide` | `job_dir`, `source?` (auto, points, base, moment), `moments?` |
| `clear_guide` | none |
| `focus_scene` | `path` (a run or moments folder, or a `.ply`): show one moment to draw boxes on |
| `add_focus_box` | `size?`, `center?`, `job_dir?` |
| `save_focus_boxes` | `out?`, `replace?` (keeps saved boxes not in the scene unless true); a running 4D training picks the file up |
| `forget_focus_boxes` | `file` |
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
| `train_4d_videos` | `videos`, `job_dir?`, `seconds?`, `start?`, `fps?`, `width?`, `sync?`, `recipe?`, `held_out?`, `walkaround?`, `base_steps?`, `train?` |
| `stop_link` | `job` (a SplatPipe job folder) |

The pipeline scripts read their tools from environment variables that the plugin sets for them:
`SPLATPIPE_FFMPEG`, `SPLATPIPE_COLMAP`, `SPLATPIPE_LICHTFELD`, `SPLATPIPE_LFS_PYTHON` and `SPLATPIPE_MCP_URL` (this
window's MCP server, so a changed MCP port works).

## Datasets and credits

The clips and tests in this README use these datasets. They are not part of the plugin, and each has its own licence.

- **Neural 3D Video** (flame steak, coffee martini, cut roasted beef): Meta Reality Labs Research. Tianye Li, Mira
  Slavcheva, Michael Zollhöfer, Simon Green, Christoph Lassner, Changil Kim, Tanner Schmidt, Steven Lovegrove, Michael
  Goesele, Richard Newcombe and Zhaoyang Lv, *Neural 3D Video Synthesis from Multi-view Video*, CVPR 2022.
  [github.com/facebookresearch/Neural_3D_Video](https://github.com/facebookresearch/Neural_3D_Video), licensed
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial).
- **ENeRF-Outdoor** (actor): Haotong Lin, Sida Peng, Zhen Xu, Yunzhi Yan, Qing Shuai, Hujun Bao and Xiaowei Zhou,
  *Efficient Neural Radiance Fields for Interactive Free-viewpoint Video*, SIGGRAPH Asia 2022, Zhejiang University.
  [github.com/zju3dv/ENeRF](https://github.com/zju3dv/ENeRF).
- The unsynchronized test set follows **Sync-NeRF** (Seoha Kim, Jeongmin Bae, Youngsik Yun, Hahyun Lee, Gun Bang and
  Youngjung Uh, *Sync-NeRF: Generalizing Dynamic NeRFs to Unsynchronized Videos*, AAAI 2024): the Neural 3D Video
  cameras, each started a random time late.

```bibtex
@inproceedings{li2022neural,
  title     = {Neural 3D Video Synthesis from Multi-view Video},
  author    = {Li, Tianye and Slavcheva, Mira and Zollh{\"o}fer, Michael and Green, Simon and Lassner, Christoph and
               Kim, Changil and Schmidt, Tanner and Lovegrove, Steven and Goesele, Michael and Newcombe, Richard and
               Lv, Zhaoyang},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2022}
}
```

## License

GPL-3.0 (see `LICENSE`), the same licence as LichtFeld Studio.
