# SplatPipe 4DGS for LichtFeld Studio

Turn several synced camera videos into a moving (4D) Gaussian splat inside LichtFeld Studio, and watch every stage
train live.

> **Status: beta.** The workflow below runs end to end on the author's PC (Windows 11, RTX 4060 Ti 8 GB, LichtFeld
> 0.5.5). Installing the Python dependencies on a fresh PC is not verified yet: see [Known issues](#known-issues).

## What you need

- **LichtFeld Studio 0.5 or later** on Windows, with an **NVIDIA GPU** (8 GB is enough for 20 cameras).
- **COLMAP** (a CUDA build is fastest) and **ffmpeg**, on your PATH or set in the plugin's Settings.
- **Footage:** 2 to 30 cameras filming the same moment from fixed positions, one video file per camera, all in one
  folder (for example `cam01.mp4 ... cam20.mp4`). A single camera works only with a walkaround (below).
- **Optional but recommended:** a walkaround video, a slow walk around the still scene (nothing moving) with one
  camera. It gives the background many more angles. Needed for 1 to 5 cameras. Keep it **outside** the camera folder.

Filming tips: tripods, fixed exposure, shutter 1/100 or faster, focus locked, no time-lapse. Start all cameras
together and clap once on camera so they can be synced.

## 1. Open LichtFeld and install SplatPipe

1. Open LichtFeld Studio.
2. Open **Tools > Plugin Marketplace** (also the puzzle-piece button on the left toolbar).
3. Install SplatPipe, either way:
   - **From the marketplace:** find **SplatPipe 4DGS** and press **Install**.
   - **From GitHub:** in **GitHub URL or shorthand**, enter `kimanjea/lichtfeld-splatpipe-plugin` and press
     **Install Plugin**.

   LichtFeld creates the plugin's own Python environment and installs its dependencies. The first install can take
   several minutes (torch is large).
4. In the plugin list, press **Load** on SplatPipe, and tick **Load on Startup** so it is there every time you open
   LichtFeld.
5. A **SplatPipe** tab appears in the right-hand panel, next to Rendering, Training and External training. Click it.

## 2. Check the setup (first time only)

In the SplatPipe tab, open **Settings (tools)** and press **Check setup**. You should see:

- **Python ... ok** and **torch + gsplat + CUDA: ok**
- a path for **ffmpeg** and **COLMAP**

If something is missing, fill in its path and press **Save settings**. Set **Runs folder** to a fast local drive:
a 10-second clip writes tens of GB.

Every control in the panel explains itself when you hover over it.

## 3. Make a 4D splat

**Scene setup (from camera videos)**

1. **Camera videos:** press **Browse** and pick the folder with one video per camera.
2. **Walkaround video:** press **Browse** and pick it (optional).
3. **Scene name:** for example `kitchen_take1`.
4. **Clip length (s):** start with 3, then 10. **Start at (s):** where in the videos to begin.
5. **Sync:** auto. Choose *none* only if the cameras already start on the same frame.
6. Press **Set up scene**. The window must be empty: if something is loaded, use **File > New** first.

It extracts the frames, solves where the cameras are (COLMAP) and trains a starting splat live in the window.
Wait until the job under **Jobs** says **done**. If anything goes wrong, the reason appears at the top of the panel.

**Train**

1. **Scene job** is filled in for you. **Seconds:** the same clip length. **Recipe:** v8 lean.
2. **Speed:** **Base splats** 200,000, then press **Trim base**. **Steps per moment** 300. **4D steps** 7,000.
3. **Stages:** *LichtFeld moments only*, then press **Train 4DGS**. Watch it in **External training**.

**Focus box** (makes the moving parts sharper at no extra cost)

1. **Find the box by:** *cameras* for fixed cameras. Press **Auto box: where it moves most**. An orange box appears
   around the subject.
2. To adjust it: select **Focus N** in the scene and move or resize its crop box. **Add box** covers a pet or a
   second person. Then press **Save boxes**.
3. Keep the defaults on: **Train with focus boxes**, **Motion only inside the box**, **Copy overlap** 0.6,
   **Keep the subject solid**, **Box preference** 2, **Focus share** 0.5, **Focus from step 1**.

**4D training**

**Stages:** *4D (spacetime) only*, then **Train 4DGS**. It reuses the moments.

**Watch the result**

When the job says **done**, press **Play result**. Orbit, zoom and scrub in the sequencer. Stay within the angles
your cameras covered.

Typical times on an RTX 4060 Ti with 20 cameras: a 3-second clip takes about 20 minutes in total (setup 4, moments
5, 4D 9).

## Settings

| Setting | Default | What it is |
|---|---|---|
| Python | the plugin's `.venv` | a Python with torch + gsplat + CUDA |
| Runs folder | `~/SplatPipe/runs` | where training writes |
| ffmpeg | PATH | video extraction |
| COLMAP | PATH | camera solve |

## For agents (MCP)

Every panel action is also an MCP capability (`plugin_invoke`): `prepare_4d`, `train_4d`, `trim_base`,
`auto_focus_box`, `add_focus_box`, `save_focus_boxes`, `focus_scene`, `status`, `stop`, `watch`, `load_sequence`,
`export_web`, `settings`, `check_setup`, `run_script`.

## Known issues

- **Dependencies on a fresh PC are not verified.** The trainers need a CUDA build of torch and gsplat. gsplat compiles
  its CUDA code the first time it runs, which needs the CUDA toolkit and Visual Studio Build Tools. If **Check setup**
  says torch + gsplat + CUDA is not ready, point **Python** at an environment that has them.
- Only one result plays in the sequencer at a time; loading another replaces it.

## License

GPL-3.0 (see `LICENSE`), the same licence as LichtFeld Studio.
