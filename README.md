# SplatPipe 4DGS for LichtFeld Studio

Train moving (4D) Gaussian splats from 1 to 30 synced cameras inside LichtFeld Studio, and watch every stage live.

## What it does

1. **Scene setup** (`splatpipe.prepare_4d`)
   - Syncs the camera videos by timestamps, audio (GCC-PHAT) or motion.
   - Extracts the same moments from every camera.
   - Solves the cameras with COLMAP.
   - Trains a starting splat in the LichtFeld window.
   - Calibrated captures (EasyMocap / ENeRF: `intri.yml`, `extri.yml`, `images/<cam>/`) import directly, with no solve.
2. **4D training** (`splatpipe.train_4d`)
   - LichtFeld trains the clip moment by moment.
   - SplatPipe's spacetime trainer then turns it into one 4D splat, where every splat has its own moment, lifetime
     and motion.
   - Both stages stream into LichtFeld's **External training** panel.
3. **Focus box**
   - A box around the subject (the actor, what they handle, a pet), found automatically or drawn in the scene.
   - Spare splats move into the box and training draws only the box in its focus steps: sharper motion with the
     same steps and the same splat count.
4. **Playback and export**
   - Plays the result as a PLY sequence in the sequencer.
   - Exports a compact web clip (F4ST).

Every control in the **SplatPipe** panel is also an MCP capability (`plugin_invoke`), so an agent can run the whole
workflow: `prepare_4d`, `train_4d`, `auto_focus_box`, `add_focus_box`, `save_focus_boxes`, `trim_base`, `status`,
`stop`, `watch`, `load_sequence`, `export_web`, `settings`, `check_setup`.

## Requirements

- LichtFeld Studio 0.5 or later (tested on 0.5.5).
- An NVIDIA GPU with CUDA. 8 GB is enough for a 10-second, 20-camera clip.
- The plugin's Python dependencies (installed by LichtFeld from `pyproject.toml`): torch, gsplat, numpy, pillow,
  scipy. gsplat compiles its CUDA kernels on first use, which needs the CUDA toolkit and a C++ compiler
  (Visual Studio Build Tools on Windows).
- COLMAP (a CUDA build is fastest) and ffmpeg, on the PATH or set in the panel's **Settings**.

## Quick start

1. Install SplatPipe from the LichtFeld plugin marketplace and open the **SplatPipe** panel.
2. **Settings**: press **Check setup**. Set the Python, COLMAP or ffmpeg path if any is missing, and choose a runs
   folder on a fast drive (training writes tens of GB per 10-second clip).
3. **Scene setup**: run `prepare_4d` on a folder of camera videos (or a calibrated capture).
4. In the panel: pick the scene job, set **Seconds**, then **Train 4DGS**. Use the **Speed** and **Focus box**
   sections to tune. A 3-second, 20-camera clip takes about 15 minutes on an RTX 4060 Ti.
5. Watch both stages in **External training**, then play the result with `load_sequence`.

## Settings

| Setting | Default | What it is |
|---|---|---|
| Python | the plugin's `.venv` | a Python with torch + gsplat + CUDA |
| Runs folder | `~/SplatPipe/runs` | where training writes |
| ffmpeg | PATH | video extraction |
| COLMAP | PATH | camera solve |

The pipeline scripts read the same tools from environment variables (`SPLATPIPE_FFMPEG`, `SPLATPIPE_COLMAP`,
`SPLATPIPE_LICHTFELD`, `SPLATPIPE_LFS_PYTHON`), which the plugin sets for them.

## License

GPL-3.0 (see `LICENSE`), the same licence as LichtFeld Studio.
