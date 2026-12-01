"""Where SplatPipe's pipeline finds its tools, on any PC. Nothing is hard-coded: each tool comes from an environment
variable (the plugin sets them from its settings / the running LichtFeld), else the PATH.

  SPLATPIPE_FFMPEG     ffmpeg executable              (else `ffmpeg` on PATH)
  SPLATPIPE_FFPROBE    ffprobe executable             (else next to ffmpeg, else `ffprobe` on PATH)
  SPLATPIPE_COLMAP     COLMAP executable (CUDA build) (else `colmap` on PATH)
  SPLATPIPE_LICHTFELD  LichtFeld-Studio executable    (the plugin passes the running one)
  SPLATPIPE_LFS_PYTHON LichtFeld's python folders, os.pathsep-separated (lichtfeld_sessions; the plugin passes them)
  SPLATPIPE_MCP_URL    the LichtFeld window's MCP server (the plugin passes its own; else 127.0.0.1:45677)

Importing this module also puts the pipeline folder itself on sys.path, so the vendored helpers (colmap_io,
colmap_bin, gsplat_moments) import from here.
"""
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def _tool(env, name):
    v = os.environ.get(env, "").strip().strip('"')
    if v:
        return v
    return shutil.which(name) or name


FFMPEG = _tool("SPLATPIPE_FFMPEG", "ffmpeg")
_probe_next = Path(FFMPEG).with_name("ffprobe" + Path(FFMPEG).suffix) if Path(FFMPEG).suffix else None
FFPROBE = os.environ.get("SPLATPIPE_FFPROBE") or (str(_probe_next) if _probe_next and _probe_next.exists() else None) \
    or shutil.which("ffprobe") or "ffprobe"
COLMAP = _tool("SPLATPIPE_COLMAP", "colmap")
LICHTFELD = _tool("SPLATPIPE_LICHTFELD", "LichtFeld-Studio")


def add_lichtfeld_python():
    """Make LichtFeld's own python modules (lichtfeld_sessions) importable. Appended, never inserted: LichtFeld's
    python312 .pyd files must not shadow this interpreter's own packages."""
    for p in filter(None, os.environ.get("SPLATPIPE_LFS_PYTHON", "").split(os.pathsep)):
        if p not in sys.path:
            sys.path.append(p)
