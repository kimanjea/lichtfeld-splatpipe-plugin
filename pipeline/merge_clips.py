"""Join trained 4D clips end to end into one clip, for clips trained in time chunks (e.g. a 20 s video as four 5 s
runs): <out>/sequence/frame_00000.ply ... in order, playable in the sequencer like any trained clip.

Frames are hard links to the chunks' own files (no extra disk space; a copy where links aren't possible), so keep the
chunk runs. The chunks were trained separately: expect a small jump at each join.

usage: python merge_clips.py <out folder> <run 1> <run 2> ...   (each run has sequence/frame_*.ply)
"""
import argparse
import json
import os
import shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("runs", nargs="+")
a = ap.parse_args()

seqs = []
for r in a.runs:
    s = Path(r) / "sequence" if (Path(r) / "sequence").is_dir() else Path(r)
    frames = sorted(s.glob("frame_*.ply"))
    if not frames:
        raise SystemExit(f"[merge] no frames in {s}")
    seqs.append((s, frames))

out = Path(a.out) / "sequence"
out.mkdir(parents=True, exist_ok=True)
for old in out.glob("frame_*.ply"):
    old.unlink()
k, parts = 0, []
for s, frames in seqs:
    parts.append({"run": str(s.parent), "first_frame": k, "frames": len(frames)})
    for f in frames:
        dst = out / f"frame_{k:05d}.ply"
        try:
            os.link(f, dst)
        except OSError:
            shutil.copy2(f, dst)
        k += 1
    print(f"[merge] {s.parent.name}: {len(frames)} frames", flush=True)

fps = 30.0
try:
    fps = float(json.loads((seqs[0][0] / "train.json").read_text()).get("fps", fps))
except (OSError, ValueError):
    pass
(out / "train.json").write_text(json.dumps({"time_steps": k, "fps": fps, "merged_from": parts}, indent=1))
print(f"[merge] DONE {k} frames ({k / fps:.1f} s) -> {out}", flush=True)
