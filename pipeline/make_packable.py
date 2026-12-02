"""Write a frame-by-frame clip's moments in its base splat's field order, for a packer that reads fields by position.

lfs_4d.py no longer writes this copy during training (it doubled the clip's disk use). Run this only when packing needs
it; every reader in this plugin looks fields up by name and uses sequence/ directly.

usage (SplatPipe's Python): python make_packable.py <run folder>   ->  <run>/sequence_packable/frame_*.ply
"""
import sys
from pathlib import Path

import numpy as np


def ply_fields(path):
    raw = Path(path).read_bytes()
    end = raw.index(b"end_header") + len(b"end_header")
    end += 2 if raw[end:end + 2] == b"\r\n" else 1
    head = raw[:end].decode("ascii", "replace")
    n = int(head.split("element vertex ")[1].split()[0])
    names = [ln.split()[-1] for ln in head.splitlines() if ln.startswith("property float")]
    return names, np.frombuffer(raw[end:end + n * 4 * len(names)], "<f4").reshape(n, len(names))


run = Path(sys.argv[1])
fields, _ = ply_fields(run / "base" / "base.ply")
(run / "sequence_packable").mkdir(exist_ok=True)
frames = sorted((run / "sequence").glob("frame_*.ply"))
for i, f in enumerate(frames):
    names, d = ply_fields(f)
    cols = np.stack([d[:, names.index(x)] if x in names else np.zeros(len(d), "<f4") for x in fields], 1).astype("<f4")
    head = ("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(cols)
            + "".join(f"property float {x}\n" for x in fields) + "end_header\n")
    (run / "sequence_packable" / f.name).write_bytes(head.encode() + cols.tobytes())
    if (i + 1) % 100 == 0 or i + 1 == len(frames):
        print(f"[packable] {i + 1}/{len(frames)}", flush=True)
