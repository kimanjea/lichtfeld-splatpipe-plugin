"""How much a frame-by-frame clip moves at each moment, read from its trained frames (CPU only, nothing is trained).

LichtFeld keeps each splat in the same slot from moment to moment (actor1 20 s: no slot re-used), so a splat's move
from moment k-1 to k is real. Every splat jitters a little each moment (median ~0.0005 on actor1, the background
re-settling); real motion is the visible splats that travel further than their own size and 5x that jitter:
  moving = how many such splats; travel = their summed move x visibility, in thousandths of the scene width.
High travel = the fast moments (more steps / more splats there). The first step toward doing this on the fly.

usage (SplatPipe's Python): python motion_curve.py <frame-by-frame run folder>
writes <run>/motion_curve.csv and <run>/motion_curve.svg
"""
import sys
from pathlib import Path

import numpy as np


def open_frame(path):
    raw = path.open("rb").read(16384)
    end = raw.index(b"end_header") + len(b"end_header")
    end += 2 if raw[end:end + 2] == b"\r\n" else 1
    head = raw[:end].decode("ascii", "replace")
    n = int(head.split("element vertex ")[1].split()[0])
    names = [ln.split()[-1] for ln in head.splitlines() if ln.startswith("property float")]
    rows = np.memmap(path, "<f4", "r", offset=end, shape=(n, len(names)))
    ix = {f: i for i, f in enumerate(names)}
    xyz = np.array(rows[:, [ix["x"], ix["y"], ix["z"]]], np.float32)
    vis = 1 / (1 + np.exp(-np.array(rows[:, ix["opacity"]], np.float32)))
    size = np.exp(np.array(rows[:, [ix["scale_0"], ix["scale_1"], ix["scale_2"]]], np.float32).max(1))
    return xyz, vis, size


run = Path(sys.argv[1])
frames = sorted((run / "sequence").glob("frame_*.ply"))
fps = 30.0
xyz0, vis0, size0 = open_frame(frames[0])
lo, hi = np.percentile(xyz0, 5, 0), np.percentile(xyz0, 95, 0)
scene = float(np.linalg.norm(hi - lo))
rows = []
for k in range(1, len(frames)):
    xyz, vis, size = open_frame(frames[k])
    d = np.linalg.norm(xyz - xyz0, axis=1)
    v = np.minimum(vis, vis0)
    mov = (d > np.maximum(size0, 5 * np.median(d))) & (v > 0.3)
    rows.append((k, k / fps, int(mov.sum()), float((d[mov] * v[mov]).sum() / scene * 1000)))
    xyz0, vis0, size0 = xyz, vis, size
    if k % 100 == 0:
        print(f"[motion] {k}/{len(frames) - 1}", flush=True)

(run / "motion_curve.csv").write_text("moment,seconds,moving_splats,travel\n"
                                       + "".join(f"{k},{t:.3f},{n},{m:.3f}\n" for k, t, n, m in rows))
k, t, n, m = (np.array(c) for c in zip(*rows))
order = np.argsort(m)[::-1]
print(f"[motion] scene width {scene:.2f}; travel median {np.median(m):.2f}, 90th pct {np.quantile(m, .9):.2f}, "
      f"max {m.max():.2f} at {t[order[0]]:.2f} s; moving splats median {int(np.median(n))}, max {n.max()}")
busy = t[m >= np.quantile(m, 0.9)]
spans, s0 = [], busy[0]
for a_, b_ in zip(busy, busy[1:]):
    if b_ - a_ > 0.2:
        spans.append((s0, a_)); s0 = b_
spans.append((s0, busy[-1]))
print("[motion] busiest 10% of moments fall in:", ", ".join(f"{a_:.1f}-{b_:.1f} s" for a_, b_ in spans))

# chart: two panels, one series each (no shared y-axis), light surface
W, PH, L, R, T0, GAP = 1100, 210, 60, 20, 34, 64
H = T0 + 2 * PH + GAP + 40
INK, INK2, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"
x = lambda s: L + (s - t[0]) / (t[-1] - t[0]) * (W - L - R)  # noqa: E731
svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
       f'font-family="Segoe UI, Arial, sans-serif"><rect width="{W}" height="{H}" fill="#ffffff"/>']
for p, (y, title, fmt) in enumerate(((m, "Motion: how far the moving splats travel each moment", "{:.0f}"),
                                     (n, "Moving splats each moment (visible, travelling further than their own size)",
                                      "{:.0f}"))):
    top = T0 + p * (PH + GAP)
    ymax = float(np.quantile(y, 0.995)) * 1.1 or 1.0
    yy = lambda v: top + PH - min(v, ymax) / ymax * PH  # noqa: E731
    svg.append(f'<text x="{L}" y="{top - 12}" fill="{INK}" font-size="14">{title}</text>')
    for i in range(5):
        gv = ymax * i / 4
        svg.append(f'<line x1="{L}" x2="{W - R}" y1="{yy(gv):.1f}" y2="{yy(gv):.1f}" stroke="{GRID}"/>'
                   f'<text x="{L - 8}" y="{yy(gv) + 4:.1f}" fill="{INK2}" font-size="11" text-anchor="end">'
                   f'{fmt.format(gv)}</text>')
    if p == 0:
        for a_, b_ in spans:
            svg.append(f'<rect x="{x(a_) - 1:.1f}" y="{top}" width="{max(2, x(b_) - x(a_) + 2):.1f}" height="{PH}" '
                       f'fill="{BLUE}" opacity="0.10"/>')
    pts = " ".join(f"{x(a_):.1f},{yy(b_):.1f}" for a_, b_ in zip(t, y))
    svg.append(f'<polyline points="{pts}" fill="none" stroke="{BLUE}" stroke-width="2" stroke-linejoin="round"/>')
    if p == 0:
        i = order[0]
        svg.append(f'<circle cx="{x(t[i]):.1f}" cy="{yy(m[i]):.1f}" r="5" fill="{BLUE}" stroke="#fff" stroke-width="2"/>'
                   f'<text x="{x(t[i]) + 9:.1f}" y="{yy(m[i]) + 4:.1f}" fill="{INK}" font-size="12">peak {t[i]:.2f} s</text>')
for s in range(0, int(t[-1]) + 1, 2):
    svg.append(f'<text x="{x(s):.1f}" y="{H - 22}" fill="{INK2}" font-size="11" text-anchor="middle">{s} s</text>')
svg.append(f'<text x="{W - R}" y="{H - 6}" fill="{INK2}" font-size="11" text-anchor="end">shaded: busiest 10% of '
           f'moments &#183; travel in thousandths of the scene width</text></svg>')
(run / "motion_curve.svg").write_text("\n".join(svg), encoding="utf-8")
print(f"[motion] wrote {run / 'motion_curve.csv'} and motion_curve.svg")
