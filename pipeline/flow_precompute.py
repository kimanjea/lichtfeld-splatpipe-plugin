"""Optical flow for the flow-guided head start (lfs_4d.py --flow-dir): for every camera and every moment k in
[first, last], how each pixel moved from photo k-1 to photo k (OpenCV DIS, half size, grey).
Needs a Python with opencv-python-headless (the plugin's embedded Python can't load OpenCV).

usage: python flow_precompute.py <scene job> <out dir> <first> <last>
output: <out>/flow_<k:05d>.npy, float16 (cameras, H/2, W/2, 2) in half-size pixels, cameras in sorted name order
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

job, out, first, last = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
rig = json.loads((job / "rig.json").read_text())
images = Path(rig["images"])
cams = sorted(rig["cams"])
out.mkdir(parents=True, exist_ok=True)
(out / "cams.json").write_text(json.dumps(cams))
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)


def grey(c, k):
    im = cv2.imread(str(images / c / f"{k:05d}.jpg"), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2), interpolation=cv2.INTER_AREA)


t0 = time.time()
for k in range(first, last + 1):
    f = np.stack([dis.calc(grey(c, k - 1), grey(c, k), None) for c in cams]).astype(np.float16)
    np.save(out / f"flow_{k:05d}.npy", f)
    if (k - first) % 10 == 0 or k == last:
        print(f"[flow] moment {k - first + 1}/{last - first + 1}", flush=True)
print(f"[flow] {last - first + 1} moments x {len(cams)} cameras in {time.time() - t0:.1f} s -> {out}", flush=True)
