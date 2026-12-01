"""Live training view in LichtFeld Studio for SplatPipe's own trainers (spacetime 4D, moment-by-moment 4D, ...).

Uses LichtFeld's own local session protocol (lichtfeld_sessions, the one the Blender extension uses), so a run shows
up in LichtFeld's **External training** tab: pick it, click View training, and the splat updates live in the viewport
(navigable), with the trainer's step / total as the progress line. Training never depends on it: every call is
guarded, and a viewer only receives a snapshot when one is connected.

    from live_view import LiveView
    lv = LiveView("Spacetime 4D: coffee 3 s", cameras=cam_list, iterations=30000)
    ...
    if lv.due():
        lv.publish(means, log_scales, quats, logit_opacity, sh, iteration, note="moment 42")
    ...
    lv.finish()

cam_list: [{"name", "c2w" (4x4, COLMAP/data space), "fx", "fy", "cx", "cy", "width", "height"}]
Arrays may be torch tensors or numpy; sh is (N, K, 3) with the DC term first (gsplat / 3DGS layout).
"""
import sys
import time

__import__("sys").path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import _paths  # noqa: E402,F401  (tool paths, vendored helpers on sys.path)
_paths.add_lichtfeld_python()      # appended, never inserted (LichtFeld's .pyd must not win)


def _np(x):
    import numpy as np
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


class LiveView:
    def __init__(self, label, *, cameras=None, iterations=0, dataset="", interval=2.0, limit=400_000, degree=1):
        self.ok = False
        self.interval, self.limit, self.degree = interval, limit, degree
        self.last = 0.0
        self.iterations = iterations
        try:
            from lichtfeld_sessions.transport import SessionPublisher
            from lichtfeld_sessions import geometry
            self.pub = SessionPublisher({"label": label, "dataset": dataset, "source": "splatpipe",
                                         "backend": sys.executable, "state": "training",
                                         "iteration": 0, "iterations": iterations,
                                         "preview_limit": limit, "preview_sh_degree": degree})
            if cameras:
                geo = {"schema": geometry.SCHEMA, "source_frame": "lichtfeld-visualizer",
                       "data_to_source": [list(r) for r in geometry.FLIP],
                       "model_to_data": [list(r) for r in geometry.IDENTITY],
                       "cameras": [{"name": c["name"], "camera_to_data": [list(map(float, r)) for r in c["c2w"]],
                                    "fx": float(c["fx"]), "fy": float(c["fy"]), "cx": float(c["cx"]),
                                    "cy": float(c["cy"]), "width": int(c["width"]), "height": int(c["height"])}
                                   for c in cameras]}
                geometry.publish(self.pub, geo)
            self.ok = True
            print(f"[live] LichtFeld External training: '{label}' is listed (session {self.pub.id[:8]})", flush=True)
        except Exception as e:  # never let the viewer break training
            print(f"[live] live view unavailable: {e}", flush=True)

    @property
    def watching(self):
        return self.ok and self.pub.has_clients

    def due(self):
        return self.ok and time.monotonic() - self.last >= self.interval and self.pub.has_clients

    def progress(self, iteration, **status):
        if self.ok:
            try:
                self.pub.update(flush=False, iteration=int(iteration), iterations=int(self.iterations), **status)
            except Exception:
                pass

    def publish(self, means, log_scales, quats, logit_opacity, sh, iteration, **status):
        if not self.ok:
            return
        self.last = time.monotonic()
        try:
            import numpy as np
            from lichtfeld_sessions.capture import spatial_indices
            m = _np(means)
            keep = spatial_indices(m, self.limit) if len(m) > self.limit else None
            pick = (lambda a: a[keep]) if keep is not None else (lambda a: a)
            sh = _np(sh)
            k = min(sh.shape[1], (self.degree + 1) ** 2)
            arrays = {"means": pick(m), "scale": pick(_np(log_scales)), "rotation": pick(_np(quats)),
                      "opacity": pick(_np(logit_opacity)).reshape(-1, 1), "sh": np.ascontiguousarray(pick(sh)[:, :k])}
            arrays = {key: np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0) for key, v in arrays.items()}
            self.pub.publish(arrays, int(iteration), update_progress=False)
            self.pub.update(flush=False, iteration=int(iteration), iterations=int(self.iterations),
                            count=int(len(m)), error="", **status)
        except Exception as e:
            try:
                self.pub.update(flush=False, error=str(e)[:300])
            except Exception:
                pass

    def finish(self, state="completed", **values):
        if self.ok:
            try:
                self.pub.finish(state, **values)
            except Exception:
                pass
