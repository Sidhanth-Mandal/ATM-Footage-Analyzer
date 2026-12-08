"""Stage 1 presence finder, motion-gated (ported from the teammate v5 `extract_people_episodes`).

The person detector only runs on frames where something changed, plus a periodic heartbeat frame:

* frames are sampled at `coarse.motion.fps` and compared at 320x180 gray against an exponential moving
  average of the empty background (and against the previous sampled frame);
* a frame is "triggered" when at least `area_ratio` of its pixels differ from the background by more than
  `diff_thresh`, when it differs from the previous frame by `prev_diff_thresh` on average, or when the
  last heartbeat is `heartbeat_s` old (catches people standing completely still);
* triggered frames are detected in batches of `batch`; each person box is compared with the background
  inside the box (mean difference + ZNCC), so people printed on wall posters, which look exactly like the
  background, do not count;
* hits closer than `merge_gap_s` form one group; groups with fewer than `min_hits` hits are dropped (on
  clips longer than 6 s), groups made only of static boxes must have moved by `min_shift_px`, and each
  group is padded by `pad_s` and merged with overlapping neighbours.

Detection uses the same model, confidence, input size and minimum box height as the plain scan
(`coarse.prescan_*`), so only the gating, poster filter and grouping differ.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

SMALL = (320, 180)

# teammate v5 PipelineConfig values
DEFAULTS = {
    "fps": 2.0,
    "diff_thresh": 12.0,
    "area_ratio": 0.004,
    "prev_diff_thresh": 2.2,
    "heartbeat_s": 4.0,
    "poster_motion": 2.8,
    "poster_zncc": 0.77,
    "static_recent_s": 12.0,
    "min_shift_px": 12.0,
    "merge_gap_s": 5.0,
    "pad_s": 3.0,
    "min_hits": 2,
    "batch": 8,
    "bg_alpha": 0.03,
    "bg_alpha_empty": 0.05,
}


def motion_cfg(cfg) -> dict:
    over = cfg.coarse.get("motion") or {}
    return {k: type(v)(over.get(k, v)) for k, v in DEFAULTS.items()}


def box_motion(small: np.ndarray, bg: np.ndarray, box, full_w: int, full_h: int) -> tuple[float, float]:
    """(mean |frame - background|, ZNCC with the background) inside a person box, on the 320x180 frames."""
    sh, sw = small.shape
    x1 = max(0, min(sw - 1, int(box[0] * sw / full_w)))
    y1 = max(0, min(sh - 1, int(box[1] * sh / full_h)))
    x2 = max(x1 + 1, min(sw, int(box[2] * sw / full_w)))
    y2 = max(y1 + 1, min(sh, int(box[3] * sh / full_h)))
    p = small[y1:y2, x1:x2].astype(np.float32)
    b = bg[y1:y2, x1:x2].astype(np.float32)
    diff = float(np.mean(np.abs(p - b)))
    p0 = p - p.mean()
    b0 = b - b.mean()
    den = float(np.sqrt(np.sum(p0 * p0) * np.sum(b0 * b0))) + 1e-6
    return diff, float(np.sum(p0 * b0) / den)


@dataclass
class Hit:
    t: float
    moving: bool
    centres: list[tuple[float, float]]  # box centres in source pixels


Detect = Callable[[list[np.ndarray]], list[np.ndarray]]
"""Frames -> per frame an (N, 4) array of person boxes (xyxy, frame pixels)."""


class MotionGate:
    """Feed sampled frames in time order with `add`, call `finish`, then read `hits` / `windows`.

    `on_frame(frame, t, boxes_or_None)` is called once per frame in time order after its detection result is
    known (boxes is None for frames that were not triggered); the caller uses it for tamper checks.
    """

    def __init__(self, mc: dict, detect: Detect, src_w: int, on_frame: Callable | None = None):
        self.mc = mc
        self.detect = detect
        self.src_w = src_w
        self.on_frame = on_frame
        self.hits: list[Hit] = []
        self.bg: np.ndarray | None = None
        self.prev: np.ndarray | None = None
        self.last_heartbeat = -1e9
        self.last_motion_hit = -1e9
        self.pending: list[tuple[float, np.ndarray, np.ndarray, float]] = []
        self.n_frames = 0
        self.n_detected = 0

    def _centres(self, boxes, scale: float) -> list[tuple[float, float]]:
        return [(0.5 * (b[0] + b[2]) * scale, 0.5 * (b[1] + b[3]) * scale) for b in boxes]

    def add(self, t: float, frame: np.ndarray) -> None:
        mc = self.mc
        self.n_frames += 1
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), SMALL)
        if self.bg is None:
            self.bg = small.astype(np.float32)
            self.prev = small
            boxes = self.detect([frame])[0]
            self.n_detected += 1
            if len(boxes):
                scale = self.src_w / frame.shape[1]
                self.hits.append(Hit(t, False, self._centres(boxes, scale)))
            self.last_heartbeat = t
            if self.on_frame:
                self.on_frame(frame, t, boxes)
            return
        small_f = small.astype(np.float32)
        motion_ratio = float(np.mean(np.abs(small_f - self.bg) > mc["diff_thresh"]))
        diff_prev = float(np.mean(np.abs(small_f - self.prev.astype(np.float32))))
        self.prev = small
        is_motion = motion_ratio >= mc["area_ratio"] or diff_prev >= mc["prev_diff_thresh"]
        is_heartbeat = (t - self.last_heartbeat) >= mc["heartbeat_s"]
        if is_motion or is_heartbeat:
            if is_heartbeat:
                self.last_heartbeat = t
            self.pending.append((t, frame, small, motion_ratio))
            if len(self.pending) >= max(int(mc["batch"]), 1):
                self._flush()
            return
        if self.pending:
            self._flush()
        cv2.accumulateWeighted(small_f, self.bg, mc["bg_alpha"])
        if self.on_frame:
            self.on_frame(frame, t, None)

    def finish(self) -> None:
        self._flush()

    def _flush(self) -> None:
        if not self.pending:
            return
        mc = self.mc
        results = self.detect([p[1] for p in self.pending])
        self.n_detected += len(self.pending)
        for (t, frame, small, motion_ratio), boxes in zip(self.pending, results):
            fh, fw = frame.shape[:2]
            scale = self.src_w / fw
            moving, static = [], []
            for b in boxes:
                diff, zncc = box_motion(small, self.bg, b, fw, fh)
                if diff >= mc["poster_motion"] and zncc < mc["poster_zncc"]:
                    moving.append(b)
                else:
                    static.append((b, zncc))
            if moving:
                self.last_motion_hit = t
                self.hits.append(Hit(t, True, self._centres(moving, scale)))
            elif static:
                low = [b for b, z in static if z < mc["poster_zncc"]]
                if (t - self.last_motion_hit) <= mc["static_recent_s"] and low:
                    self.hits.append(Hit(t, False, self._centres(low, scale)))
                elif self.hits and not self.hits[-1].moving and (t - self.hits[-1].t) <= mc["merge_gap_s"]:
                    prev_c = self.hits[-1].centres[0]
                    cur_c = self._centres([static[0][0]], scale)[0]
                    if np.hypot(cur_c[0] - prev_c[0], cur_c[1] - prev_c[1]) >= mc["min_shift_px"]:
                        self.last_motion_hit = t
                        self.hits.append(Hit(t, True, [cur_c]))
            elif motion_ratio < mc["area_ratio"]:
                cv2.accumulateWeighted(small.astype(np.float32), self.bg, mc["bg_alpha_empty"])
            if self.on_frame:
                self.on_frame(frame, t, boxes)
        self.pending.clear()

    def groups(self, clip_duration: float) -> list[list[Hit]]:
        """Hit groups that count as a person being present (posters and single blips removed)."""
        mc = self.mc
        if not self.hits:
            return []
        groups: list[list[Hit]] = [[self.hits[0]]]
        for h in self.hits[1:]:
            if h.t - groups[-1][-1].t <= mc["merge_gap_s"]:
                groups[-1].append(h)
            else:
                groups.append([h])
        out = []
        for g in groups:
            if len(g) < mc["min_hits"] and clip_duration > 6.0:
                continue
            if any(h.moving for h in g):
                out.append(g)
            elif len(g) >= 2:
                xs = [h.centres[0][0] for h in g if h.centres]
                ys = [h.centres[0][1] for h in g if h.centres]
                if xs and (max(xs) - min(xs) >= mc["min_shift_px"] or max(ys) - min(ys) >= mc["min_shift_px"]):
                    out.append(g)
        return out


def motion_presence_windows(
    src,
    registry,
    cfg,
    progress: Callable[[float, str], None] | None = None,
    t0: float = 0.0,
    t1: float | None = None,
    extras: dict | None = None,
) -> list[tuple[float, float]]:
    """Same contract as `persons.presence_windows` (which dispatches here when `coarse.presence: motion`)."""
    from ..media.decode import iter_frames
    from .bodycap import TamperMonitor, static_ghosts
    from .detview import detview
    from .persons import merge_windows

    mc = motion_cfg(cfg)
    model = registry.person_pose()
    conf = float(cfg.coarse.get("prescan_conf", 0.20))
    imgsz = int(cfg.coarse.get("prescan_imgsz", 480))
    min_h = float(cfg.coarse.get("prescan_min_h", 0.05))
    width = int(cfg.coarse.get("prescan_width", 960))
    st = float(getattr(src, "start_time", 0.0))
    hi = t1 if t1 is not None else st + src.duration
    span = max(1e-6, hi - t0)
    tamper = TamperMonitor()
    frame_boxes: list[np.ndarray] = []  # normalised boxes of every detected frame (static-ghost statistics)

    def detect(frames: list[np.ndarray]) -> list[np.ndarray]:
        views = [detview(f, cfg)[0] for f in frames]
        res = model.predict(
            views,
            classes=[0],
            conf=conf,
            quantize=registry.precision,
            verbose=False,
            imgsz=imgsz,
            device=registry.device,
        )
        out = []
        for f, r in zip(frames, res):
            nb = np.zeros((0, 4), np.float32)
            if r.boxes is not None and len(r.boxes):
                xy = r.boxes.xyxy.cpu().numpy().astype(np.float32)
                hh, ww = f.shape[:2]
                norm = xy / np.array([ww, hh, ww, hh], np.float32)
                keep = (norm[:, 3] - norm[:, 1]) >= min_h
                nb = xy[keep]
                frame_boxes.append(norm[keep])
            else:
                frame_boxes.append(nb)
            out.append(nb)
        if progress and frames:
            progress(min(0.99, (last_t[0] - t0) / span), f"presence scan {last_t[0]:.0f}/{hi:.0f} s")
        return out

    def on_frame(frame: np.ndarray, t: float, boxes) -> None:
        tamper.update(frame, t, boxes is not None and len(boxes) > 0)

    last_t = [t0]
    gate = MotionGate(mc, detect, int(src.width), on_frame)
    # FFmpeg pipe (threaded decode + fps/scale filters); its time grid starts at the stream start.
    for t, frame in iter_frames(
        src.path, (src.width, src.height), mc["fps"], width=width, t0=max(0.0, t0 - st), t1=max(0.0, hi - st)
    ):
        last_t[0] = t + st
        gate.add(t + st, frame)
    gate.finish()
    ghosts = static_ghosts(frame_boxes, len(frame_boxes)) if bool(cfg.coarse.get("ghost_filter", True)) else []
    if extras is not None:
        extras.setdefault("tamper", []).extend(tamper.events())
        extras.setdefault("ghosts", []).extend([[round(float(v), 4) for v in g] for g in ghosts])
        extras.setdefault("presence_stats", []).append(
            {"backend": "motion", "frames": gate.n_frames, "detected_frames": gate.n_detected}
        )
    spans = [(g[0].t, g[-1].t) for g in gate.groups(float(src.duration))]
    return merge_windows(spans, 0.0, mc["pad_s"], t0, hi)
