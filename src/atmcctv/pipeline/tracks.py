"""Offline person tracking on a pass-1 `Scan`.

Detections are linked frame to frame with the Hungarian algorithm on a cost that mixes IoU and
normalised centre distance. Offline means we can afford a generous lost-track buffer and a final
merge of fragments that are close in time and space (people bending at the keypad are often missed
for a few frames). Appearance (ReID) stitching happens later on the visit-level tracks.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .scan import Scan


@dataclass
class Track:
    id: int
    frames: list[int] = field(default_factory=list)     # scan frame indices
    dets: list[int] = field(default_factory=list)       # scan detection indices

    def t(self, scan: Scan) -> np.ndarray:
        return scan.t[self.frames]

    def t_start(self, scan: Scan) -> float:
        return float(scan.t[self.frames[0]])

    def t_end(self, scan: Scan) -> float:
        return float(scan.t[self.frames[-1]])

    def boxes(self, scan: Scan) -> np.ndarray:
        return scan.boxes[self.dets]

    def kpts(self, scan: Scan) -> np.ndarray:
        return scan.kpts[self.dets]


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-9)


def _centre_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ca = (a[:, :2] + a[:, 2:]) / 2
    cb = (b[:, :2] + b[:, 2:]) / 2
    scale = np.maximum(a[:, None, 3] - a[:, None, 1], b[None, :, 3] - b[None, :, 1])
    return np.linalg.norm(ca[:, None] - cb[None], axis=-1) / np.maximum(scale, 1e-3)


def track(scan: Scan, min_conf: float = 0.35, lost_s: float = 4.0, max_cost: float = 0.85,
          min_len_s: float = 1.0) -> list[Track]:
    keep = np.nonzero(scan.conf >= min_conf)[0]
    by_frame: dict[int, list[int]] = {}
    for d in keep:
        by_frame.setdefault(int(scan.det_frame[d]), []).append(int(d))
    lost_frames = max(1, int(round(lost_s * scan.fps)))
    active: list[Track] = []
    done: list[Track] = []
    nid = 0
    for f in range(len(scan.t)):
        dets = by_frame.get(f, [])
        active_new = []
        for tr in active:
            (active_new if f - tr.frames[-1] <= lost_frames else done).append(tr)
        active = active_new
        if not dets:
            continue
        db = scan.boxes[dets]
        if active:
            tb = np.stack([scan.boxes[tr.dets[-1]] for tr in active])
            gap = np.array([f - tr.frames[-1] for tr in active], np.float64)
            # cost: 1 - IoU blended with centre distance; older tracks get a looser distance budget
            cost = 0.5 * (1 - _iou(tb, db)) + 0.5 * np.clip(_centre_dist(tb, db) / (0.6 + 0.15 * gap[:, None]), 0, 1)
            r, c = linear_sum_assignment(cost)
            matched = set()
            for i, j in zip(r, c):
                if cost[i, j] <= max_cost:
                    active[i].frames.append(f)
                    active[i].dets.append(dets[j])
                    matched.add(j)
            unmatched = [j for j in range(len(dets)) if j not in matched]
        else:
            unmatched = list(range(len(dets)))
        for j in unmatched:
            nid += 1
            active.append(Track(nid, [f], [dets[j]]))
    done.extend(active)
    out = [t for t in done if scan.t[t.frames[-1]] - scan.t[t.frames[0]] >= min_len_s or len(t.frames) >= 3]
    out.sort(key=lambda t: t.frames[0])
    for i, t in enumerate(out, 1):
        t.id = i
    return out
