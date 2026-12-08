"""Body crops, scene snapshots, static-ghost (wall poster) filtering and camera-tamper checks.

Everything here runs inside the coarse pass on frames that are already decoded, so it adds no decoding.

* `BodyCapture` keeps, per raw tracker id, the sharpest person crop in each 1-second bucket (JPEG bytes),
  so the best few time-separated views of every track are available without re-decoding the clip.
* `SceneCapture` keeps a few evenly spaced full frames per presence window (for the episode audit).
* `TamperMonitor` flags lens covering / spraying / defocus (edge-energy collapse or uniform occlusion).
* `static_ghosts` / `is_ghost_track` reject person detections that never move (people printed on posters).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

JPEG_Q = 92


def sharpness(crop: np.ndarray) -> float:
    """Laplacian variance on a height-normalised gray crop (comparable across box sizes)."""
    if crop.size == 0:
        return 0.0
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    h = g.shape[0]
    if h > 256:
        g = cv2.resize(g, (max(1, int(g.shape[1] * 256 / h)), 256), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_32F).var())


def overlap_ratio(i: int, boxes: np.ndarray) -> float:
    """Largest fraction of box i covered by any other box."""
    b = boxes[i]
    area = max(1.0, float((b[2] - b[0]) * (b[3] - b[1])))
    best = 0.0
    for j, o in enumerate(boxes):
        if j == i:
            continue
        iw = min(b[2], o[2]) - max(b[0], o[0])
        ih = min(b[3], o[3]) - max(b[1], o[1])
        if iw > 0 and ih > 0:
            best = max(best, float(iw * ih) / area)
    return best


def crop_quality(area: float, sharp: float, conf: float, overlap: float, edge_cut: bool) -> float:
    q = math.log1p(area) * math.log1p(sharp + 1.0) * conf * (1.0 - 0.65 * overlap)
    return q * (0.8 if edge_cut else 1.0)


@dataclass
class Cand:
    q: float
    pts: float
    jpg: bytes
    bbox: np.ndarray  # frame coords
    kpts: np.ndarray  # (17, 3) frame coords


class BodyCapture:
    """Best crop per (raw track id, 1 s bucket); at most `max_buckets` buckets per raw id."""

    def __init__(self, min_w: int = 28, min_h: int = 56, bucket_s: float = 1.0, max_buckets: int = 24):
        self.min_w, self.min_h = min_w, min_h
        self.bucket_s = bucket_s
        self.max_buckets = max_buckets
        self.cands: dict[int, dict[int, Cand]] = {}

    def add_frame(
        self, frame: np.ndarray, pts: float, uids: list[int], boxes: np.ndarray, confs: np.ndarray, kpts: np.ndarray
    ) -> None:
        H, W = frame.shape[:2]
        for i, u in enumerate(uids):
            x0, y0, x1, y1 = [int(round(float(v))) for v in boxes[i]]
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
            bw, bh = x1 - x0, y1 - y0
            if bw < self.min_w or bh < self.min_h:
                continue
            crop = frame[y0:y1, x0:x1]
            ov = overlap_ratio(i, boxes)
            edge = x0 <= 1 or x1 >= W - 1 or y1 >= H - 1
            q = crop_quality(bw * bh, sharpness(crop), float(confs[i]), ov, edge)
            b = int(pts // self.bucket_s)
            per = self.cands.setdefault(u, {})
            old = per.get(b)
            if old is not None and old.q >= q:
                continue
            if old is None and len(per) >= self.max_buckets:
                worst = min(per, key=lambda k: per[k].q)
                if per[worst].q >= q:
                    continue
                del per[worst]
            ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
            if ok:
                per[b] = Cand(
                    q,
                    float(pts),
                    buf.tobytes(),
                    np.array([x0, y0, x1, y1], np.float32),
                    np.asarray(kpts[i], np.float32).copy(),
                )

    def for_uids(self, uids: set[int]) -> list[Cand]:
        out: list[Cand] = []
        for u in uids:
            out.extend(self.cands.get(u, {}).values())
        return out


def pick_keyframes(cands: list[Cand], k: int = 5, min_gap_s: float = 1.0) -> list[Cand]:
    """Top-k by quality with >= min_gap_s between picks, returned in time order."""
    ranked = sorted(cands, key=lambda c: -c.q)
    chosen: list[Cand] = []
    for c in ranked:
        if all(abs(c.pts - o.pts) >= min_gap_s for o in chosen):
            chosen.append(c)
            if len(chosen) >= k:
                break
    for c in ranked:  # fill up if the track is too short for the spacing rule
        if len(chosen) >= k:
            break
        if c not in chosen:
            chosen.append(c)
    return sorted(chosen, key=lambda c: c.pts)


def visibility_and_upper(bbox: np.ndarray, kpts: np.ndarray | None) -> tuple[str, tuple[int, int, int, int]]:
    """FULL_BODY / UPPER_BODY_ONLY / HEAD_SHOULDERS_ONLY plus a shoulder-to-hip box in crop coordinates."""
    x0, y0, x1, y1 = [float(v) for v in bbox]
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    up = (0, 0, int(bw), int(min(bh, 0.62 * bh)))
    if kpts is None or len(kpts) < 17 or not np.any(kpts[:, 2] > 0):
        ar = bh / bw
        tier = "FULL_BODY" if ar >= 1.65 else ("UPPER_BODY_ONLY" if ar >= 1.0 else "HEAD_SHOULDERS_ONLY")
        return tier, up

    def ok(i: int) -> bool:
        return float(kpts[i][2]) >= 0.3

    sh = ok(5) or ok(6)
    hip = ok(11) or ok(12)
    leg = ok(13) or ok(14) or ok(15) or ok(16)
    if sh and hip and leg:
        tier = "FULL_BODY"
    elif sh and (hip or bh / bw >= 0.9):
        tier = "UPPER_BODY_ONLY"
    else:
        tier = "HEAD_SHOULDERS_ONLY"
    sh_y = [float(kpts[i][1]) - y0 for i in (5, 6) if ok(i)]
    hip_y = [float(kpts[i][1]) - y0 for i in (11, 12) if ok(i)]
    if sh_y:
        top = max(0.0, min(sh_y) - 0.12 * bh)
        bot = min(bh, max(hip_y) + 0.08 * bh) if hip_y else min(bh, min(sh_y) + 0.48 * bh)
        if bot > top + 20:
            up = (0, int(top), int(bw), int(bot))
    return tier, up


class SceneCapture:
    """Up to `per_window` full frames per presence window, spaced by max(window/5, 2.5 s), only with people."""

    def __init__(self, per_window: int = 6, max_side: int = 768):
        self.per_window = per_window
        self.max_side = max_side
        self.shots: dict[int, list[tuple[float, bytes]]] = {}
        self._last: dict[int, float] = {}

    def maybe_add(self, wi: int, w_dur: float, pts: float, frame: np.ndarray, n_people: int) -> None:
        if n_people <= 0:
            return
        lst = self.shots.setdefault(wi, [])
        if len(lst) >= self.per_window:
            return
        if pts - self._last.get(wi, -1e9) < max(w_dur / 5.0, 2.5):
            return
        h, w = frame.shape[:2]
        img = frame
        if max(h, w) > self.max_side:
            s = self.max_side / float(max(h, w))
            img = cv2.resize(frame, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            lst.append((float(pts), buf.tobytes()))
            self._last[wi] = pts


# ------------------------------------------------------------------ tamper


def _edge_energy(g: np.ndarray) -> float:
    gx = cv2.absdiff(g[:, 1:], g[:, :-1])
    gy = cv2.absdiff(g[1:, :], g[:-1, :])
    return float(np.count_nonzero(gx > 18) + np.count_nonzero(gy > 18))


@dataclass
class TamperMonitor:
    """Camera obstruction check on 320x180 gray frames from the presence scan (CPU, ~0.3 ms/frame)."""

    min_dur_s: float = 2.5
    max_gap_s: float = 2.5
    hits: list[tuple[float, str, float]] = field(default_factory=list)
    _bg_edges: float | None = None

    def update(self, frame: np.ndarray, pts: float, person_present: bool) -> None:
        g = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (320, 180), interpolation=cv2.INTER_AREA)
        e = _edge_energy(g)
        if self._bg_edges is None:
            self._bg_edges = e
            return
        hit = None
        if self._bg_edges > 300.0 and e < 0.20 * self._bg_edges:
            hit = ("edge_density_collapse", round(1.0 - e / self._bg_edges, 3))
        else:
            gh, gw = 36, 64
            low = sum(
                1
                for r in range(5)
                for c in range(5)
                if float(np.std(g[r * gh : (r + 1) * gh, c * gw : (c + 1) * gw])) < 4.5
            )
            if low >= 22:
                hit = ("uniform_occlusion", round(low / 25.0, 3))
        if hit:
            self.hits.append((pts, hit[0], hit[1]))
        elif not person_present:
            self._bg_edges = 0.9 * self._bg_edges + 0.1 * e

    def events(self) -> list[dict]:
        out: list[dict] = []
        if not self.hits:
            return out
        groups = [[self.hits[0]]]
        for h in self.hits[1:]:
            if h[0] - groups[-1][-1][0] <= self.max_gap_s and h[1] == groups[-1][-1][1]:
                groups[-1].append(h)
            else:
                groups.append([h])
        for g in groups:
            if g[-1][0] - g[0][0] >= self.min_dur_s:
                out.append(
                    {
                        "t_start": round(g[0][0], 2),
                        "t_end": round(g[-1][0], 2),
                        "reason": g[0][1],
                        "score": round(float(np.mean([x[2] for x in g])), 3),
                    }
                )
        return out


# ------------------------------------------------------------------ static ghosts (posters)


def static_ghosts(
    frame_boxes: list[np.ndarray], n_frames: int, min_frac: float = 0.6, min_n: int = 20, tol: float = 0.005
) -> list[np.ndarray]:
    """Normalised person boxes that sit still in >= min_frac of all scanned frames (posters, mannequins).

    frame_boxes: per scanned frame, an (N, 4) array of normalised xyxy boxes.
    """
    if n_frames < min_n:
        return []
    allb = [b for fb in frame_boxes for b in fb]
    ghosts: list[np.ndarray] = []
    used = np.zeros(len(allb), bool)
    arr = np.asarray(allb, np.float32).reshape(-1, 4)
    for i in range(len(arr)):
        if used[i]:
            continue
        d = np.abs(arr - arr[i]).max(axis=1)
        m = d < 3 * tol
        if m.sum() < max(min_n, min_frac * n_frames):
            used |= m
            continue
        grp = arr[m]
        if float(grp.std(axis=0).max()) < tol:
            ghosts.append(grp.mean(axis=0))
        used |= m
    return ghosts


def is_ghost_box(b: np.ndarray, ghosts: list[np.ndarray], tol: float = 0.015) -> bool:
    return any(float(np.abs(b - g).max()) < tol for g in ghosts)


def _zncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32) - a.mean()
    b = b.astype(np.float32) - b.mean()
    return float((a * b).sum() / (math.sqrt(float((a * a).sum()) * float((b * b).sum())) + 1e-6))


def is_ghost_track(boxes: np.ndarray, cands: list[Cand], frame_h: int, duration: float) -> bool:
    """A track whose box never moves (< ~1.5 px at 1080p) and whose appearance never changes."""
    if len(boxes) < 3 or duration < 5.0 or len(cands) < 2:
        return False
    if float(np.asarray(boxes, np.float32).std(axis=0).max()) >= 0.0015 * frame_h:
        return False
    cs = sorted(cands, key=lambda c: c.pts)
    a = cv2.imdecode(np.frombuffer(cs[0].jpg, np.uint8), cv2.IMREAD_GRAYSCALE)
    b = cv2.imdecode(np.frombuffer(cs[len(cs) // 2 if len(cs) > 2 else -1].jpg, np.uint8), cv2.IMREAD_GRAYSCALE)
    if a is None or b is None:
        return False
    a, b = cv2.resize(a, (48, 96)), cv2.resize(b, (48, 96))
    return _zncc(a, b) > 0.9
