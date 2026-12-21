"""Automatic ATM terminal-zone estimation.

A person using an ATM stands still with at least one wrist raised in front of the body for tens of
seconds. Passers-by move, people waiting keep their hands low. Accumulating the positions of raised
wrists of nearly stationary people over the whole clip therefore produces a heat map whose peaks are
the machines' interaction areas (keypad, card slot, cash slot, screen).

The zone is a box in normalised frame coordinates. Investigators can overwrite it per camera
(`Atm.rois_json["terminal"]`); the automatic estimate is the default.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .scan import L_HIP, L_SHO, L_WRI, R_HIP, R_SHO, R_WRI, Scan
from .tracks import Track

GRID = (128, 72)  # heat-map resolution (w, h)


@dataclass
class TerminalZone:
    box: tuple[float, float, float, float]  # x0, y0, x1, y1 normalised
    support_s: float  # seconds of raised-hand evidence inside the zone
    peak: tuple[float, float]  # heat-map maximum, normalised

    def contains(self, x: float, y: float, margin: float = 0.0) -> bool:
        x0, y0, x1, y1 = self.box
        return x0 - margin <= x <= x1 + margin and y0 - margin <= y <= y1 + margin

    def to_json(self) -> dict:
        return {
            "box": [round(v, 4) for v in self.box],
            "support_s": round(self.support_s, 1),
            "peak": [round(v, 4) for v in self.peak],
        }


def raised_wrists(kp: np.ndarray, box: np.ndarray, min_conf: float = 0.35) -> list[tuple[float, float]]:
    """Wrists held above hip level (or in the upper 65 % of the box when hips are not visible)."""
    out = []
    hips = [kp[i, 1] for i in (L_HIP, R_HIP) if kp[i, 2] >= min_conf]
    shoulders = [kp[i, 1] for i in (L_SHO, R_SHO) if kp[i, 2] >= min_conf]
    limit = min(hips) if hips else box[1] + 0.65 * (box[3] - box[1])
    for w in (L_WRI, R_WRI):
        x, y, c = kp[w]
        if c < min_conf:
            continue
        if y < limit and (not shoulders or y > min(shoulders) - 0.15 * (box[3] - box[1])):
            out.append((float(x), float(y)))
    return out


def stillness(track: Track, scan: Scan, window_s: float = 2.0) -> np.ndarray:
    """Per-sample stillness weight in [0, 1] from the box-centre speed (box heights per second)."""
    b = track.boxes(scan)
    t = track.t(scan)
    c = (b[:, :2] + b[:, 2:]) / 2
    h = np.maximum(b[:, 3] - b[:, 1], 1e-3)
    w = np.ones(len(t))
    for i in range(len(t)):
        j = np.nonzero(np.abs(t - t[i]) <= window_s)[0]
        if len(j) < 2:
            continue
        span = t[j[-1]] - t[j[0]]
        speed = np.linalg.norm(c[j[-1]] - c[j[0]]) / max(span, 1e-3) / h[i]
        w[i] = float(np.clip(1.0 - speed / 0.35, 0.0, 1.0))
    return w


def wrist_heatmap(scan: Scan, tracks: list[Track]) -> np.ndarray:
    gw, gh = GRID
    heat = np.zeros((gh, gw), np.float64)
    dt = 1.0 / scan.fps
    for tr in tracks:
        still = stillness(tr, scan)
        for k, d in enumerate(tr.dets):
            if still[k] <= 0:
                continue
            for x, y in raised_wrists(scan.kpts[d], scan.boxes[d]):
                gx, gy = int(np.clip(x * gw, 0, gw - 1)), int(np.clip(y * gh, 0, gh - 1))
                heat[gy, gx] += still[k] * dt
    return cv2.GaussianBlur(heat, (0, 0), 2.0)


def estimate_zones(
    scan: Scan, tracks: list[Track], rel_thresh: float = 0.25, min_support_s: float = 8.0, max_zones: int = 4
) -> tuple[list[TerminalZone], np.ndarray]:
    """Return terminal zones (strongest first) and the heat map used to find them."""
    heat = wrist_heatmap(scan, tracks)
    if heat.max() <= 0:
        return [], heat
    gw, gh = GRID
    mask = (heat >= rel_thresh * heat.max()).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    raw = cv2.resize(heat, (gw, gh))  # same grid; heat is already blurred seconds
    zones = []
    for k in range(1, n):
        x, y, w, h, _ = stats[k]
        comp = lab == k
        support = float(raw[comp].sum())
        if support < min_support_s:
            continue
        py, px = np.unravel_index(np.argmax(np.where(comp, heat, -1)), heat.shape)
        pad = 1.5
        zones.append(
            TerminalZone(
                box=(
                    max(0.0, (x - pad) / gw),
                    max(0.0, (y - pad) / gh),
                    min(1.0, (x + w + pad) / gw),
                    min(1.0, (y + h + pad) / gh),
                ),
                support_s=support,
                peak=((px + 0.5) / gw, (py + 0.5) / gh),
            )
        )
    zones.sort(key=lambda z: -z.support_s)
    return zones[:max_zones], heat


@dataclass
class Session:
    """One person's continuous use of one terminal zone."""

    track_id: int
    zone: int  # index into the zone list
    t_start: float  # first raised-hand sample in the zone
    t_end: float  # last raised-hand sample in the zone
    t_arrive: float  # track first seen
    t_leave: float  # track last seen
    engaged_s: float  # seconds with a hand in the zone

    @property
    def duration(self) -> float:
        return self.t_end - self.t_start

    def to_json(self) -> dict:
        return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def engagement_sessions(
    scan: Scan,
    tracks: list[Track],
    zones: list[TerminalZone],
    margin: float = 0.04,
    max_gap_s: float = 30.0,
    min_engaged_s: float = 6.0,
) -> list[Session]:
    """Per track and zone: runs of raised wrists inside the zone, gaps up to `max_gap_s` bridged."""
    out: list[Session] = []
    dt = 1.0 / scan.fps
    for tr in tracks:
        ts = tr.t(scan)
        hits: dict[int, list[float]] = {}
        for k, d in enumerate(tr.dets):
            for x, y in raised_wrists(scan.kpts[d], scan.boxes[d]):
                for zi, z in enumerate(zones):
                    if z.contains(x, y, margin):
                        hits.setdefault(zi, []).append(float(ts[k]))
                        break
        for zi, tt in hits.items():
            tt = sorted(set(tt))
            runs = [[tt[0], tt[0], 1]]
            for t in tt[1:]:
                if t - runs[-1][1] <= max_gap_s:
                    runs[-1][1] = t
                    runs[-1][2] += 1
                else:
                    runs.append([t, t, 1])
            for a, b, n in runs:
                if n * dt >= min_engaged_s:
                    out.append(Session(tr.id, zi, a, b + dt, float(ts[0]), float(ts[-1]) + dt, n * dt))
    out.sort(key=lambda s: s.t_start)
    return out
