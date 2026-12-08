"""Transaction-event detection: card insert and cash taken.

Inputs are a terminal `Session` (one person at one machine, from `terminal.engagement_sessions`) and
the video. Two signals are combined:

1. Pose (from the pass-1 scan): when the person's wrists enter the terminal zone.
2. Hand objects: an open-vocabulary detector (YOLOE) run on square crops around both wrists finds
   banknotes, bank cards, phones and wallets in the hands.

Rules (calibrated on PS04 demo footage, see docs):
- cash_taken: first onset of a sustained banknote run (>= `cash_min_hits` hits within
  `cash_window_s`) that starts after the first hand contact. Refined at a higher frame rate around the
  onset to the earliest frame with banknotes in a hand near the zone. Later separated runs are
  reported as additional withdrawals.
- card_insert: last frame with a card in a hand near the zone before the card disappears, searched
  in the first `card_search_s` seconds of the session. Without a card sighting it falls back to the
  first hand contact with the zone (method "first_contact", lower confidence).

Every event carries `method`, `confidence` and the evidence frame times so the UI can show why.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..media.decode import iter_frames
from .scan import L_WRI, R_WRI, Scan
from .terminal import Session, TerminalZone, raised_wrists
from .tracks import Track

HAND_CLASSES = ["banknote", "credit card", "mobile phone", "wallet"]


@dataclass
class EventParams:
    coarse_fps: float = 1.0
    fine_fps: float = 6.0
    fine_half_window_s: float = 3.0
    crop_frac: float = 0.45  # wrist crop side as a fraction of the person box height
    min_crop_px: int = 48
    note_conf: float = 0.45
    card_conf: float = 0.40
    cash_window_s: float = 4.0  # hits closer than this belong to one banknote run
    cash_min_hits: int = 3  # a run needs this many 1 fps hits (counting notes keeps them visible)
    cash_gap_s: float = 40.0  # a second withdrawal needs this much banknote-free time ...
    recontact_s: float = 8.0  # ... and a hand contact with the machine within this time before it
    pre_s: float = 8.0  # search starts this long before the session's first contact
    post_s: float = 6.0
    card_search_s: float = 25.0
    arrival_s: float = 6.0  # notes seen this soon after first contact were brought in, not dispensed
    zone_margin: float = 0.08


@dataclass
class Event:
    kind: str  # card_insert | cash_taken
    t: float  # seconds from clip start
    confidence: float
    method: str
    evidence: list[float] = field(default_factory=list)  # frame times supporting the event
    flags: list[str] = field(default_factory=list)  # session-level notes, e.g. cash_on_arrival

    def to_json(self) -> dict:
        return {
            "kind": self.kind,
            "t": round(self.t, 2),
            "confidence": round(self.confidence, 3),
            "method": self.method,
            "evidence": [round(x, 2) for x in self.evidence],
            "flags": self.flags,
        }


class HandObjectDetector:
    """YOLOE prompted with `HAND_CLASSES`; input is a list of BGR crops."""

    def __init__(self, weights: Path, device: int | str = 0, imgsz: int = 320, batch: int = 32):
        self.batch = batch
        from ultralytics import YOLOE

        cwd = os.getcwd()
        os.chdir(weights.parent)  # text encoder (MobileCLIP) is cached next to the weights
        try:
            self.model = YOLOE(str(weights))
            self.model.set_classes(HAND_CLASSES)
        finally:
            os.chdir(cwd)
        self.device, self.imgsz = device, imgsz

    def __call__(self, crops: list[np.ndarray]) -> list[dict[str, float]]:
        if not crops:
            return []
        out = []
        for i in range(0, len(crops), self.batch):
            for r in self.model.predict(
                crops[i : i + self.batch], conf=0.05, imgsz=self.imgsz, verbose=False, device=self.device
            ):
                best = dict.fromkeys(HAND_CLASSES, 0.0)
                if r.boxes is not None and len(r.boxes):
                    for c, p in zip(r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()):
                        best[HAND_CLASSES[c]] = max(best[HAND_CLASSES[c]], float(p))
                out.append(best)
        return out


@dataclass
class HandObs:
    t: float
    near_zone: bool  # at least one wrist near the terminal zone
    objects: dict[str, float]  # max confidence per class over both hands


def _interp_track(track: Track, scan: Scan, t: float) -> tuple[np.ndarray, np.ndarray]:
    tt = track.t(scan)
    k = int(np.argmin(np.abs(tt - t)))
    return track.boxes(scan)[k], track.kpts(scan)[k]


def hand_timeline(
    video: Path,
    src_size: tuple[int, int],
    scan: Scan,
    track: Track,
    zone: TerminalZone,
    detector: HandObjectDetector,
    t0: float,
    t1: float,
    fps: float,
    p: EventParams,
    input_args: tuple[str, ...] = (),
) -> list[HandObs]:
    W, H = src_size
    obs: list[HandObs] = []
    pending: list[tuple[float, bool, int]] = []  # (t, near, n_crops)
    crops: list[np.ndarray] = []
    for t, frame in iter_frames(video, src_size, fps=fps, t0=max(0.0, t0), t1=t1, input_args=input_args):
        box, kp = _interp_track(track, scan, t)
        side = max(p.min_crop_px, p.crop_frac * (box[3] - box[1]) * H)
        n = 0
        for w in (L_WRI, R_WRI):
            x, y, c = kp[w]
            if c < 0.2:
                continue
            cx, cy = x * W, y * H
            x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
            x1, y1 = int(min(W, cx + side / 2)), int(min(H, cy + side / 2))
            if x1 - x0 >= 16 and y1 - y0 >= 16:
                crops.append(frame[y0:y1, x0:x1])
                n += 1
        near = any(zone.contains(x, y, p.zone_margin) for x, y in raised_wrists(kp, box))
        pending.append((t, near, n))
    res = detector(crops)
    i = 0
    for t, near, n in pending:
        best = dict.fromkeys(HAND_CLASSES, 0.0)
        for r in res[i : i + n]:
            for k, v in r.items():
                best[k] = max(best[k], v)
        i += n
        obs.append(HandObs(t, near, best))
    return obs


def _runs(times: list[float], gap: float) -> list[list[float]]:
    runs: list[list[float]] = []
    for t in sorted(times):
        if runs and t - runs[-1][-1] <= gap:
            runs[-1].append(t)
        else:
            runs.append([t])
    return runs


def detect_events(
    video: Path,
    src_size: tuple[int, int],
    scan: Scan,
    track: Track,
    zone: TerminalZone,
    session: Session,
    detector: HandObjectDetector,
    p: EventParams | None = None,
    input_args: tuple[str, ...] = (),
) -> tuple[list[Event], list[HandObs]]:
    p = p or EventParams()
    t0, t1 = max(session.t_arrive, session.t_start - p.pre_s), session.t_end + p.post_s
    coarse = hand_timeline(video, src_size, scan, track, zone, detector, t0, t1, p.coarse_fps, p, input_args)
    events: list[Event] = []
    first_contact = next((o.t for o in coarse if o.near_zone), session.t_start)
    contacts = [o.t for o in coarse if o.near_zone]

    # ---------------------------------------------------------------- cash taken (one per withdrawal)
    # Notes already in hand on arrival (cash deposit, counting own money) must disappear for
    # `cash_gap_s` before a new run can count as cash taken from the machine.
    all_notes = [o.t for o in coarse if o.objects["banknote"] >= p.note_conf]
    on_arrival = [t for t in all_notes if t <= first_contact + p.arrival_s]
    flags: list[str] = []
    note_t = [t for t in all_notes if t >= first_contact]
    runs = [r for r in _runs(note_t, p.cash_window_s) if len(r) >= p.cash_min_hits]
    if len(on_arrival) >= 2:
        flags.append("cash_on_arrival")
        last_arrival = max(r[-1] for r in _runs(all_notes, p.cash_window_s) if r[0] <= first_contact + p.arrival_s)
        runs = [r for r in runs if r[0] - last_arrival >= p.cash_gap_s]
    starts: list[list[float]] = []
    last_note = -1e9
    for r in runs:
        recontact = any(r[0] - p.recontact_s <= c <= r[0] for c in contacts)
        if not starts or (r[0] - last_note >= p.cash_gap_s and recontact):
            starts.append([r[0], r[-1], len(r)])
        else:
            starts[-1][1], starts[-1][2] = r[-1], starts[-1][2] + len(r)
        last_note = r[-1]
    for k, (a, b, n) in enumerate(starts):
        fine = hand_timeline(
            video,
            src_size,
            scan,
            track,
            zone,
            detector,
            a - p.fine_half_window_s,
            a + p.fine_half_window_s,
            p.fine_fps,
            p,
            input_args,
        )
        hits = [o for o in fine if o.objects["banknote"] >= p.note_conf * 0.85]
        t_ev = hits[0].t if hits else a
        conf = float(np.clip(0.4 + 0.1 * n, 0.4, 0.95))
        if k:  # repeat runs are often re-counting; keep them as weaker candidates
            conf *= 0.6
        events.append(
            Event(
                "cash_taken",
                t_ev,
                conf,
                "hand_object" if k == 0 else "hand_object_repeat",
                [o.t for o in hits[:5]] or [a],
            )
        )

    # ---------------------------------------------------------------- card insert
    if session.t_arrive <= float(scan.t[0]) + 1.0:
        # The person was already at the machine when the recording starts: the insert is not on camera.
        flags.append("started_before_clip")
        events.sort(key=lambda e: e.t)
        for ev in events:
            ev.flags = list(flags)
        return events, coarse
    limit = first_contact + p.card_search_s
    if events:
        limit = min(limit, events[0].t)
    win = [o for o in coarse if first_contact - 6.0 <= o.t <= limit]
    card_t = [o.t for o in win if o.objects["credit card"] >= p.card_conf]
    if card_t:
        a = card_t[-1]
        fine = hand_timeline(
            video,
            src_size,
            scan,
            track,
            zone,
            detector,
            a - p.fine_half_window_s,
            a + p.fine_half_window_s,
            p.fine_fps,
            p,
            input_args,
        )
        seen = [o for o in fine if o.objects["credit card"] >= p.card_conf * 0.8]
        near_after = [o for o in fine if o.near_zone and seen and o.t >= seen[-1].t]
        t_ev = near_after[0].t if near_after else (seen[-1].t if seen else a)
        events.append(Event("card_insert", t_ev, 0.75, "hand_object", [o.t for o in seen[-5:]] or [a]))
    else:
        # Card insert is almost always the first action at the machine; the scan's 0.5 s pose grid
        # bounds the error of this estimate.
        events.append(Event("card_insert", first_contact, 0.5, "first_contact", [first_contact]))
    events.sort(key=lambda e: e.t)
    for ev in events:
        ev.flags = list(flags)
    return events, coarse
