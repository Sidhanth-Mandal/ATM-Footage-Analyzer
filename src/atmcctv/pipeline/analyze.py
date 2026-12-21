"""Clip-level analysis used by batch runs and evaluation (the API job graph calls the same stages).

    a = ClipAnalyzer()                       # loads models once
    res = a.run(path, atm_id="JPR0142")      # clock map, scan, terminal zones, sessions, events

Everything in the result is in video seconds plus, where a clock map exists, camera-clock ISO times.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..media.dvr import raw_codec_guess, sniff_vendor
from ..settings import models_dir
from ..timebase.clock import OCR, ClockMap, map_clock
from ..timebase.offset import VideoEvidence
from .events import HandObjectDetector, detect_events
from .scan import Scan, run_scan
from .terminal import Session, TerminalZone, engagement_sessions, estimate_zones
from .tracks import Track, track

log = logging.getLogger(__name__)


@dataclass
class ClipAnalysis:
    path: str
    size: tuple[int, int]
    duration_s: float
    input_args: tuple[str, ...]
    clock: ClockMap | None
    scan: Scan
    tracks: list[Track]
    zones: list[TerminalZone]
    sessions: list[Session]
    events: list[list[dict]]  # per session
    timings: dict[str, float] = field(default_factory=dict)

    def evidence(self) -> VideoEvidence | None:
        """Camera-clock evidence for the offset solver."""
        if not self.clock or not self.clock.segments:
            return None
        w = self.clock.wall
        card, cash, occ = [], [], []
        for s, evs in zip(self.sessions, self.events):
            occ.append((w(s.t_start), w(s.t_end)))
            for e in evs:
                if e["kind"] == "card_insert":
                    card.append(w(e["t"]))
                elif e["kind"] == "cash_taken" and e["method"] == "hand_object":
                    cash.append(w(e["t"]))
        return VideoEvidence(self.clock.span, card, cash, occ)

    def summary(self) -> dict:
        cw = self.clock.wall_dt if self.clock and self.clock.segments else None
        return {
            "path": self.path,
            "size": self.size,
            "duration_s": round(self.duration_s, 2),
            "clock": self.clock.to_json() if self.clock else None,
            "zones": [z.to_json() for z in self.zones],
            "sessions": [
                {
                    **s.to_json(),
                    "camera_start": cw(s.t_start).isoformat() if cw else None,
                    "events": [{**e, "camera_time": cw(e["t"]).isoformat() if cw else None} for e in evs],
                }
                for s, evs in zip(self.sessions, self.events)
            ],
            "timings": {k: round(v, 1) for k, v in self.timings.items()},
        }


def probe_size(path: Path, input_args: tuple[str, ...]) -> tuple[tuple[int, int], float]:
    import json
    import subprocess

    from ..media.probe import WHITELIST, ffprobe_bin

    r = subprocess.run(
        [
            ffprobe_bin(),
            "-v",
            "error",
            *WHITELIST,
            *input_args,
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,duration:format=duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        timeout=120,
    )
    j = json.loads(r.stdout or b"{}")
    st = (j.get("streams") or [{}])[0]
    dur = float(st.get("duration") or (j.get("format") or {}).get("duration") or 0)
    if not dur:  # raw elementary stream: count frames
        r = subprocess.run(
            [
                ffprobe_bin(),
                "-v",
                "error",
                *WHITELIST,
                *input_args,
                "-count_packets",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_read_packets",
                "-of",
                "csv=p=0",
                str(path),
            ],
            capture_output=True,
            timeout=600,
        )
        n = int((r.stdout.decode().strip() or "0").split(",")[0])
        fps = float(input_args[input_args.index("-framerate") + 1]) if "-framerate" in input_args else 25.0
        dur = n / fps
    return (int(st.get("width") or 0), int(st.get("height") or 0)), dur


class ClipAnalyzer:
    def __init__(
        self,
        pose_weights: str = "yolo26l-pose.pt",
        yoloe_weights: str = "yoloe-26l-seg.pt",
        raw_fps_guess: float = 25.0,
    ):
        from ultralytics import YOLO

        md = models_dir()
        self.pose = YOLO(str(md / pose_weights))
        self.hands = HandObjectDetector(md / yoloe_weights)
        self.ocr = OCR()
        self.raw_fps_guess = raw_fps_guess

    def run(
        self,
        path: str | Path,
        atm_id: str | None = None,
        scan_fps: float = 2.0,
        events: bool = True,
        scan_cache: Path | None = None,
    ) -> ClipAnalysis:
        path = Path(path)
        vendor, head = sniff_vendor(path)
        input_args: tuple[str, ...] = ()
        if vendor == "raw":
            input_args = ("-f", raw_codec_guess(head), "-framerate", str(self.raw_fps_guess))
        size, dur = probe_size(path, input_args)
        tm = {}
        t = time.time()
        clock = map_clock(path, size, dur, self.ocr, prefer=atm_id, input_args=input_args)
        tm["clock_s"] = time.time() - t
        t = time.time()
        if scan_cache and scan_cache.exists():
            sc = Scan.load(scan_cache)
        else:
            sc = run_scan(path, size, self.pose, fps=scan_fps, input_args=input_args)
            if scan_cache:
                sc.save(scan_cache)
        tm["scan_s"] = time.time() - t
        trs = track(sc)
        zones, _ = estimate_zones(sc, trs)
        sess = [s for s in engagement_sessions(sc, trs, zones) if s.engaged_s >= 10]
        evs: list[list[dict]] = []
        t = time.time()
        for s in sess:
            if not events:
                evs.append([])
                continue
            tr = next(x for x in trs if x.id == s.track_id)
            e, _ = detect_events(path, size, sc, tr, zones[s.zone], s, self.hands, input_args=input_args)
            evs.append([x.to_json() for x in e])
        tm["events_s"] = time.time() - t
        return ClipAnalysis(str(path), size, dur, input_args, clock, sc, trs, zones, sess, evs, tm)
