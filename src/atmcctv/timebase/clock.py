"""Burned-in DVR clock: locate it, read it, and fit video time -> camera-clock time.

Pipeline
1. `locate_clocks`: OCR (text detection + recognition) on the top and bottom bands of ~8 frames spread
   over the clip; text lines that parse as a timestamp and stay in the same place are clock candidates.
   With `prefer` (e.g. the ATM ID) the candidate whose line contains that text wins; this picks the
   `build_ps04.py` overlay ("JPR0142  2026-10-14 11:22:35") over a DVR's own clock in the same frame.
2. `read_clock`: recognition-only OCR on the clock line every `every_s` seconds.
3. `fit_clock`: RANSAC line fit `camera_epoch = a + b * t` per segment. A DVR clock that jumps (NTP sync,
   joined exports) produces several segments. `b` is ~1; for raw `.264` streams decoded with an assumed
   frame rate, `b` is the correction factor (true fps = assumed fps * b).
4. `refine_subsecond`: the OCR reads have 1 s resolution. Around a few predicted second boundaries every
   frame is decoded and the frame where the overlay text changes pins the boundary to within one frame.

All times are naive camera-clock wall times expressed as POSIX seconds in UTC ("camera epoch"); they are
never converted to a real time zone because the camera clock has no reliable zone.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from ..media.decode import iter_exact, iter_frames
from .parse import Stamp, parse_candidates, parse_time_of_day, pick, resolve_date_order

log = logging.getLogger(__name__)


def cam_epoch(dt: datetime) -> float:
    """Naive camera-clock datetime -> seconds (treated as UTC, i.e. no zone conversion)."""
    return dt.replace(tzinfo=timezone.utc).timestamp()


def cam_datetime(epoch: float) -> datetime:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).replace(tzinfo=None)


# --------------------------------------------------------------------------- OCR engine

PAD = 16  # px of replicated border added around OCR inputs


class OCR:
    """RapidOCR (PP-OCR ONNX) on CUDA. Detection is only used to locate the clock."""

    def __init__(self, use_cuda: bool = True):
        # GPU first (about 5-15x faster than CPU here). onnxruntime's CUDA provider shares cuDNN with the torch
        # wheel and has failed intermittently on some stacks, so any GPU failure drops this engine to CPU.
        self.cuda = use_cuda
        self.engine = self._build(use_cuda)

    @staticmethod
    def _build(use_cuda: bool):
        from rapidocr import RapidOCR

        return RapidOCR(
            params={
                "EngineConfig.onnxruntime.use_cuda": use_cuda,
                "Det.limit_type": "max",  # never upscale wide frame bands (default 'min' does, slowly)
                "Det.limit_side_len": 1280,
                "Global.log_level": "error",
            }
        )

    def _run(self, img: np.ndarray, **flags):
        try:
            return self.engine(img, **flags)
        except Exception as e:
            if not self.cuda:
                raise
            log.warning("OCR on GPU failed (%s); falling back to CPU", e)
            self.cuda = False
            self.engine = self._build(False)
            return self.engine(img, **flags)

    def detect(self, img: np.ndarray) -> list[tuple[np.ndarray, str, float]]:
        """[(box xyxy, text, score)]"""
        # Overlays often touch the frame edge; text cut by the border is misread, so pad first.
        if img is None or img.size == 0:
            return []
        pad = PAD
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        # flags are passed every call: RapidOCR keeps the last use_det/use_cls values otherwise
        r = self._run(img, use_det=True, use_cls=False, use_rec=True)
        if getattr(r, "boxes", None) is None:  # nothing detected -> RapidOCR returns a bare rec output
            return []
        out = []
        for b, t, s in zip(r.boxes, r.txts or [], r.scores or []):
            b = np.asarray(b, np.float32) - pad
            out.append((np.array([b[:, 0].min(), b[:, 1].min(), b[:, 0].max(), b[:, 1].max()]), t, float(s)))
        return out

    def read_line(self, img: np.ndarray) -> tuple[str, float]:
        """Recognition only: treat the whole crop as one text line."""
        img = cv2.copyMakeBorder(img, PAD // 2, PAD // 2, PAD // 2, PAD // 2, cv2.BORDER_REPLICATE)
        r = self._run(img, use_det=False, use_cls=False)
        txts = list(getattr(r, "txts", None) or [])
        return (" ".join(txts), float(np.mean(r.scores))) if txts else ("", 0.0)

    def read_lines(self, img: np.ndarray) -> list[tuple[str, float]]:
        """Detect + recognise text in a small crop; returns merged lines (text, mean score), top to bottom."""
        dets = self.detect(img)
        lines = _lines(dets)
        out = []
        for box, text in lines:
            sc = [s for b, _, s in dets if b[1] >= box[1] - 1 and b[3] <= box[3] + 1]
            out.append((text, float(np.mean(sc)) if sc else 0.0))
        return out


# --------------------------------------------------------------------------- locate


@dataclass
class ClockRegion:
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in source pixels (padded)
    hits: int  # frames (of the probe set) where this line parsed as a timestamp
    probes: int
    sample: str  # an example OCR line
    prefix: str  # text before the timestamp on the line (camera / ATM label)

    def to_json(self) -> dict:
        return dataclasses.asdict(self)


def _lines(dets: list[tuple[np.ndarray, str, float]]) -> list[tuple[np.ndarray, str]]:
    """Merge OCR boxes into text lines (same row, small horizontal gap), left to right."""
    dets = sorted(dets, key=lambda d: (d[0][0], d[0][1]))
    lines: list[list] = []
    for b, t, _ in dets:
        h = b[3] - b[1]
        for ln in lines:
            lb = ln[0]
            ov = min(lb[3], b[3]) - max(lb[1], b[1])
            gap = max(b[0] - lb[2], lb[0] - b[2])  # horizontal gap, either side
            if ov > 0.5 * min(h, lb[3] - lb[1]) and gap < 2.0 * h:
                ln[0] = np.array([min(lb[0], b[0]), min(lb[1], b[1]), max(lb[2], b[2]), max(lb[3], b[3])])
                ln[1].append((b[0], t))
                break
        else:
            lines.append([b.copy(), [(b[0], t)]])
    return [(ln[0], " ".join(t for _, t in sorted(ln[1], key=lambda x: x[0]))) for ln in lines]


def _grab(path: Path, src_size: tuple[int, int], t: float, input_args: tuple[str, ...] = ()) -> np.ndarray | None:
    for _, f in iter_frames(path, src_size, fps=4.0, t0=t, t1=t + 0.5, input_args=input_args):
        return f
    return None


def locate_clocks(
    path: Path,
    src_size: tuple[int, int],
    duration: float,
    ocr: OCR,
    n: int = 8,
    prefer: str | None = None,
    input_args: tuple[str, ...] = (),
    t_start: float = 0.0,
) -> list[ClockRegion]:
    """Probe `n` frames spread over [t_start, duration] (the whole clip by default)."""
    W, H = src_size
    bands = [(0, int(0.25 * H)), (int(0.78 * H), H)]
    found: list[tuple[np.ndarray, str, str]] = []  # (box, line text, prefix)
    probes = 0
    for k in range(n):
        f = _grab(path, src_size, t_start + (duration - t_start) * (0.05 + 0.9 * k / max(1, n - 1)), input_args)
        if f is None:
            continue
        probes += 1
        for y0, y1 in bands:
            dets = ocr.detect(f[y0:y1])
            for box, text in _lines(dets):
                cands = parse_candidates(text)
                if cands:
                    box = box + np.array([0, y0, 0, y0])
                    found.append((box, text, cands[0].text[: cands[0].span[0]].strip()))
    regions: list[list] = []  # [union box, hits, sample, prefix]
    for box, text, prefix in found:
        for r in regions:
            rb = r[0]
            inter = max(0, min(rb[2], box[2]) - max(rb[0], box[0])) * max(0, min(rb[3], box[3]) - max(rb[1], box[1]))
            if inter > 0.3 * min((rb[2] - rb[0]) * (rb[3] - rb[1]), (box[2] - box[0]) * (box[3] - box[1])):
                r[0] = np.array([min(rb[0], box[0]), min(rb[1], box[1]), max(rb[2], box[2]), max(rb[3], box[3])])
                r[1] += 1
                r[3] = r[3] or prefix
                break
        else:
            regions.append([box, 1, text, prefix])
    out = []
    for box, hits, sample, prefix in regions:
        if hits < max(2, probes // 3):
            continue
        h = box[3] - box[1]
        x0, y0 = int(max(0, box[0] - 0.4 * h)), int(max(0, box[1] - 0.25 * h))
        x1, y1 = int(min(W, box[2] + 0.4 * h)), int(min(H, box[3] + 0.25 * h))
        out.append(ClockRegion((x0, y0, x1, y1), int(hits), probes, sample, prefix))

    def rank(r: ClockRegion):
        has_pref = bool(prefer) and prefer.upper() in (r.sample + " " + r.prefix).upper().replace(" ", "")
        return (not has_pref, -r.hits, r.box[1], r.box[0])

    return sorted(out, key=rank)


# --------------------------------------------------------------------------- read


@dataclass
class ClockRead:
    t: float  # video time, s
    text: str
    conf: float
    stamp: datetime | None = None  # resolved camera-clock time (after date-order resolution)


def _vote_date(dates: list[date], expect: date | None) -> date | None:
    """Per-field majority vote; an expected date (from the file name) breaks digit misreads of the year."""
    if not dates:
        return expect
    y = Counter(d.year for d in dates).most_common(1)[0][0]
    m = Counter(d.month for d in dates).most_common(1)[0][0]
    d_ = Counter(d.day for d in dates).most_common(1)[0][0]
    if expect and (m, d_) == (expect.month, expect.day) and y != expect.year:
        y = expect.year
    try:
        return date(y, m, d_)
    except ValueError:
        return Counter(dates).most_common(1)[0][0]


def date_from_name(name: str) -> date | None:
    """A calendar date embedded in a DVR export file name, if any (YYYY-MM-DD, DD-MM-YYYY, YYYYMMDD...)."""
    for rx, order in (
        (r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})", "YMD"),
        (r"(\d{2})[-_.](\d{2})[-_.](20\d{2})", "DMY"),
        (r"(\d{2})(\d{2})(20\d{2})", "DMY"),
    ):
        for m in re.finditer(rx, name):
            a, b, c = (int(g) for g in m.groups())
            try:
                return date(a, b, c) if order == "YMD" else date(c, b, a)
            except ValueError:
                continue
    return None


def read_clock(
    path: Path,
    src_size: tuple[int, int],
    region: ClockRegion,
    ocr: OCR,
    every_s: float = 2.0,
    t0: float = 0.0,
    t1: float | None = None,
    input_args: tuple[str, ...] = (),
    date_hint: str | None = None,
    expect_date: date | None = None,
) -> tuple[list[ClockRead], str]:
    """OCR the clock line every `every_s` seconds. Returns reads and the resolved date order.

    A read whose date is garbled but whose HH:MM:SS is clean gets the clip's consensus date (the date
    changes at most once in a clip; a midnight rollover is resolved by the RANSAC fit).
    """
    x0, y0, x1, y1 = region.box
    crop = (x0, y0, (x1 - x0) // 2 * 2, (y1 - y0) // 2 * 2)
    raw: list[tuple[float, str, float, list[Stamp], tuple[int, int, int] | None]] = []
    for t, img in iter_frames(path, src_size, fps=1.0 / every_s, t0=t0, t1=t1, input_args=input_args, crop=crop):
        if img.shape[0] < 40:
            s = 56 / img.shape[0]
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        best = ("", 0.0, [], None)

        def attempts():
            # recognition-only on the whole crop is the most accurate for a single clean line; detection +
            # recognition (slower) handles crops that also contain a camera label or logo
            yield ocr.read_line(img)
            yield from ocr.read_lines(img)

        for text, conf in attempts():
            cands = parse_candidates(text)
            tod = parse_time_of_day(text)
            if cands or (tod and not best[2] and not best[3]):
                best = (text, conf, cands, tod)
                if cands:
                    break
        raw.append((t, *best))
    order = resolve_date_order([c for _, _, _, c, _ in raw if c], date_hint)
    dates = [pick(c, order).dt.date() for _, _, _, c, _ in raw if c and pick(c, order)]
    if not dates:  # every periodic read garbled the date: use the locate-stage sample
        s = pick(parse_candidates(region.sample), order)
        dates = [s.dt.date()] if s else []
    consensus = _vote_date(dates, expect_date)
    if consensus is not None:
        # re-anchor parsed reads whose date is a misread of the consensus (e.g. 2020 for 2026)
        for i, (t, text, conf, cands, tod) in enumerate(raw):
            st = pick(cands, order)
            if st and st.dt.date() != consensus and abs((st.dt.date() - consensus).days) > 1:
                raw[i] = (t, text, conf, [], tod or (st.dt.hour, st.dt.minute, st.dt.second))
    reads = []
    for t, text, conf, cands, tod in raw:
        st = pick(cands, order)
        if st:
            dt = st.dt
        elif tod and consensus:
            dt = datetime(consensus.year, consensus.month, consensus.day, *tod)
        else:
            dt = None
        reads.append(ClockRead(t, text, conf, dt))
    return reads, order


# --------------------------------------------------------------------------- fit


@dataclass
class Segment:
    t_from: float  # video time range covered by this segment
    t_to: float
    a: float  # camera_epoch = a + b * t
    b: float
    inliers: int
    rms_s: float

    def wall(self, t: float) -> float:
        return self.a + self.b * t

    def t_of(self, wall: float) -> float:
        return (wall - self.a) / self.b


@dataclass
class ClockMap:
    """Video time <-> camera clock for one clip."""

    method: str  # ocr | ocr+subsecond | metadata | manual
    segments: list[Segment]
    date_order: str = "DMY"
    region: ClockRegion | None = None
    reads: int = 0
    parsed: int = 0
    notes: list[str] = field(default_factory=list)

    def _seg_for_t(self, t: float) -> Segment:
        for s in self.segments:
            if s.t_from - 1 <= t <= s.t_to + 1:
                return s
        return min(self.segments, key=lambda s: min(abs(t - s.t_from), abs(t - s.t_to)))

    def wall(self, t: float) -> float:
        """Video seconds -> camera epoch."""
        return self._seg_for_t(t).wall(t)

    def wall_dt(self, t: float) -> datetime:
        return cam_datetime(self.wall(t))

    def t_of(self, wall: float) -> float | None:
        """Camera epoch -> video seconds, or None if that time is not in the clip."""
        for s in self.segments:
            t = s.t_of(wall)
            if s.t_from - 1.0 <= t <= s.t_to + 1.0:
                return t
        return None

    @property
    def span(self) -> tuple[float, float]:
        """Camera-clock span of the clip (epoch seconds)."""
        return (min(s.wall(s.t_from) for s in self.segments), max(s.wall(s.t_to) for s in self.segments))

    def to_json(self) -> dict:
        d = dataclasses.asdict(self)
        if self.segments:
            d["start"] = cam_datetime(self.span[0]).isoformat()
            d["end"] = cam_datetime(self.span[1]).isoformat()
        return d

    @staticmethod
    def from_json(d: dict) -> "ClockMap":
        d = dict(d)
        d.pop("start", None)
        d.pop("end", None)
        d["segments"] = [Segment(**s) for s in d["segments"]]
        d["region"] = ClockRegion(**d["region"]) if d.get("region") else None
        return ClockMap(**d)


def _ransac(x: np.ndarray, y: np.ndarray, tol: float, slope: tuple[float, float], iters: int, rng: random.Random):
    n = len(x)
    best = None
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    if len(pairs) > iters:
        pairs = rng.sample(pairs, iters)
    for i, j in pairs:
        dx = x[j] - x[i]
        if abs(dx) < 1.0:
            continue
        b = (y[j] - y[i]) / dx
        if not (slope[0] <= b <= slope[1]):
            continue
        a = y[i] - b * x[i]
        m = np.abs(y - (a + b * x)) <= tol
        if best is None or m.sum() > best.sum():
            best = m
    return best


def fit_clock(
    reads: list[ClockRead],
    tol_s: float = 1.6,
    slope: tuple[float, float] = (0.2, 5.0),
    min_inliers: int = 5,
    max_segments: int = 4,
    seed: int = 0,
) -> list[Segment]:
    """Piecewise-linear fit of camera clock vs video time; robust to OCR misreads and clock jumps.

    The slope is free within `slope`: DVR exports often carry wrong timestamps (PS04 example: the
    D9 camera's clock advances 0.905 s per second of file time), and raw streams are decoded at an
    assumed frame rate. Only the burned-in clock is trusted for real time.
    """
    pts = [(r.t, cam_epoch(r.stamp)) for r in reads if r.stamp is not None]
    if len(pts) < min_inliers:
        return []
    x = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    rng = random.Random(seed)
    left = np.ones(len(x), bool)
    segs: list[Segment] = []
    while left.sum() >= min_inliers and len(segs) < max_segments:
        idx = np.nonzero(left)[0]
        m = _ransac(x[idx], y[idx], tol_s, slope, 400, rng)
        if m is None or m.sum() < min_inliers:
            break
        inl = idx[m]
        xi, yi = x[inl], y[inl]
        b, a = np.polyfit(xi, yi, 1) if np.ptp(xi) > 5 else (1.0, float(np.mean(yi - xi)))
        if not (slope[0] <= b <= slope[1]):
            b, a = 1.0, float(np.median(yi - xi))
        # integer-second reads are floor(true): the displayed second is reached on average 0.5 s earlier
        a += 0.5
        res = yi - (a - 0.5 + b * xi)
        segs.append(
            Segment(
                float(xi.min()), float(xi.max()), float(a), float(b), int(len(inl)), float(np.sqrt(np.mean(res**2)))
            )
        )
        left[inl] = False
        # reads inside an existing segment's time range that disagree with it are misreads, not new segments
        for s in segs:
            left &= ~((x >= s.t_from) & (x <= s.t_to))
    segs.sort(key=lambda s: s.t_from)
    # extend segments to cover gaps between them / to the ends of the read range
    for i, s in enumerate(segs):
        s.t_from = float(x.min()) if i == 0 else (segs[i - 1].t_to + s.t_from) / 2
        if i + 1 < len(segs):
            s.t_to = (s.t_to + segs[i + 1].t_from) / 2
        else:
            s.t_to = float(x.max())
    return segs


# --------------------------------------------------------------------------- sub-second refinement


def _text_mask(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return m


def refine_subsecond(
    path: Path,
    seg: Segment,
    region: ClockRegion,
    probes: int = 5,
    frame_dt: float = 0.04,
) -> tuple[float, int, float]:
    """Return (refined a, n transitions used, spread s). Falls back to seg.a when evidence is weak."""
    x0, y0, x1, y1 = region.box
    crop = (x0, y0, x1 - x0, y1 - y0)
    span = seg.t_to - seg.t_from
    est = []
    for k in range(probes):
        tp = seg.t_from + span * (0.1 + 0.8 * k / max(1, probes - 1))
        w_next = math.ceil(seg.wall(tp))
        t_pred = seg.t_of(w_next)
        frames = list(iter_exact(path, max(0.0, t_pred - 1.3), t_pred + 1.3, crop))
        if len(frames) < 3:
            continue
        masks = [_text_mask(f) for _, f in frames]
        d = np.array([np.count_nonzero(masks[i] != masks[i - 1]) for i in range(1, len(masks))], np.float64)
        if d.max() <= 0:
            continue
        i = int(np.argmax(d))
        med = float(np.median(d)) + 1.0
        if d[i] < 4 * med:
            continue  # no clear change: background noise dominates
        t_prev, t_new = frames[i][0], frames[i + 1][0]
        tau = (t_prev + t_new) / 2  # the boundary lies between these two frames
        # which second boundary is it? the one nearest to the coarse prediction
        w = round(seg.wall(tau))
        est.append(w - seg.b * tau)
    if len(est) < 2:
        return seg.a, len(est), float("nan")
    est = np.array(est)
    med = float(np.median(est))
    good = est[np.abs(est - med) < 0.35]
    if len(good) < 2 or abs(med - seg.a) > 0.8:
        return seg.a, len(good), float(np.ptp(est))
    return float(np.mean(good)), len(good), float(np.ptp(good))


# --------------------------------------------------------------------------- one call


def _map_clock_start(
    path: Path,
    src_size: tuple[int, int],
    duration: float,
    ocr: OCR,
    prefer: str | None,
    date_hint: str | None,
    input_args: tuple[str, ...],
    start_s: float,
) -> ClockMap | None:
    span = min(duration, max(3.0, start_s))
    regions = locate_clocks(path, src_size, span, ocr, n=3, prefer=prefer, input_args=input_args)
    if not regions:
        return None
    region = regions[0]
    reads, order = read_clock(
        path,
        src_size,
        region,
        ocr,
        1.0,
        t0=0.0,
        t1=span,
        input_args=input_args,
        date_hint=date_hint,
        expect_date=date_from_name(Path(path).name),
    )
    notes = [f"start-only: clock read from the first {span:.0f} s, assumed to run in real time"]
    pts = [(r.t, cam_epoch(r.stamp)) for r in reads if r.stamp is not None]
    parsed = len(pts)
    if parsed < 3:
        return ClockMap("ocr_failed", [], order, region, len(reads), parsed, notes + ["not enough consistent reads"])
    off = np.array([y - x for x, y in pts])
    med = float(np.median(off))
    good = off[np.abs(off - med) <= 1.6]
    if len(good) < 3:
        return ClockMap("ocr_failed", [], order, region, len(reads), parsed, notes + ["reads disagree"])
    # the displayed integer second is reached on average 0.5 s before the true second boundary (see fit_clock)
    a = float(np.median(good)) + 0.5
    rms = float(np.sqrt(np.mean((good - np.median(good)) ** 2)))
    seg = Segment(0.0, float(duration), a, 1.0, int(len(good)), rms)
    return ClockMap("ocr", [seg], order, region, len(reads), parsed, notes)


def map_clock(
    path: Path,
    src_size: tuple[int, int],
    duration: float,
    ocr: OCR,
    prefer: str | None = None,
    date_hint: str | None = None,
    every_s: float | None = None,
    subsecond: bool = True,
    input_args: tuple[str, ...] = (),
    effective_fps: float = 25.0,
    start_s: float | None = None,
) -> ClockMap | None:
    """Locate, read and fit the burned-in clock of a clip. None when no clock is found.

    `start_s` = start-only mode: only the first `start_s` seconds are looked at (locate + about one read per
    second), the clock is assumed to run in real time (rate 1.0) and the sub-second step is skipped. Fast, but
    a clock that jumps or runs at another rate later in the clip is not detected.
    """
    if start_s:
        return _map_clock_start(path, src_size, duration, ocr, prefer, date_hint, input_args, float(start_s))
    regions = locate_clocks(path, src_size, duration, ocr, prefer=prefer, input_args=input_args)
    if not regions:
        return None
    region = regions[0]
    every = every_s or float(np.clip(duration / 150.0, 1.0, 10.0))
    reads, order = read_clock(
        path,
        src_size,
        region,
        ocr,
        every,
        input_args=input_args,
        date_hint=date_hint,
        expect_date=date_from_name(Path(path).name),
    )
    segs = fit_clock(reads)
    notes = []
    if len(regions) > 1:
        notes.append(
            f"{len(regions)} clock-like overlays; using '{region.sample}'"
            + (f" (matched '{prefer}')" if prefer else "")
        )
    if not segs:
        return ClockMap(
            "ocr_failed",
            [],
            order,
            region,
            len(reads),
            sum(r.stamp is not None for r in reads),
            notes + ["not enough consistent reads"],
        )
    method = "ocr"
    if len(segs) > 1:
        notes.append(f"camera clock jumps: {len(segs)} segments")
    if subsecond and not input_args:
        for s in segs:
            a, n, spread = refine_subsecond(path, s, region, frame_dt=1.0 / max(effective_fps, 1.0))
            if n >= 2 and a != s.a:
                s.a = a
                method = "ocr+subsecond"
                notes.append(f"sub-second phase from {n} second transitions (spread {spread:.2f} s)")
    return ClockMap(method, segs, order, region, len(reads), sum(r.stamp is not None for r in reads), notes)
