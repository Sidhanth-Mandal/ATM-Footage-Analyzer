"""Coarse pass: person detection + pose + BoT-SORT at `coarse.sample_fps`.

Fascia mode additionally runs SCRFD on every sampled frame and builds face
tracks (UniFace BYTETracker), so a close face with no person box can still be
a candidate.
"""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np
import yaml

from ..media.decode import iter_frames
from ..settings import ROOT
from .detview import detview
from .types import PersonTrack, TrackSample

log = logging.getLogger(__name__)

FACE_TRACK_OFFSET = 10000
HEAD_KPTS = (0, 1, 2, 3, 4)  # nose, eyes, ears (COCO)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def _tracker_yaml(cfg) -> str:
    with open(ROOT / "config" / "botsort.yaml", encoding="utf-8") as f:
        tc = yaml.safe_load(f)
    tc["track_buffer"] = max(1, round(float(cfg.coarse.lost_s) * float(cfg.coarse.sample_fps)))
    tmp = Path(tempfile.gettempdir()) / f"atmcctv_botsort_{tc['track_buffer']}.yaml"
    with open(tmp, "w", encoding="utf-8") as f:
        yaml.safe_dump(tc, f)
    return str(tmp)


def iod_from_lmk(lmk: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(lmk[1]) - np.asarray(lmk[0])))


def presence_windows(
    src,
    registry,
    cfg,
    progress: Callable[[float, str], None] | None = None,
    t0: float = 0.0,
    t1: float | None = None,
    extras: dict | None = None,
) -> list[tuple[float, float]]:
    """Stage 1 (light): person detection only, no tracker, no pose decoding, no faces, at a low rate.

    Returns the intervals in which somebody is visible, padded and merged. Stage 2 (the tracked pose and
    face pass) only runs inside these. Boxes that never move (people printed on wall posters) are ignored.
    When `extras` is given it receives `tamper` (camera obstruction events) and `ghosts` (static boxes).

    `coarse.presence` picks the finder: `motion` (default, `core.presence`: the detector only runs on frames
    with motion or a periodic heartbeat) or `scan` (below: the detector runs on every frame at prescan_fps).
    """
    if str(cfg.coarse.get("presence", "motion")) == "motion":
        from .presence import motion_presence_windows

        return motion_presence_windows(src, registry, cfg, progress, t0, t1, extras)

    from .bodycap import TamperMonitor, is_ghost_box, static_ghosts

    model = registry.person_pose()
    fps = float(cfg.coarse.get("prescan_fps", 1.0))
    conf = float(cfg.coarse.get("prescan_conf", 0.20))
    imgsz = int(cfg.coarse.get("prescan_imgsz", 480))
    min_h = float(cfg.coarse.get("prescan_min_h", 0.05))
    gap, pad = float(cfg.coarse.get("prescan_gap_s", 6.0)), float(cfg.coarse.get("prescan_pad_s", 3.0))
    width = int(cfg.coarse.get("prescan_width", 960))
    batch = int(cfg.coarse.get("prescan_batch", 16))
    st = float(getattr(src, "start_time", 0.0))
    hi = t1 if t1 is not None else st + src.duration
    span = max(1e-6, hi - t0)
    frame_boxes: list[tuple[float, np.ndarray]] = []
    buf: list[tuple[float, np.ndarray, np.ndarray]] = []
    tamper = TamperMonitor()

    def flush():
        if not buf:
            return
        res = model.predict(
            [v for _, _, v in buf],
            classes=[0],
            conf=conf,
            quantize=registry.precision,
            verbose=False,
            imgsz=imgsz,
            device=registry.device,
        )
        for (pts, raw, _), r in zip(buf, res):
            nb = np.zeros((0, 4), np.float32)
            if r.boxes is not None and len(r.boxes):
                xy = r.boxes.xyxy.cpu().numpy().astype(np.float32)
                hh, ww = raw.shape[:2]
                xy /= np.array([ww, hh, ww, hh], np.float32)
                nb = xy[(xy[:, 3] - xy[:, 1]) >= min_h]
            frame_boxes.append((pts, nb))
            tamper.update(raw, pts, len(nb) > 0)
        if progress:
            progress(min(0.99, (buf[-1][0] - t0) / span), f"presence scan {buf[-1][0]:.0f}/{hi:.0f} s")
        buf.clear()

    # FFmpeg pipe (threaded decode + fps/scale filters): much faster than decoding every frame in Python.
    # Its time grid starts at the stream start, so shift by the stream's start_time to get PTS seconds.
    for t, frame in iter_frames(
        src.path, (src.width, src.height), fps, width=width, t0=max(0.0, t0 - st), t1=max(0.0, hi - st)
    ):
        view, _ = detview(frame, cfg)
        buf.append((t + st, frame, view))
        if len(buf) >= batch:
            flush()
    flush()
    ghosts = (
        static_ghosts([b for _, b in frame_boxes], len(frame_boxes))
        if bool(cfg.coarse.get("ghost_filter", True))
        else []
    )
    hits = [pts for pts, b in frame_boxes if any(not is_ghost_box(x, ghosts) for x in b)]
    if extras is not None:
        extras.setdefault("tamper", []).extend(tamper.events())
        extras.setdefault("ghosts", []).extend([[round(float(v), 4) for v in g] for g in ghosts])
    return merge_windows([(h, h) for h in hits], gap, pad, t0, hi)


def merge_windows(
    wins: list[tuple[float, float]], gap: float = 0.0, pad: float = 0.0, lo: float = 0.0, hi: float | None = None
) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in sorted(wins):
        a, b = a - pad, b + pad
        if out and a - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(max(lo, a), min(hi, b) if hi is not None else b) for a, b in out]


def intersect_windows(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out = []
    for x0, x1 in a:
        for y0, y1 in b:
            lo, hi = max(x0, y0), min(x1, y1)
            if hi > lo:
                out.append((lo, hi))
    return merge_windows(out)


def _new_tracker(cfg):
    """Stand-alone Ultralytics BoT-SORT (same config as model.track) so detection can run in batches."""
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.utils import YAML, IterableSimpleNamespace

    return BOTSORT(args=IterableSimpleNamespace(**YAML.load(_tracker_yaml(cfg))))


def _decode_ahead(src, windows, fps, maxsize: int):
    """Decode sampled frames on a background thread (PyAV releases the GIL) -> (wi, pts, frame) | None."""
    import queue
    import threading

    q: queue.Queue = queue.Queue(maxsize=maxsize)
    stop = threading.Event()
    err: list[BaseException] = []

    def run():
        try:
            for wi, (w0, w1) in enumerate(windows):
                for pts, _idx, frame in src.iter_sampled(fps, w0, w1):
                    if stop.is_set():
                        return
                    q.put((wi, pts, frame))
        except BaseException as e:  # noqa: BLE001  (re-raised on the consumer side)
            err.append(e)
        finally:
            q.put(None)

    th = threading.Thread(target=run, daemon=True, name="coarse-decode")
    th.start()

    def gen():
        try:
            while True:
                item = q.get()
                if item is None:
                    if err:
                        raise err[0]
                    return
                yield item
        finally:
            stop.set()
            while th.is_alive():  # unblock the producer if it waits on a full queue
                try:
                    q.get_nowait()
                except Exception:
                    th.join(timeout=0.05)

    return gen()


def coarse_pass(
    src,
    registry,
    cfg,
    camera_type: str = "fascia",
    progress: Callable[[float, str], None] | None = None,
    focus: list[tuple[float, float]] | None = None,
    capture: dict | None = None,
) -> tuple[list[PersonTrack], dict]:
    """Two-stage coarse pass.

    Stage 1: light presence scan (see `presence_windows`), restricted to `focus` (e.g. the windows around
    the transactions) when given. Stage 2: tracked pose + face detection at `coarse.sample_fps`, only inside
    the windows where a person was seen. `coarse.two_stage: false` restores the single full-clip pass.

    Stage 2 decodes on a background thread, runs pose detection in GPU batches of `coarse.batch` frames,
    runs SCRFD (fascia cameras) concurrently on a second thread, and feeds BoT-SORT frame by frame.

    When `capture` is given it receives `body` ({track_id: [bodycap.Cand]}: best person crop per second)
    and `scenes` ({window index: [(pts, jpeg)]}) for the appearance/behaviour stages.
    """
    from concurrent.futures import ThreadPoolExecutor

    from .bodycap import BodyCapture, SceneCapture, is_ghost_box, is_ghost_track

    model = registry.person_pose()
    fps = float(cfg.coarse.sample_fps)
    H, W = src.height, src.width
    fascia = camera_type == "fascia"
    two_stage = bool(cfg.coarse.get("two_stage", True))
    bsz = max(1, int(cfg.coarse.get("batch", 16)))
    extras: dict = {"tamper": [], "ghosts": []}
    stage1 = 0.0
    if two_stage:
        stage1 = 0.15
        st = float(getattr(src, "start_time", 0.0))
        scan_wins = focus if focus is not None else [(st, st + src.duration)]
        windows: list[tuple[float, float]] = []
        for k, (a, b) in enumerate(scan_wins):
            lo, hi = max(st, a), min(st + src.duration, b)
            if hi <= lo:
                continue
            sub = (lambda f, m, k=k: progress(stage1 * (k + f) / len(scan_wins), m)) if progress else None
            windows += presence_windows(src, registry, cfg, sub, lo, hi, extras)
        windows = merge_windows(windows, 0.0)
    else:
        st = float(getattr(src, "start_time", 0.0))
        windows = [(st, st + src.duration)] if focus is None else merge_windows(focus, 0.0, 0.0, st, st + src.duration)
    ghosts_px = [np.asarray(g, np.float32) for g in extras["ghosts"]]
    total = max(1, int(sum(b - a for a, b in windows) * fps))
    tracks: dict[int, PersonTrack] = {}
    raw_uid: dict[int, int] = {}  # id(TrackSample) -> raw tracker uid
    face_tracks: dict[int, PersonTrack] = {}
    ids: dict[tuple[str, int, int], int] = {}  # (kind, window, tracker id) -> unique track id
    body = BodyCapture(int(cfg.coarse.get("crop_min_w", 28)), int(cfg.coarse.get("crop_min_h", 56)))
    scenes = SceneCapture()

    def uid(kind: str, wi: int, tid: int) -> int:
        key = (kind, wi, tid)
        if key not in ids:
            n = sum(1 for k in ids if k[0] == kind) + 1
            ids[key] = n if kind == "p" else FACE_TRACK_OFFSET + n
        return ids[key]

    face_tracker = fdet = None
    if fascia:
        from uniface import BYTETracker

        face_tracker = BYTETracker(
            track_thresh=float(cfg.coarse.face_track_conf),
            track_buffer=max(1, round(float(cfg.coarse.lost_s) * fps)),
            match_thresh=0.8,
        )
        fdet = registry.face_det()

    def face_one(v: np.ndarray):
        fs = fdet.detect(v)
        return (
            np.array([[*f.bbox[:4], f.confidence] for f in fs], np.float32).reshape(-1, 5),
            np.array([f.landmarks for f in fs], np.float32).reshape(-1, 5, 2),
        )

    n_face_threads = max(1, int(cfg.coarse.get("face_threads", 2)))
    pool = ThreadPoolExecutor(max_workers=n_face_threads, thread_name_prefix="coarse-faces") if fascia else None
    fdet_size = None
    if fascia and W >= H and bool(cfg.coarse.get("face_aspect_input", True)):
        # SCRFD takes any input size (multiple of 32): match the frame's aspect ratio instead of letterboxing
        # into 640x640, so the same pixels are seen with ~40 % less padding work on 16:9 video.
        fdet_size = fdet.input_size
        fdet.input_size = (640, max(32, int(np.ceil(640.0 * H / W / 32.0)) * 32))

    def faces_of(views: list[np.ndarray]):
        return list(pool.map(face_one, views))

    face_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="coarse-faces-batch") if fascia else None
    tracker = None
    cur_wi = -1
    n = 0

    def process(batch: list[tuple[int, float, np.ndarray, np.ndarray]]):
        nonlocal tracker, cur_wi, n, H, W
        views = [b[3] for b in batch]
        fut = face_pool.submit(faces_of, views) if face_pool else None
        res = model.predict(
            views,
            classes=[0],
            conf=float(cfg.coarse.person_conf),
            quantize=registry.precision,
            verbose=False,
            imgsz=int(cfg.coarse.imgsz),
            device=registry.device,
        )
        fres = fut.result() if fut else [None] * len(batch)
        for (wi, pts, frame, view), r, fr in zip(batch, res, fres):
            H, W = frame.shape[:2]
            if wi != cur_wi:  # fresh tracker state in every window
                tracker, cur_wi = _new_tracker(cfg), wi
                if face_tracker is not None:
                    face_tracker.reset()
            det = r.boxes.cpu().numpy() if r.boxes is not None else None
            kp_all = (
                r.keypoints.data.cpu().numpy()
                if r.keypoints is not None and det is not None and len(det)
                else np.zeros((0, 17, 3), np.float32)
            )
            out = tracker.update(det, frame) if det is not None else np.zeros((0, 8))
            uids, bxs, cfs, kps = [], [], [], []
            for row in out:
                b = row[:4].astype(np.float32)
                di = int(row[7])
                if ghosts_px and is_ghost_box(b / np.array([W, H, W, H], np.float32), ghosts_px):
                    continue
                k = kp_all[di] if di < len(kp_all) else np.zeros((17, 3), np.float32)
                u = uid("p", wi, int(row[4]))
                t = tracks.setdefault(u, PersonTrack(u, "person"))
                smp = TrackSample(pts, b, k.astype(np.float32), float(row[5]), bool(b[1] <= 2))
                t.samples.append(smp)
                raw_uid[id(smp)] = u
                uids.append(u)
                bxs.append(b)
                cfs.append(float(row[5]))
                kps.append(k)
            if uids:
                body.add_frame(frame, pts, uids, np.stack(bxs), np.asarray(cfs), np.stack(kps))
            scenes.maybe_add(wi, windows[wi][1] - windows[wi][0], pts, frame, len(uids))
            if fr is not None:
                fb, fl = fr
                fo = face_tracker.update(fb.astype(np.float64)) if len(fb) else face_tracker.update(np.empty((0, 5)))
                for frow in fo:
                    box, ftid = frow[:4], int(frow[4])
                    j = int(np.argmax([iou(box, d[:4]) for d in fb])) if len(fb) else -1
                    if j < 0 or iou(box, fb[j, :4]) < 0.3:
                        continue
                    d = fb[j]
                    u = uid("f", wi, ftid)
                    ft = face_tracks.setdefault(u, PersonTrack(u, "face"))
                    ft.samples.append(
                        TrackSample(
                            pts,
                            d[:4].copy(),
                            np.zeros((17, 3), np.float32),
                            float(d[4]),
                            bool(d[1] <= 2),
                            face_bbox=d[:4].copy(),
                            face_iod=iod_from_lmk(fl[j]),
                        )
                    )
            n += 1
        if progress:
            progress(stage1 + (0.99 - stage1) * min(1.0, n / total), f"coarse pass {n}/{total} sampled frames")

    try:
        batch: list = []
        for wi, pts, frame in _decode_ahead(src, windows, fps, maxsize=2 * bsz):
            view, _ = detview(frame, cfg)
            batch.append((wi, pts, frame, view))
            if len(batch) >= bsz:
                process(batch)
                batch = []
        if batch:
            process(batch)
    finally:
        if face_pool:
            face_pool.shutdown(wait=True)
        if pool:
            pool.shutdown(wait=True)
        if fdet_size is not None:
            fdet.input_size = fdet_size

    person_tracks = list(tracks.values())
    if fascia:
        person_tracks = _link_faces(person_tracks, list(face_tracks.values()))
    person_tracks = merge_fragments(person_tracks, float(cfg.coarse.merge_gap_s))
    person_tracks = [
        t
        for t in person_tracks
        if t.duration >= float(cfg.coarse.min_track_s) or (len(t.samples) >= 3 and t.source == "face")
    ]
    crops: dict[int, list] = {}
    kept, n_ghost = [], 0
    for t in person_tracks:
        if t.source != "person":
            kept.append(t)
            continue
        cands = body.for_uids({raw_uid[id(s)] for s in t.samples if id(s) in raw_uid})
        if is_ghost_track(np.stack([s.bbox for s in t.samples]), cands, H, t.duration):
            n_ghost += 1
            continue
        kept.append(t)
        crops[t.track_id] = cands
    person_tracks = sorted(kept, key=lambda t: t.t_start)
    meta = {
        "width": W,
        "height": H,
        "n_sampled": n,
        "sample_fps": fps,
        "camera_type": camera_type,
        "two_stage": two_stage,
        "windows": [[round(a, 2), round(b, 2)] for a, b in windows],
        "full_clip": not two_stage and focus is None,
        "tamper": extras["tamper"],
        "static_ghosts": extras["ghosts"],
        "ghost_tracks_dropped": n_ghost,
        "presence": str(cfg.coarse.get("presence", "motion")) if two_stage else None,
    }
    if capture is not None:
        capture["body"] = crops
        capture["scenes"] = scenes.shots
    return person_tracks, meta


def _link_faces(persons: list[PersonTrack], faces: list[PersonTrack]) -> list[PersonTrack]:
    """Attach face boxes to person samples; unlinked face tracks become their own candidates."""
    by_pts = {}
    for p in persons:
        for s in p.samples:
            by_pts.setdefault(round(s.pts, 3), []).append((p, s))
    out = list(persons)
    for ft in faces:
        votes: dict[int, int] = {}
        shared = 0
        for fs in ft.samples:
            cands = by_pts.get(round(fs.pts, 3), [])
            if not cands:
                continue
            shared += 1
            cx, cy = (fs.bbox[0] + fs.bbox[2]) / 2, (fs.bbox[1] + fs.bbox[3]) / 2
            for p, s in cands:
                b = s.bbox
                if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]:
                    votes[p.track_id] = votes.get(p.track_id, 0) + 1
        best = max(votes.items(), key=lambda kv: kv[1]) if votes else None
        if best and shared and best[1] / shared >= 0.5:
            p = next(pp for pp in persons if pp.track_id == best[0])
            fmap = {round(fs.pts, 3): fs for fs in ft.samples}
            for s in p.samples:
                fs = fmap.get(round(s.pts, 3))
                if fs is not None:
                    s.face_bbox, s.face_iod = fs.face_bbox, fs.face_iod
        else:
            out.append(ft)
    return out


def merge_fragments(tracks: list[PersonTrack], gap_s: float) -> list[PersonTrack]:
    tracks = sorted(tracks, key=lambda t: t.t_start)
    merged: list[PersonTrack] = []
    used = set()
    for i, t in enumerate(tracks):
        if i in used:
            continue
        cur = PersonTrack(t.track_id, t.source, list(t.samples))
        changed = True
        while changed:
            changed = False
            for j in range(len(tracks)):
                if j in used or j == i:
                    continue
                o = tracks[j]
                if o.source != cur.source:
                    continue
                gap = o.t_start - cur.t_end
                if not (0 <= gap <= gap_s):
                    continue
                a, b = cur.samples[-1].bbox, o.samples[0].bbox
                ha, hb = a[3] - a[1], b[3] - b[1]
                if iou(a, b) >= 0.3 and abs(ha - hb) / max(ha, hb, 1e-6) < 0.3:
                    cur.samples.extend(o.samples)
                    used.add(j)
                    changed = True
        used.add(i)
        merged.append(cur)
    return merged


# ------------------------------------------------------------------ persistence


def save_tracks(tracks: list[PersonTrack], meta: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {}
    index = {"meta": meta, "tracks": []}
    for t in tracks:
        k = f"t{t.track_id}"
        arrays[f"{k}_pts"] = np.array([s.pts for s in t.samples], np.float64)
        arrays[f"{k}_bbox"] = np.stack([s.bbox for s in t.samples]).astype(np.float32)
        arrays[f"{k}_kpts"] = np.stack([s.kpts for s in t.samples]).astype(np.float32)
        arrays[f"{k}_conf"] = np.array([s.conf for s in t.samples], np.float32)
        arrays[f"{k}_face"] = np.stack(
            [s.face_bbox if s.face_bbox is not None else np.full(4, np.nan, np.float32) for s in t.samples]
        ).astype(np.float32)
        arrays[f"{k}_iod"] = np.array([s.face_iod for s in t.samples], np.float32)
        index["tracks"].append(
            {"track_id": t.track_id, "source": t.source, "t_start": t.t_start, "t_end": t.t_end, "n": len(t.samples)}
        )
    npz = out_dir / "tracks.npz"
    js = out_dir / "tracks.json"
    np.savez_compressed(npz, **arrays)
    js.write_text(json.dumps(index, indent=1), encoding="utf-8")
    return npz, js


def load_tracks(out_dir: Path) -> tuple[list[PersonTrack], dict]:
    index = json.loads((out_dir / "tracks.json").read_text(encoding="utf-8"))
    data = np.load(out_dir / "tracks.npz")
    tracks = []
    for ti in index["tracks"]:
        k = f"t{ti['track_id']}"
        pts, bbox, kpts, conf = data[f"{k}_pts"], data[f"{k}_bbox"], data[f"{k}_kpts"], data[f"{k}_conf"]
        face, iodv = data[f"{k}_face"], data[f"{k}_iod"]
        samples = [
            TrackSample(
                float(pts[i]),
                bbox[i],
                kpts[i],
                float(conf[i]),
                bool(bbox[i][1] <= 2),
                None if np.isnan(face[i]).any() else face[i],
                float(iodv[i]),
            )
            for i in range(len(pts))
        ]
        tracks.append(PersonTrack(int(ti["track_id"]), ti["source"], samples))
    return tracks, index["meta"]
