"""Stage 2: Fast Pass-1 Motion-Gated People Episode Extractor + CPU Camera Tampering Detector."""
from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import av
import cv2
import numpy as np

from .config import ATMCCTV_MODELS, LOCAL_MODELS_DIR, PipelineConfig
from .ingest import VideoProbe


@dataclass
class PersonEpisode:
    episode_id: str
    video_path: str
    video_name: str
    start_sec: float
    end_sec: float
    duration_sec: float
    max_people: int
    person_frames: int
    avg_conf: float
    spectral_mode: str


@dataclass
class TamperEvent:
    start_sec: float
    end_sec: float
    reason: str
    score: float


@dataclass
class EpisodeMiningResult:
    probe: VideoProbe
    episodes: list[PersonEpisode] = field(default_factory=list)
    tamper_events: list[TamperEvent] = field(default_factory=list)
    total_frames_decoded: int = 0
    sampled_frames_checked: int = 0
    detector_calls: int = 0
    elapsed_sec: float = 0.0
    realtime_speedup: float = 0.0


class PersonDetector:
    """Wrapper supporting YOLO26l-Pose FP16 (boxes+keypoints), YOLO26l FP16, and RF-DETR-M."""

    def __init__(self, backend: str = "yolo26_pose", conf_thresh: float = 0.42, device: str = "cuda"):
        self.backend = backend
        self.conf_thresh = conf_thresh
        self.device = device
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        if self.backend == "rfdetr":
            import os
            os.environ.setdefault("RF_HOME", str(LOCAL_MODELS_DIR / "roboflow"))
            from rfdetr import RFDETRMedium
            local_w = LOCAL_MODELS_DIR / "roboflow" / "rf-detr-medium.pth"
            if local_w.exists():
                self._model = RFDETRMedium(pretrain_weights=str(local_w))
            else:
                self._model = RFDETRMedium()
            try:
                self._model.optimize_for_inference()
            except Exception:
                pass
        elif self.backend in ("yolo26_pose", "yolo26"):
            import os
            os.environ.setdefault("YOLO_CONFIG_DIR", str(LOCAL_MODELS_DIR / "ultralytics"))
            from ultralytics import YOLO
            fname = "yolo26l-pose.pt" if self.backend == "yolo26_pose" else "yolo26l.pt"
            weights = ATMCCTV_MODELS / fname
            if not weights.exists():
                weights = ATMCCTV_MODELS / "yolo26l.pt"
            self._model = YOLO(str(weights))
        else:
            raise ValueError(f"Unknown detector backend: {self.backend}")

    def _parse_yolo_result(
        self, res_item, w: int, h: int, with_pose: bool = False
    ) -> tuple[list[tuple[int, int, int, int, float]], list[Optional[list[list[float]]]]]:
        boxes: list[tuple[int, int, int, int, float]] = []
        kpts_out: list[Optional[list[list[float]]]] = []
        if res_item.boxes is None or len(res_item.boxes) == 0:
            return boxes, kpts_out
        xyxys = res_item.boxes.xyxy.cpu().numpy()
        confs = res_item.boxes.conf.cpu().numpy()
        raw_kpts = None
        if with_pose and getattr(res_item, "keypoints", None) is not None and res_item.keypoints.data is not None:
            raw_kpts = res_item.keypoints.data.cpu().numpy()
        for idx, (xyxy, conf) in enumerate(zip(xyxys, confs)):
            x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2, y2, float(conf)))
                if raw_kpts is not None and idx < len(raw_kpts):
                    kpts_out.append([[float(kx), float(ky), float(kc)] for kx, ky, kc in raw_kpts[idx]])
                else:
                    kpts_out.append(None)
        return boxes, kpts_out

    def detect_persons_and_pose(
        self, bgr: np.ndarray
    ) -> tuple[list[tuple[int, int, int, int, float]], list[Optional[list[list[float]]]]]:
        """Single-frame detection + optional 17-keypoint COCO pose (zero extra latency with yolo26_pose)."""
        self._load()
        h, w = bgr.shape[:2]
        if self.backend == "rfdetr":
            boxes = self.detect_persons(bgr)
            return boxes, [None] * len(boxes)

        q_mode = "fp16" if self.device == "cuda" else "fp32"
        res = self._model.predict(
            bgr,
            classes=[0],
            conf=self.conf_thresh,
            device=self.device,
            quantize=q_mode,
            verbose=False,
        )
        if not res:
            return [], []
        return self._parse_yolo_result(res[0], w, h, with_pose=(self.backend == "yolo26_pose"))

    def detect_persons(self, bgr: np.ndarray) -> list[tuple[int, int, int, int, float]]:
        """Return list of (x1, y1, x2, y2, conf) for COCO person detections."""
        self._load()
        h, w = bgr.shape[:2]
        if self.backend == "rfdetr":
            boxes: list[tuple[int, int, int, int, float]] = []
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            det = self._model.predict(rgb, threshold=self.conf_thresh)
            if det is not None and len(det.xyxy) > 0:
                for xyxy, cls_id, conf in zip(det.xyxy, det.class_id, det.confidence):
                    if int(cls_id) == 1 and float(conf) >= self.conf_thresh:
                        x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(w, x2), min(h, y2)
                        if x2 > x1 and y2 > y1:
                            boxes.append((x1, y1, x2, y2, float(conf)))
            return boxes

        boxes, _ = self.detect_persons_and_pose(bgr)
        return boxes

    def detect_persons_batch(self, frames: list[np.ndarray]) -> list[list[tuple[int, int, int, int, float]]]:
        """Batch GPU FP16 person detection for fast Pass-1 trigger evaluation."""
        if not frames:
            return []
        self._load()
        if self.backend == "rfdetr":
            return [self.detect_persons(f) for f in frames]
        q_mode = "fp16" if self.device == "cuda" else "fp32"
        res = self._model.predict(
            frames,
            classes=[0],
            conf=self.conf_thresh,
            device=self.device,
            quantize=q_mode,
            verbose=False,
        )
        out: list[list[tuple[int, int, int, int, float]]] = []
        for f, r in zip(frames, res):
            fh, fw = f.shape[:2]
            boxes, _ = self._parse_yolo_result(r, fw, fh, with_pose=False)
            out.append(boxes)
        return out


def _compute_box_motion_score(
    small_gray: np.ndarray,
    bg_gray: np.ndarray,
    box: tuple[int, int, int, int],
    full_w: int,
    full_h: int,
) -> tuple[float, float]:
    """Return (mean_abs_diff, zncc) inside downscaled person bbox to reject static posters even under light flicker."""
    sh, sw = small_gray.shape
    x1 = max(0, min(sw - 1, int(box[0] * sw / full_w)))
    y1 = max(0, min(sh - 1, int(box[1] * sh / full_h)))
    x2 = max(x1 + 1, min(sw, int(box[2] * sw / full_w)))
    y2 = max(y1 + 1, min(sh, int(box[3] * sh / full_h)))
    p = small_gray[y1:y2, x1:x2].astype(np.float32)
    b = bg_gray[y1:y2, x1:x2].astype(np.float32)
    diff = float(np.mean(np.abs(p - b)))
    p0 = p - p.mean()
    b0 = b - b.mean()
    den = float(np.sqrt(np.sum(p0 * p0) * np.sum(b0 * b0))) + 1e-6
    zncc = float(np.sum(p0 * b0) / den)
    return diff, zncc


def _edge_energy(small_gray: np.ndarray) -> float:
    """Lightweight CPU gradient energy (15x faster than full Canny)."""
    gx = cv2.absdiff(small_gray[:, 1:], small_gray[:, :-1])
    gy = cv2.absdiff(small_gray[1:, :], small_gray[:-1, :])
    return float(np.count_nonzero(gx > 18) + np.count_nonzero(gy > 18))


def _tamper_check(
    small_gray: np.ndarray,
    bg_gray: np.ndarray,
    bg_edge_count: float,
) -> Optional[tuple[str, float, float]]:
    """Fast CPU camera tampering check (edge energy collapse + spatial std collapse). Returns (reason, score, edge_count)."""
    edge_count = _edge_energy(small_gray)
    if bg_edge_count > 300.0 and edge_count < 0.20 * bg_edge_count:
        return ("edge_density_collapse", round(1.0 - edge_count / bg_edge_count, 3), edge_count)
    gh, gw = small_gray.shape[0] // 5, small_gray.shape[1] // 5
    low_var_cells = 0
    for r in range(5):
        for c in range(5):
            cell = small_gray[r * gh : (r + 1) * gh, c * gw : (c + 1) * gw]
            if float(np.std(cell)) < 4.5:
                low_var_cells += 1
    if low_var_cells >= 22:
        return ("uniform_occlusion", round(low_var_cells / 25.0, 3), edge_count)
    return None


def extract_people_episodes(
    probe: VideoProbe,
    cfg: Optional[PipelineConfig] = None,
    detector: Optional[PersonDetector] = None,
) -> EpisodeMiningResult:
    """
    Pass-1 fast motion-gated + batched person-verified episode extractor.
    Reads video with true PTS timestamps, runs fast 320x180 motion gating + periodic heartbeat,
    evaluates triggered frames in micro-batches (YOLO26-Pose FP16), filters static wall posters,
    and merges into padded episodes.
    """
    if not probe.is_supported:
        return EpisodeMiningResult(probe=probe)

    cfg = cfg or PipelineConfig()
    if detector is None:
        detector = PersonDetector(backend=cfg.detector_backend, conf_thresh=cfg.person_conf_thresh, device=cfg.device)

    t_start = time.perf_counter()
    min_dt = 1.0 / cfg.pass1_sample_fps if cfg.pass1_sample_fps > 0 else 0.5
    last_sample_t = -1e9
    last_heartbeat_t = -1e9

    bg_ema: Optional[np.ndarray] = None
    bg_edges_ema: float = 0.0
    prev_small: Optional[np.ndarray] = None

    total_decoded = 0
    sampled_checked = 0
    detector_calls = 0

    person_hits: list[tuple[float, int, float, bool, list[tuple[float, float]]]] = []
    last_motion_hit_t: float = -1e9
    tamper_hits: list[tuple[float, str, float]] = []

    pending_triggers: list[tuple[float, np.ndarray, np.ndarray, int, int, float]] = []

    def _flush_triggers():
        nonlocal detector_calls, last_motion_hit_t, bg_edges_ema
        if not pending_triggers:
            return
        frames = [pt[1] for pt in pending_triggers]
        batch_boxes = detector.detect_persons_batch(frames)
        detector_calls += len(frames)
        for (pt_sec, _, pt_small, fw, fh, pt_motion), boxes in zip(pending_triggers, batch_boxes):
            moving_boxes = []
            static_boxes = []
            for b in boxes:
                box_motion, zncc = _compute_box_motion_score(pt_small, bg_ema, b[:4], fw, fh)
                if box_motion >= cfg.poster_motion_thresh and zncc < cfg.poster_zncc_thresh:
                    moving_boxes.append(b)
                else:
                    static_boxes.append((b, zncc))

            if moving_boxes:
                last_motion_hit_t = pt_sec
                ctrs = [(0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])) for b in moving_boxes]
                person_hits.append((pt_sec, len(moving_boxes), max(b[4] for b in moving_boxes), True, ctrs))
            elif static_boxes:
                low_zncc_boxes = [b for b, z in static_boxes if z < cfg.poster_zncc_thresh]
                if (pt_sec - last_motion_hit_t) <= 12.0 and low_zncc_boxes:
                    ctrs = [(0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])) for b in low_zncc_boxes]
                    person_hits.append((pt_sec, len(low_zncc_boxes), max(b[4] for b in low_zncc_boxes), False, ctrs))
                elif person_hits and not person_hits[-1][3] and (pt_sec - person_hits[-1][0]) <= cfg.episode_merge_gap_sec:
                    prev_c = person_hits[-1][4][0]
                    b0 = static_boxes[0][0]
                    cur_c = (0.5 * (b0[0] + b0[2]), 0.5 * (b0[1] + b0[3]))
                    if np.hypot(cur_c[0] - prev_c[0], cur_c[1] - prev_c[1]) >= 12.0:
                        last_motion_hit_t = pt_sec
                        person_hits.append((pt_sec, len(static_boxes), max(b[0][4] for b in static_boxes), True, [cur_c]))
            elif pt_motion < cfg.motion_area_ratio_thresh:
                cv2.accumulateWeighted(pt_small.astype(np.float32), bg_ema, 0.05)
                bg_edges_ema = 0.95 * bg_edges_ema + 0.05 * _edge_energy(pt_small)
        pending_triggers.clear()

    with av.open(probe.path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"  # Safe here because Pass-1 decodes to EOF without early break
        tb = float(stream.time_base) if stream.time_base else (1.0 / 25.0)
        avg_r = max(float(stream.average_rate or probe.avg_fps or 25.0), 1.0)

        for idx, frame in enumerate(container.decode(video=0)):
            total_decoded += 1
            t_sec = float(frame.pts * tb) if frame.pts is not None else (idx / avg_r)
            if t_sec - last_sample_t < min_dt - 1e-4:
                continue
            last_sample_t = t_sec
            sampled_checked += 1

            bgr = frame.to_ndarray(format="bgr24")
            fh, fw = bgr.shape[:2]
            small = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (320, 180))

            if bg_ema is None:
                bg_ema = small.astype(np.float32)
                bg_edges_ema = _edge_energy(small)
                prev_small = small
                detector_calls += 1
                boxes = detector.detect_persons(bgr)
                if boxes:
                    ctrs = [(0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])) for b in boxes]
                    person_hits.append((t_sec, len(boxes), max(b[4] for b in boxes), False, ctrs))
                last_heartbeat_t = t_sec
                continue

            small_f = small.astype(np.float32)
            diff_bg = np.abs(small_f - bg_ema)
            motion_ratio = float(np.mean(diff_bg > cfg.motion_diff_thresh))
            diff_prev = float(np.mean(np.abs(small_f - prev_small.astype(np.float32))))
            prev_small = small

            # Lightweight tampering check
            edge_cnt = _edge_energy(small)
            if bg_edges_ema > 300.0 and edge_cnt < 0.20 * bg_edges_ema:
                tamper_hits.append((t_sec, "edge_density_collapse", round(1.0 - edge_cnt / bg_edges_ema, 3)))
            else:
                gh, gw = small.shape[0] // 5, small.shape[1] // 5
                low_var_cells = sum(
                    1
                    for r in range(5)
                    for c in range(5)
                    if float(np.std(small[r * gh : (r + 1) * gh, c * gw : (c + 1) * gw])) < 4.5
                )
                if low_var_cells >= 22:
                    tamper_hits.append((t_sec, "uniform_occlusion", round(low_var_cells / 25.0, 3)))

            is_motion = (motion_ratio >= cfg.motion_area_ratio_thresh) or (diff_prev >= 2.2)
            is_heartbeat = (t_sec - last_heartbeat_t) >= cfg.heartbeat_interval_sec

            if is_motion or is_heartbeat:
                if is_heartbeat:
                    last_heartbeat_t = t_sec
                pending_triggers.append((t_sec, bgr, small, fw, fh, motion_ratio))
                if len(pending_triggers) >= max(cfg.batch_yolo_size, 1):
                    _flush_triggers()
            else:
                if pending_triggers:
                    _flush_triggers()
                cv2.accumulateWeighted(small_f, bg_ema, 0.03)
                bg_edges_ema = 0.97 * bg_edges_ema + 0.03 * edge_cnt

    _flush_triggers()

    # Merge person_hits into contiguous episodes (rejecting static-only poster groups)
    episodes: list[PersonEpisode] = []
    if person_hits:
        groups: list[list[tuple]] = [[person_hits[0]]]
        for hit in person_hits[1:]:
            if hit[0] - groups[-1][-1][0] <= cfg.episode_merge_gap_sec:
                groups[-1].append(hit)
            else:
                groups.append([hit])

        verified_groups = []
        for g in groups:
            if len(g) < cfg.min_episode_hits and (probe.duration_sec or 0) > 6.0:
                continue
            if any(h[3] for h in g):
                verified_groups.append(g)
            elif len(g) >= 2:
                xs = [h[4][0][0] for h in g if h[4]]
                ys = [h[4][0][1] for h in g if h[4]]
                if xs and (max(xs) - min(xs) >= 12.0 or max(ys) - min(ys) >= 12.0):
                    verified_groups.append(g)

        vid_dur = probe.duration_sec if probe.duration_sec > 0 else (person_hits[-1][0] + 1.0)
        stem = Path(probe.filename).stem
        if verified_groups:
            raw_eps = []
            for g in verified_groups:
                s = max(0.0, round(g[0][0] - cfg.episode_pad_sec, 2))
                e = min(vid_dur, round(g[-1][0] + cfg.episode_pad_sec, 2))
                raw_eps.append((s, e, max(x[1] for x in g), len(g), float(np.mean([x[2] for x in g]))))

            merged: list[list] = [list(raw_eps[0])]
            for s, e, mp, nf, ac in raw_eps[1:]:
                if s <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], e)
                    merged[-1][2] = max(merged[-1][2], mp)
                    merged[-1][3] += nf
                    merged[-1][4] = (merged[-1][4] + ac) / 2.0
                else:
                    merged.append([s, e, mp, nf, ac])

            for idx, (s, e, mp, nf, ac) in enumerate(merged, 1):
                episodes.append(
                    PersonEpisode(
                        episode_id=f"{stem}_E{idx:03d}",
                        video_path=probe.path,
                        video_name=probe.filename,
                        start_sec=round(s, 2),
                        end_sec=round(e, 2),
                        duration_sec=round(e - s, 2),
                        max_people=int(mp),
                        person_frames=int(nf),
                        avg_conf=round(ac, 3),
                        spectral_mode=probe.spectral_mode,
                    )
                )

    # Merge sustained tamper hits (>= 2.5 s)
    tamper_events: list[TamperEvent] = []
    if tamper_hits:
        t_groups: list[list[tuple[float, str, float]]] = [[tamper_hits[0]]]
        for th in tamper_hits[1:]:
            if th[0] - t_groups[-1][-1][0] <= 1.5 and th[1] == t_groups[-1][-1][1]:
                t_groups[-1].append(th)
            else:
                t_groups.append([th])
        for tg in t_groups:
            if tg[-1][0] - tg[0][0] >= 2.5:
                tamper_events.append(
                    TamperEvent(
                        start_sec=round(tg[0][0], 2),
                        end_sec=round(tg[-1][0], 2),
                        reason=tg[0][1],
                        score=round(float(np.mean([x[2] for x in tg])), 3),
                    )
                )

    elapsed = time.perf_counter() - t_start
    speedup = (probe.duration_sec / elapsed) if (elapsed > 0 and probe.duration_sec > 0) else 0.0

    return EpisodeMiningResult(
        probe=probe,
        episodes=episodes,
        tamper_events=tamper_events,
        total_frames_decoded=total_decoded,
        sampled_frames_checked=sampled_checked,
        detector_calls=detector_calls,
        elapsed_sec=round(elapsed, 2),
        realtime_speedup=round(speedup, 2),
    )
