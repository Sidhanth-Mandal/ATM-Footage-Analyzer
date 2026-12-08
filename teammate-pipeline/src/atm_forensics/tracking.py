"""Stage 2/3 Pass-2: Person Tracking (BoT-SORT), RTMPose Keypoints, Visibility Gating & Top-K Keyframe Selection."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import av
import cv2
import numpy as np
import supervision as sv

from .config import CROPS_DIR, LOCAL_MODELS_DIR, PipelineConfig
from .episodes import PersonDetector, PersonEpisode


@dataclass
class KeyframeSample:
    frame_idx: int
    pts_sec: float
    bbox: tuple[int, int, int, int]          # x1, y1, x2, y2
    upper_bbox: tuple[int, int, int, int]    # shoulder-to-hip crop bbox
    sharpness: float
    area: int
    overlap_ratio: float
    quality_score: float
    visibility_tier: str                     # FULL_BODY, UPPER_BODY_ONLY, HEAD_SHOULDERS_ONLY
    keypoints: Optional[list[list[float]]] = None  # 17 x [x, y, conf]
    crop_path: Optional[str] = None
    upper_crop_path: Optional[str] = None
    scene_cc_scale: Optional[list[float]] = None  # Full-frame Shades-of-Gray BGR scale


@dataclass
class PersonTracklet:
    track_id: str
    episode_id: str
    video_path: str
    video_name: str
    start_sec: float
    end_sec: float
    spectral_mode: str
    visibility_tier: str
    head_body_ratio: float
    num_frames: int
    keyframes: list[KeyframeSample] = field(default_factory=list)
    kinematic_flags: list[str] = field(default_factory=list)


@dataclass
class EpisodeBehaviorTelemetry:
    episode_id: str
    max_simultaneous_people: int = 1
    multi_person_duration_sec: float = 0.0
    close_proximity_duration_sec: float = 0.0
    min_pair_dist_ratio: float = 9.99
    max_dwell_sec: float = 0.0
    crouch_or_bend_ratio: float = 0.0
    hands_near_head_ratio: float = 0.0
    kinematic_flags: list[str] = field(default_factory=list)
    scene_snapshot_paths: list[str] = field(default_factory=list)


class PoseEstimator:
    """Lazy wrapper around rtmlib RTMPose-m ONNX running directly on tracked bboxes."""

    def __init__(self, device: str = "cuda"):
        self.device = device
        self._pose = None

    def _load(self):
        if self._pose is None:
            from rtmlib import RTMPose
            local_onnx = LOCAL_MODELS_DIR / "rtmlib" / "rtmpose-m.onnx"
            onnx_src = str(local_onnx) if local_onnx.exists() else "rtmpose-m"
            self._pose = RTMPose(
                onnx_model=onnx_src,
                model_input_size=(192, 256),
                to_openpose=False,
                backend="onnxruntime",
                device="cpu",
            )

    def estimate_for_boxes(
        self, bgr: np.ndarray, bboxes: list[tuple[int, int, int, int]]
    ) -> list[Optional[list[list[float]]]]:
        """Returns 17 keypoints [x, y, conf] aligned 1-to-1 with `bboxes`."""
        if not bboxes:
            return []
        self._load()
        kpts, scores = self._pose(bgr, bboxes=[list(b) for b in bboxes])
        out: list[Optional[list[list[float]]]] = []
        for i in range(len(bboxes)):
            if i < len(kpts):
                out.append([[float(x), float(y), float(c)] for (x, y), c in zip(kpts[i], scores[i])])
            else:
                out.append(None)
        return out


def _match_pose_to_box(
    box: tuple[int, int, int, int],
    kpts: np.ndarray,
    scores: np.ndarray,
    conf_thr: float = 0.25,
) -> Optional[list[list[float]]]:
    """Find the skeleton whose visible keypoints fall predominantly inside `box`."""
    if len(kpts) == 0:
        return None
    x1, y1, x2, y2 = box
    best_idx = -1
    best_score = -1.0
    for i in range(len(kpts)):
        pts = kpts[i]
        sc = scores[i]
        valid = sc >= conf_thr
        if not np.any(valid):
            continue
        inside = np.sum(
            (pts[valid, 0] >= x1 - 15)
            & (pts[valid, 0] <= x2 + 15)
            & (pts[valid, 1] >= y1 - 15)
            & (pts[valid, 1] <= y2 + 15)
        )
        frac = float(inside) / max(int(np.sum(valid)), 1)
        score = frac * float(np.mean(sc[valid]))
        if frac >= 0.45 and score > best_score:
            best_score = score
            best_idx = i
    if best_idx < 0:
        return None
    out = []
    for (x, y), c in zip(kpts[best_idx], scores[best_idx]):
        out.append([float(x), float(y), float(c)])
    return out


def classify_visibility_and_upper_box(
    box: tuple[int, int, int, int],
    kpts: Optional[list[list[float]]],
    img_w: int,
    img_h: int,
) -> tuple[str, tuple[int, int, int, int], float]:
    """
    Determine visibility tier (FULL_BODY / UPPER_BODY_ONLY / HEAD_SHOULDERS_ONLY),
    compute shoulder-to-hip upper_bbox, and estimate head_height / body_height ratio.
    COCO keypoints: 0=nose, 1..4=eyes/ears, 5,6=shoulders, 11,12=hips, 13,14=knees, 15,16=ankles.
    """
    x1, y1, x2, y2 = box
    bw = max(x2 - x1, 1)
    bh = max(y2 - y1, 1)

    # Default geometric upper-zone (top 60% of box)
    ux1, uy1 = x1, y1
    ux2, uy2 = x2, min(img_h, y1 + int(0.62 * bh))
    head_ratio = 0.22

    if not kpts or len(kpts) < 17:
        # Fallback heuristic from aspect ratio
        ar = bh / bw
        tier = "FULL_BODY" if ar >= 1.65 else ("UPPER_BODY_ONLY" if ar >= 1.0 else "HEAD_SHOULDERS_ONLY")
        return tier, (ux1, uy1, ux2, uy2), head_ratio

    def ok(idx: int, thr: float = 0.3) -> bool:
        return kpts[idx][2] >= thr

    has_shoulders = ok(5) or ok(6)
    has_hips = ok(11) or ok(12)
    has_knees = ok(13) or ok(14)
    has_ankles = ok(15) or ok(16)

    if has_shoulders and has_hips and (has_knees or has_ankles):
        tier = "FULL_BODY"
    elif has_shoulders and (has_hips or bh / bw >= 0.9):
        tier = "UPPER_BODY_ONLY"
    else:
        tier = "HEAD_SHOULDERS_ONLY"

    # Refine upper_bbox using shoulder-to-hip keypoints
    sh_ys = [kpts[i][1] for i in (5, 6) if ok(i)]
    hip_ys = [kpts[i][1] for i in (11, 12) if ok(i)]
    if sh_ys:
        top_y = max(y1, int(min(sh_ys) - 0.12 * bh))
        if hip_ys:
            bot_y = min(y2, int(max(hip_ys) + 0.08 * bh))
        else:
            bot_y = min(y2, int(min(sh_ys) + 0.48 * bh))
        if bot_y > top_y + 20:
            uy1, uy2 = top_y, bot_y

    # Head/body ratio for top-down ceiling detection
    head_ys = [kpts[i][1] for i in range(5) if ok(i)]
    if head_ys and sh_ys:
        head_h = max(abs(min(sh_ys) - min(head_ys)) * 1.6, 1.0)
        head_ratio = min(1.0, float(head_h / bh))

    return tier, (ux1, uy1, ux2, uy2), round(head_ratio, 3)


def _laplacian_sharpness(crop: np.ndarray) -> float:
    if crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _box_overlap_ratio(box: tuple[int, int, int, int], all_boxes: list[tuple[int, int, int, int]]) -> float:
    x1, y1, x2, y2 = box
    area = max((x2 - x1) * (y2 - y1), 1)
    max_ov = 0.0
    for ob in all_boxes:
        if ob == box:
            continue
        ix1, iy1 = max(x1, ob[0]), max(y1, ob[1])
        ix2, iy2 = min(x2, ob[2]), min(y2, ob[3])
        if ix2 > ix1 and iy2 > iy1:
            inter = (ix2 - ix1) * (iy2 - iy1)
            max_ov = max(max_ov, inter / area)
    return float(max_ov)


def _create_tracker(fps: float):
    """Create BoT-SORT tracker from roboflow/trackers (CMC disabled for fixed static ATM cameras)."""
    from trackers import BoTSORTTracker
    return BoTSORTTracker(
        lost_track_buffer=max(int(fps * 15), 35),
        frame_rate=max(fps, 2.0),
        track_activation_threshold=0.35,
        high_conf_det_threshold=0.38,
        minimum_consecutive_frames=2,
        enable_cmc=False,
    )


def _analyze_pose_kinematics(items: list[dict], cfg: PipelineConfig) -> tuple[float, float, list[str]]:
    """Compute crouch/bend ratio, hands-near-head ratio, and track-level behavioral flags."""
    crouch_hits = 0
    hand_head_hits = 0
    pose_frames = 0
    for it in items:
        kpts = it.get("kpts")
        x1, y1, x2, y2 = it["bbox"]
        bh = max(y2 - y1, 1)
        bw = max(x2 - x1, 1)
        # Aspect ratio < 1.15 when full body crouched or bent sharply over lower dispenser
        if bw > 0 and (bh / bw) < 1.15:
            crouch_hits += 1
        if not kpts or len(kpts) < 17:
            continue
        pose_frames += 1
        # Check nose/ears (0..4) vs wrists (9,10)
        head_pts = [kpts[i] for i in range(5) if kpts[i][2] >= 0.30]
        wrists = [kpts[i] for i in (9, 10) if kpts[i][2] >= 0.30]
        if head_pts and wrists:
            hx = float(np.mean([p[0] for p in head_pts]))
            hy = float(np.mean([p[1] for p in head_pts]))
            for wx, wy, _ in wrists:
                if abs(wx - hx) < 0.35 * bh and abs(wy - hy) < 0.28 * bh:
                    hand_head_hits += 1
                    break

    n_items = max(len(items), 1)
    crouch_ratio = round(crouch_hits / n_items, 3)
    hand_head_ratio = round(hand_head_hits / max(pose_frames, 1), 3)
    dur = (items[-1]["pts_sec"] - items[0]["pts_sec"]) if items else 0.0
    flags: list[str] = []
    if dur >= cfg.dwell_critical_sec:
        flags.append("CRITICAL_EXTENDED_DWELL")
    elif dur >= cfg.dwell_warn_sec:
        flags.append("EXTENDED_DWELL_TIME")
    if hand_head_ratio >= 0.35 and len(items) >= 4:
        flags.append("FREQUENT_HAND_NEAR_HEAD")
    return crouch_ratio, hand_head_ratio, flags


def _compute_episode_behavior(
    episode: PersonEpisode,
    frame_timeline: list[tuple[float, list[tuple[int, int, int, int]]]],
    tracklets: list[PersonTracklet],
    ep_snapshots: list[tuple[float, np.ndarray]],
    cfg: PipelineConfig,
    save_crops: bool,
) -> EpisodeBehaviorTelemetry:
    """Compute multi-person crowding, shoulder-surfing proximity, and save up to 4 scene keyframes."""
    max_ppl = 1
    multi_sec = 0.0
    close_sec = 0.0
    min_dist_ratio = 9.99

    prev_t: Optional[float] = None
    for t_sec, boxes in frame_timeline:
        dt = (t_sec - prev_t) if prev_t is not None else (1.0 / max(cfg.pass2_sample_fps, 1.0))
        dt = min(max(dt, 0.0), 1.5)
        prev_t = t_sec
        if len(boxes) >= 2:
            max_ppl = max(max_ppl, len(boxes))
            multi_sec += dt
            heights = [max(b[3] - b[1], 1) for b in boxes]
            med_h = float(np.median(heights))
            min_pair = 9.99
            for i in range(len(boxes)):
                bi = boxes[i]
                ci = (0.5 * (bi[0] + bi[2]), 0.5 * (bi[1] + bi[3]))
                ai = max((bi[2] - bi[0]) * (bi[3] - bi[1]), 1)
                for j in range(i + 1, len(boxes)):
                    bj = boxes[j]
                    # Ignore duplicate/overlapping boxes on the same physical person (IoU > 0.40)
                    ix1, iy1 = max(bi[0], bj[0]), max(bi[1], bj[1])
                    ix2, iy2 = min(bi[2], bj[2]), min(bi[3], bj[3])
                    if ix2 > ix1 and iy2 > iy1:
                        inter = (ix2 - ix1) * (iy2 - iy1)
                        aj = max((bj[2] - bj[0]) * (bj[3] - bj[1]), 1)
                        if (inter / max(ai + aj - inter, 1)) > 0.40:
                            continue
                    cj = (0.5 * (bj[0] + bj[2]), 0.5 * (bj[1] + bj[3]))
                    d_ratio = float(np.hypot(ci[0] - cj[0], ci[1] - cj[1]) / med_h)
                    min_pair = min(min_pair, d_ratio)
            if min_pair < 9.99:
                min_dist_ratio = min(min_dist_ratio, min_pair)
                if min_pair <= cfg.shoulder_surf_dist_ratio:
                    close_sec += dt

    max_dwell = max(((t.end_sec - t.start_sec) for t in tracklets), default=0.0)
    flags_set: set[str] = set()
    for t in tracklets:
        flags_set.update(t.kinematic_flags)
    if multi_sec >= cfg.crowding_min_sec and max_ppl >= 2:
        flags_set.add("MULTI_PERSON_CROWDING")
        for t in tracklets:
            if "MULTI_PERSON_CROWDING" not in t.kinematic_flags:
                t.kinematic_flags.append("MULTI_PERSON_CROWDING")
    if close_sec >= cfg.crowding_min_sec:
        flags_set.add("SHOULDER_SURFING_PROXIMITY")
        for t in tracklets:
            if "SHOULDER_SURFING_PROXIMITY" not in t.kinematic_flags:
                t.kinematic_flags.append("SHOULDER_SURFING_PROXIMITY")

    snap_paths: list[str] = []
    if save_crops and ep_snapshots:
        vid_stem = Path(episode.video_path).stem
        ep_dir = CROPS_DIR / vid_stem / episode.episode_id
        ep_dir.mkdir(parents=True, exist_ok=True)
        # Pick up to 4 evenly spaced full-frame scene snapshots
        idxs = np.linspace(0, len(ep_snapshots) - 1, min(4, len(ep_snapshots)), dtype=int)
        seen_idx: set[int] = set()
        for k_idx, s_idx in enumerate(idxs, 1):
            si = int(s_idx)
            if si in seen_idx:
                continue
            seen_idx.add(si)
            ts_val, img = ep_snapshots[si]
            h, w = img.shape[:2]
            if max(h, w) > 768:
                sc = 768.0 / float(max(h, w))
                img_out = cv2.resize(img, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
            else:
                img_out = img
            sp = ep_dir / f"scene_{k_idx}_{ts_val:.1f}s.jpg"
            cv2.imwrite(str(sp), img_out, [cv2.IMWRITE_JPEG_QUALITY, 85])
            snap_paths.append(str(sp))

    return EpisodeBehaviorTelemetry(
        episode_id=episode.episode_id,
        max_simultaneous_people=max_ppl,
        multi_person_duration_sec=round(multi_sec, 2),
        close_proximity_duration_sec=round(close_sec, 2),
        min_pair_dist_ratio=round(min_dist_ratio, 3),
        max_dwell_sec=round(max_dwell, 2),
        kinematic_flags=sorted(flags_set),
        scene_snapshot_paths=snap_paths,
    )


def _match_det_pose(
    tbox: tuple[int, int, int, int],
    det_boxes: list[tuple[int, int, int, int, float]],
    det_kpts: list[Optional[list[list[float]]]],
) -> Optional[list[list[float]]]:
    """Match tracked bbox back to the closest YOLO26-Pose detection keypoints via IoU."""
    if not det_boxes or not det_kpts:
        return None
    tx1, ty1, tx2, ty2 = tbox
    best_iou = 0.25
    best_kpt = None
    for db, dk in zip(det_boxes, det_kpts):
        if dk is None:
            continue
        ix1, iy1 = max(tx1, db[0]), max(ty1, db[1])
        ix2, iy2 = min(tx2, db[2]), min(ty2, db[3])
        if ix2 > ix1 and iy2 > iy1:
            inter = (ix2 - ix1) * (iy2 - iy1)
            union = max((tx2 - tx1) * (ty2 - ty1) + (db[2] - db[0]) * (db[3] - db[1]) - inter, 1)
            iou = inter / union
            if iou > best_iou:
                best_iou = iou
                best_kpt = dk
    return best_kpt


def _finalize_episode_tracks(
    episode: PersonEpisode,
    raw_tracks: dict[int, list[dict]],
    pose_estimator: Optional[PoseEstimator],
    cfg: PipelineConfig,
    save_crops: bool,
) -> list[PersonTracklet]:
    """Filter transient/poster tracks, compute pose kinematics, select Top-K keyframes cleanly."""
    tracklets: list[PersonTracklet] = []
    vid_path = Path(episode.video_path)
    stem = vid_path.stem

    for tid, items in sorted(raw_tracks.items()):
        dur = items[-1]["pts_sec"] - items[0]["pts_sec"]
        if episode.duration_sec > 3.0:
            if len(items) < cfg.min_track_frames or dur < cfg.min_track_duration_sec:
                continue

        cxs = [0.5 * (it["bbox"][0] + it["bbox"][2]) for it in items]
        cys = [0.5 * (it["bbox"][1] + it["bbox"][3]) for it in items]
        disp = float(np.std(cxs) + np.std(cys))
        zncc_mid = 0.0
        if len(items) >= 2:
            c0 = cv2.cvtColor(cv2.resize(items[0]["crop"], (48, 96)), cv2.COLOR_BGR2GRAY).astype(np.float32)
            c1 = cv2.cvtColor(cv2.resize(items[len(items) // 2]["crop"], (48, 96)), cv2.COLOR_BGR2GRAY).astype(np.float32)
            c0z, c1z = c0 - c0.mean(), c1 - c1.mean()
            zncc_mid = float(np.sum(c0z * c1z) / (np.sqrt(np.sum(c0z * c0z) * np.sum(c1z * c1z)) + 1e-6))
        if disp < 3.0 and zncc_mid > 0.78 and len(items) >= 3:
            continue

        _, _, trk_flags = _analyze_pose_kinematics(items, cfg)

        ranked = sorted(items, key=lambda x: x["quality"], reverse=True)
        chosen: list[dict] = []
        for cand in ranked:
            if all(abs(cand["pts_sec"] - c["pts_sec"]) >= 1.0 for c in chosen):
                chosen.append(cand)
                if len(chosen) >= cfg.top_k_keyframes:
                    break
        if len(chosen) < min(cfg.top_k_keyframes, len(ranked)):
            for cand in ranked:
                if cand not in chosen:
                    chosen.append(cand)
                    if len(chosen) >= cfg.top_k_keyframes:
                        break
        chosen.sort(key=lambda x: x["pts_sec"])

        track_uid = f"{episode.episode_id}_T{tid:02d}"
        crop_dir = CROPS_DIR / stem / track_uid
        if save_crops:
            crop_dir.mkdir(parents=True, exist_ok=True)

        kf_samples: list[KeyframeSample] = []
        tiers: list[str] = []
        head_ratios: list[float] = []

        for k_idx, c in enumerate(chosen, 1):
            full_crop = c["crop"]
            ch, cw = full_crop.shape[:2]
            x1, y1, x2, y2 = c["bbox"]

            # Reuse YOLO26-Pose GPU keypoints if available; fallback to RTMPose-m only if missing
            kpts: Optional[list[list[float]]] = None
            raw_k = c.get("kpts")
            if raw_k is not None:
                kpts = [[float(kx - x1), float(ky - y1), float(kc)] for kx, ky, kc in raw_k]
            elif pose_estimator is not None:
                try:
                    kpts = pose_estimator.estimate_for_boxes(full_crop, [(0, 0, cw, ch)])[0]
                except Exception:
                    kpts = None

            tier, local_up, head_ratio = classify_visibility_and_upper_box((0, 0, cw, ch), kpts, cw, ch)
            ux1, uy1, ux2, uy2 = local_up
            upper_box_global = (x1 + ux1, y1 + uy1, x1 + ux2, y1 + uy2)
            tiers.append(tier)
            head_ratios.append(head_ratio)

            crop_path_str = None
            upper_crop_path_str = None
            if save_crops:
                up_crop = full_crop[uy1:uy2, ux1:ux2]
                fp = crop_dir / f"kf{k_idx}_{c['pts_sec']:.2f}s.jpg"
                up = crop_dir / f"kf{k_idx}_{c['pts_sec']:.2f}s_upper.jpg"
                cv2.imwrite(str(fp), full_crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                if up_crop.size > 0:
                    cv2.imwrite(str(up), up_crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    upper_crop_path_str = str(up)
                crop_path_str = str(fp)

            kf_samples.append(
                KeyframeSample(
                    frame_idx=c["frame_idx"],
                    pts_sec=c["pts_sec"],
                    bbox=c["bbox"],
                    upper_bbox=upper_box_global,
                    sharpness=c["sharpness"],
                    area=c["area"],
                    overlap_ratio=c["overlap"],
                    quality_score=round(c["quality"], 2),
                    visibility_tier=tier,
                    keypoints=kpts,
                    crop_path=crop_path_str,
                    upper_crop_path=upper_crop_path_str,
                    scene_cc_scale=c.get("cc_scale"),
                )
            )

        if "FULL_BODY" in tiers:
            track_tier = "FULL_BODY"
        elif "UPPER_BODY_ONLY" in tiers:
            track_tier = "UPPER_BODY_ONLY"
        else:
            track_tier = "HEAD_SHOULDERS_ONLY"

        tracklets.append(
            PersonTracklet(
                track_id=track_uid,
                episode_id=episode.episode_id,
                video_path=episode.video_path,
                video_name=episode.video_name,
                start_sec=round(items[0]["pts_sec"], 2),
                end_sec=round(items[-1]["pts_sec"], 2),
                spectral_mode=episode.spectral_mode,
                visibility_tier=track_tier,
                head_body_ratio=round(float(np.mean(head_ratios)) if head_ratios else 0.22, 3),
                num_frames=len(items),
                keyframes=kf_samples,
                kinematic_flags=trk_flags,
            )
        )

    return tracklets


def track_video_episodes(
    episodes: list[PersonEpisode],
    detector: PersonDetector,
    pose_estimator: Optional[PoseEstimator] = None,
    cfg: Optional[PipelineConfig] = None,
    save_crops: bool = True,
    on_episode_done=None,
    telemetry_out: Optional[dict[str, EpisodeBehaviorTelemetry]] = None,
) -> dict[str, list[PersonTracklet]]:
    """
    Single-Pass Pass-2 tracker: opens the video ONCE, coarse-seeks across empty >8s gaps,
    runs YOLO26-Pose + BoT-SORT inside active intervals, computes episode behavioral kinematics,
    and captures up to 4 full-frame scene snapshots per episode for Tier-B Suspicion Audit.
    """
    if not episodes:
        return {}
    cfg = cfg or PipelineConfig()
    if pose_estimator is None and detector.backend != "yolo26_pose":
        pose_estimator = PoseEstimator(device=cfg.device)

    eps = sorted(episodes, key=lambda e: e.start_sec)
    results: dict[str, list[PersonTracklet]] = {e.episode_id: [] for e in eps}
    sample_fps = cfg.pass2_sample_fps
    min_dt = 1.0 / sample_fps if sample_fps > 0 else 0.40

    ep_idx = 0
    cur_ep = eps[0]
    tracker = _create_tracker(sample_fps)
    raw_tracks: dict[int, list[dict]] = {}
    frame_timeline: list[tuple[float, list[tuple[int, int, int, int]]]] = []
    ep_snapshots: list[tuple[float, np.ndarray]] = []
    last_snap_t = -1e9
    last_t = -1e9
    vid_path = Path(cur_ep.video_path)
    seek_attempted: set[int] = set()

    def _finish_current_episode():
        ep = eps[ep_idx]
        trks = _finalize_episode_tracks(ep, raw_tracks, pose_estimator, cfg, save_crops)
        beh = _compute_episode_behavior(ep, frame_timeline, trks, ep_snapshots, cfg, save_crops)
        results[ep.episode_id] = trks
        if telemetry_out is not None:
            telemetry_out[ep.episode_id] = beh
        if on_episode_done is not None:
            on_episode_done(ep, trks)

    with av.open(str(vid_path)) as container:
        stream = container.streams.video[0]
        tb = float(stream.time_base) if stream.time_base else (1.0 / 25.0)
        avg_r = max(float(stream.average_rate or 25.0), 1.0)

        # Initial seek if first episode starts well into the video
        if cur_ep.start_sec > cfg.pass2_seek_gap_sec:
            try:
                seek_attempted.add(0)
                container.seek(int(max(0.0, cur_ep.start_sec - 2.0) / tb), backward=True, any_frame=False, stream=stream)
            except Exception:
                pass

        for idx, frame in enumerate(container.decode(video=0)):
            t_sec = float(frame.pts * tb) if frame.pts is not None else (idx / avg_r)

            while ep_idx < len(eps) and t_sec > eps[ep_idx].end_sec:
                _finish_current_episode()
                ep_idx += 1
                raw_tracks = {}
                frame_timeline = []
                ep_snapshots = []
                last_snap_t = -1e9
                last_t = -1e9
                if ep_idx < len(eps):
                    cur_ep = eps[ep_idx]
                    tracker = _create_tracker(sample_fps)

            if ep_idx >= len(eps):
                break

            # Coarse-seek across large dead gaps between episodes
            if (cur_ep.start_sec - t_sec) > cfg.pass2_seek_gap_sec and ep_idx not in seek_attempted:
                seek_attempted.add(ep_idx)
                try:
                    container.seek(int(max(0.0, cur_ep.start_sec - 2.0) / tb), backward=True, any_frame=False, stream=stream)
                    continue
                except Exception:
                    pass

            if t_sec < cur_ep.start_sec:
                continue
            if t_sec - last_t < min_dt - 1e-4:
                continue
            last_t = t_sec

            bgr = frame.to_ndarray(format="bgr24")
            fh, fw = bgr.shape[:2]

            # Capture up to ~8 scene snapshot candidates per episode (downsampled later to 4)
            snap_interval = max((cur_ep.duration_sec or 10.0) / 5.0, 2.5)
            if (t_sec - last_snap_t) >= snap_interval and len(ep_snapshots) < 6:
                ep_snapshots.append((t_sec, bgr.copy()))
                last_snap_t = t_sec

            boxes, det_kpts = detector.detect_persons_and_pose(bgr)
            if not boxes:
                empty_det = sv.Detections.empty()
                try:
                    tracker.update(empty_det, frame=bgr)
                except TypeError:
                    tracker.update(empty_det)
                continue

            xyxy = np.array([b[:4] for b in boxes], dtype=np.float32)
            confs = np.array([b[4] for b in boxes], dtype=np.float32)
            cls_ids = np.zeros(len(boxes), dtype=int)
            det = sv.Detections(xyxy=xyxy, confidence=confs, class_id=cls_ids)

            try:
                tracked = tracker.update(det, frame=bgr)
            except TypeError:
                tracked = tracker.update(det)

            if tracked is None or len(tracked) == 0 or tracked.tracker_id is None:
                continue

            all_tboxes = [
                (int(max(0, b[0])), int(max(0, b[1])), int(min(fw, b[2])), int(min(fh, b[3])))
                for b in tracked.xyxy
            ]
            frame_timeline.append((t_sec, all_tboxes))

            for tbox, tid_raw, tconf in zip(all_tboxes, tracked.tracker_id, tracked.confidence):
                if tid_raw is None:
                    continue
                tid = int(tid_raw)
                if tid < 0:
                    continue
                bw = tbox[2] - tbox[0]
                bh = tbox[3] - tbox[1]
                if bw < cfg.min_box_width or bh < cfg.min_box_height:
                    continue

                crop = bgr[tbox[1] : tbox[3], tbox[0] : tbox[2]].copy()
                sharp = _laplacian_sharpness(crop)
                area = bw * bh
                overlap = _box_overlap_ratio(tbox, all_tboxes)
                q = (np.log1p(area) * np.log1p(sharp + 1.0) * float(tconf)) * (1.0 - 0.65 * overlap)
                matched_kpt = _match_det_pose(tbox, boxes, det_kpts)

                raw_tracks.setdefault(tid, []).append(
                    {
                        "frame_idx": idx,
                        "pts_sec": round(t_sec, 3),
                        "bbox": tbox,
                        "sharpness": round(sharp, 2),
                        "area": area,
                        "overlap": round(overlap, 3),
                        "quality": float(q),
                        "crop": crop,
                        "kpts": matched_kpt,
                    }
                )

    if ep_idx < len(eps):
        _finish_current_episode()

    return results


def track_episode_and_select_keyframes(
    episode: PersonEpisode,
    detector: PersonDetector,
    pose_estimator: Optional[PoseEstimator] = None,
    cfg: Optional[PipelineConfig] = None,
    save_crops: bool = True,
) -> list[PersonTracklet]:
    """Convenience single-episode wrapper delegating to single-pass track_video_episodes."""
    res = track_video_episodes([episode], detector=detector, pose_estimator=pose_estimator, cfg=cfg, save_crops=save_crops)
    return res.get(episode.episode_id, [])
