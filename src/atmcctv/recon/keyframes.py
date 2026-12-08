"""Stage 1: pick angle-diverse keyframes of one track, build per-frame occlusion masks, raw identity centroids.

Everything here uses original pixels and the app's existing models (SCRFD, eDifFIQA, head pose, BiSeNet,
XSeg, AdaFace, ArcFace). Output: <workdir>/stage1.json plus keyframe images under <workdir>/stage1/.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from ..core.embed import l2n
from ..core.faces import dense_pass
from ..core.quality import (
    EYE_G,
    HAIR,
    HAT,
    L_BROW,
    L_EAR,
    L_EYE,
    L_LIP,
    MOUTH,
    NECK,
    NOSE,
    R_BROW,
    R_EAR,
    R_EYE,
    SKIN,
    U_LIP,
    _parse_batch,
    face_region_polygon,
    score_faces,
)
from ..core.types import PersonTrack, ScoredFace

log = logging.getLogger(__name__)

# yaw bins (deg, negative = subject's face turned to image left) x pitch strata, as in the design doc
YAW_BINS = [
    ("left_profile", -90, -50),
    ("left_3q", -50, -18),
    ("frontal", -18, 18),
    ("right_3q", 18, 50),
    ("right_profile", 50, 90.01),
]
INTERIOR = (SKIN, L_BROW, R_BROW, L_EYE, R_EYE, NOSE, MOUTH, U_LIP, L_LIP)


class NotEnoughViews(Exception):
    pass


def pose_bin(yaw: float, pitch: float) -> str | None:
    for name, lo, hi in YAW_BINS:
        if lo <= yaw < hi:
            return f"{name}_{'down' if pitch < -20 else 'level'}"
    return None


def utility(sf: ScoredFace) -> float:
    s = sf.q.sub
    return float(0.35 * s["fiqa"] + 0.25 * s["sharpness"] + 0.20 * s["resolution"] + 0.20 * s["occlusion"])


def _usable(sf: ScoredFace, min_iod: float) -> bool:
    r = sf.q.raw
    return (
        sf.obs.det_conf >= 0.5
        and r["iod_px"] >= min_iod
        and abs(r["yaw"]) <= 90
        and r["pitch"] >= -65
        and r["visible_frac"] >= 0.2
        and not r.get("parse_unreliable")
        and not sf.obs.touches_edge
    )


def select_keyframes(
    scored: list[ScoredFace], max_k: int, per_bin: int = 2, min_gap_s: float = 0.4, min_iod: float = 10.0
) -> tuple[list[ScoredFace], int, dict]:
    """Top `per_bin` frames per populated pose bin (temporal gap enforced), capped at max_k.
    Returns (keyframes, index of the reference keyframe, bin histogram)."""
    pool = [f for f in scored if _usable(f, min_iod)]
    bins: dict[str, list[ScoredFace]] = {}
    for f in pool:
        b = pose_bin(float(f.q.raw["yaw"]), float(f.q.raw["pitch"]))
        if b:
            bins.setdefault(b, []).append(f)
    picks: dict[str, list[ScoredFace]] = {}
    for b, fs in bins.items():
        chosen: list[ScoredFace] = []
        for f in sorted(fs, key=lambda x: -utility(x)):
            if any(abs(f.obs.pts - c.obs.pts) < min_gap_s for c in chosen):
                continue
            chosen.append(f)
            if len(chosen) >= per_bin:
                break
        picks[b] = chosen
    # one per bin first (most useful bins first), then the second picks, until max_k
    order = sorted(picks, key=lambda b: -utility(picks[b][0]))
    out: list[ScoredFace] = [picks[b][0] for b in order][:max_k]
    for rank in range(1, per_bin):
        for b in order:
            if len(out) >= max_k:
                break
            if len(picks[b]) > rank:
                out.append(picks[b][rank])
    out.sort(key=lambda f: f.obs.pts)
    if len(out) < 2:
        raise NotEnoughViews(f"only {len(out)} usable face view(s) in this track; at least 2 are needed")

    def frontal_score(f: ScoredFace) -> float:
        y, p = abs(float(f.q.raw["yaw"])), abs(float(f.q.raw["pitch"]))
        return utility(f) * max(0.05, 1 - y / 45) * max(0.2, 1 - p / 60)

    ref = int(np.argmax([frontal_score(f) for f in out]))
    hist = {b: len(v) for b, v in sorted(bins.items())}
    return out, ref, hist


def validity_mask(frame: np.ndarray, sf: ScoredFace, registry, sunglasses: bool = False) -> tuple[np.ndarray, dict]:
    """Full-frame uint8 mask: 255 where the pixel shows the subject's own face/head (not cap, sunglasses, hand,
    face mask, clothing, background)."""
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in sf.obs.bbox[:4]]
    s = 1.7 * max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    a0, b0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
    a1, b1 = int(min(W, cx + s / 2)), int(min(H, cy + s / 2))
    crop = frame[b0:b1, a0:a1]
    cls = _parse_batch(registry, [crop], 1)[0]
    # lenses are treated as opaque only when the person's appearance profile (Qwen3-VL) lists sunglasses
    interior_cls = INTERIOR if sunglasses else INTERIOR + (EYE_G,)
    lmk = sf.obs.lmk5.astype(np.float32)
    iod = float(np.linalg.norm(lmk[1] - lmk[0]))
    # brow-to-chin region from the landmarks. Inside it BiSeNet's face labels are trusted (XSeg drops the
    # chin and mouth on steep downward views). BiSeNet's known failure on blurred faces is "hat" across the
    # face; inside the region that label is treated as a parse failure, not as a cap.
    poly = np.zeros(cls.shape, np.uint8)
    cv2.fillConvexPoly(
        poly, cv2.convexHull((face_region_polygon(lmk - np.array([a0, b0], np.float32))).astype(np.int32)), 1
    )
    poly = cv2.dilate(poly, np.ones((3, 3), np.uint8), iterations=max(1, int(iod * 0.08))).astype(bool)
    hat_in_poly = float((cls[poly] == HAT).mean()) if poly.any() else 0.0
    inside = np.isin(cls, interior_cls) | ((cls == HAT) & (hat_in_poly > 0.3))
    # outside it: hair and ears from BiSeNet; skin/neck only where XSeg agrees (hands are skin-coloured)
    xs = registry.xseg().parse(frame, landmarks=lmk)[b0:b1, a0:a1]
    outside = np.isin(cls, (HAIR, L_EAR, R_EAR)) | (np.isin(cls, (SKIN, NECK)) & (xs >= 0.5))
    m = np.where(poly, inside, outside)
    k = max(1, int(round(iod / 18)))
    m = cv2.erode(m.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)).astype(bool)
    full = np.zeros((H, W), np.uint8)
    full[b0:b1, a0:a1] = m.astype(np.uint8) * 255
    stats = {
        "face_region_valid_frac": round(float(m[poly].mean()) if poly.any() else 0.0, 4),
        "hat_label_in_face_region": round(hat_in_poly, 4),
        "xseg_face_frac": round(float((xs >= 0.5).mean()), 4),
        "sunglasses": sunglasses,
        "parse_crop": [a0, b0, a1, b1],
    }
    return full, stats


def _embed(registry, model: str, aligned: list[np.ndarray]) -> np.ndarray:
    m = registry.recognizer() if model == "adaface" else registry.arcface()
    blobs = [m.preprocess(a) for a in aligned]
    outs = registry.run_batched(m.session, m.input_name, m.output_names, blobs, 16)
    return l2n(np.stack([np.asarray(o, np.float32).ravel() for o in outs]))


def identity_reference(registry, faces: list[ScoredFace]) -> dict:
    """Raw multi-frame identity centroids on two independent backbones, plus the raw frames' own agreement
    with the centroid (leave-one-out) as the baseline for the verification stage."""
    w = np.array([(f.q.total / 100.0) ** 2 + 1e-3 for f in faces], np.float32)
    out = {}
    for model in ("adaface", "arcface"):
        e = _embed(registry, model, [f.obs.aligned for f in faces])
        c = l2n((w[:, None] * e).sum(0))
        loo = []
        for i in range(len(e)):
            ci = l2n((np.delete(w, i)[:, None] * np.delete(e, i, 0)).sum(0)) if len(e) > 1 else c
            loo.append(float(e[i] @ ci))
        out[model] = {"centroid": c, "raw_loo_sims": loo, "raw_median": float(np.median(loo))}
    return out


def extract(
    src,
    track: PersonTrack,
    registry,
    cfg,
    workdir: Path,
    progress: Callable[[float, str], None] | None = None,
    sunglasses: bool = False,
) -> dict:
    rc = cfg.recon
    workdir.mkdir(parents=True, exist_ok=True)
    kdir = workdir / "stage1"
    kdir.mkdir(exist_ok=True)

    def prog(lo, hi):
        return (lambda f, m: progress(lo + (hi - lo) * f, m)) if progress else None

    res = dense_pass(src, [track], registry, cfg, step=int(rc.frame_step), progress=prog(0.0, 0.5))
    obs, stats = res[track.track_id]
    if not obs:
        raise NotEnoughViews("no face was detected in this track")
    if len(obs) > int(rc.max_faces_scored):  # keep the most promising, spread over time
        key = np.array([o.det_conf * min(60.0, float(np.linalg.norm(o.lmk5[1] - o.lmk5[0]))) for o in obs])
        keep = sorted(np.argsort(key)[::-1][: int(rc.max_faces_scored)])
        obs = [obs[i] for i in keep]
    cfg.flags["use_yoloe"] = False  # headwear flags are not needed here; the parser masks caps
    scored = score_faces(obs, registry, cfg, prog(0.5, 0.8))
    kfs, ref, hist = select_keyframes(
        scored, int(rc.max_keyframes), int(rc.per_bin), float(rc.min_gap_s), float(rc.min_iod_px)
    )
    if progress:
        progress(0.82, f"{len(kfs)} keyframes over {len(hist)} pose bins; building occlusion masks")

    H = W = None
    entries = []
    for i, sf in enumerate(kfs):
        frame = src.get(sf.obs.pts)
        if frame is None:
            raise RuntimeError(f"could not re-decode the frame at {sf.obs.pts:.3f}s")
        H, W = frame.shape[:2]
        mask, mstats = validity_mask(frame, sf, registry, sunglasses)
        stem = f"kf{i:02d}"
        cv2.imwrite(str(kdir / f"{stem}_frame.png"), frame)
        cv2.imwrite(str(kdir / f"{stem}_mask.png"), mask)
        cv2.imwrite(str(kdir / f"{stem}_crop.png"), sf.obs.raw_crop)
        r = sf.q.raw
        entries.append(
            {
                "index": i,
                "pts": round(float(sf.obs.pts), 4),
                "frame_idx": int(sf.obs.frame_idx),
                "frame_path": f"stage1/{stem}_frame.png",
                "mask_path": f"stage1/{stem}_mask.png",
                "crop_path": f"stage1/{stem}_crop.png",
                "bbox": [round(float(v), 2) for v in sf.obs.bbox[:4]],
                "lmk5": np.round(sf.obs.lmk5, 2).tolist(),
                "yaw": round(float(r["yaw"]), 2),
                "pitch": round(float(r["pitch"]), 2),
                "roll": round(float(r["roll"]), 2),
                "pose_bin": pose_bin(float(r["yaw"]), float(r["pitch"])),
                "iod": round(float(r["iod_px"]), 2),
                "fiqa_raw": round(float(r["fiqa_raw"]), 4),
                "sharpness": round(float(sf.q.sub["sharpness"]), 4),
                "quality_total": sf.q.total,
                "grade": sf.q.grade,
                "utility": round(utility(sf), 4),
                "flags": sf.q.flags,
                "mask": mstats,
            }
        )
        if progress:
            progress(0.82 + 0.12 * (i + 1) / len(kfs), f"keyframe {i + 1}/{len(kfs)}")

    # identity reference: best raw frames of the track (any pose) + the keyframes
    top = sorted(scored, key=lambda f: -f.q.total)[: int(rc.identity_top_n)]
    pool = list({id(f): f for f in top + kfs}.values())
    ident = identity_reference(registry, pool)
    np.savez(kdir / "identity.npz", adaface=ident["adaface"]["centroid"], arcface=ident["arcface"]["centroid"])
    man = {
        "frame_size": [int(W), int(H)],
        "reference": ref,
        "keyframes": entries,
        "pose_bins": hist,
        "faces_detected": len(res[track.track_id][0]),
        "faces_scored": len(scored),
        "frames_scanned": stats.frames,
        "identity": {
            m: {"raw_median": round(v["raw_median"], 4), "n": len(v["raw_loo_sims"])} for m, v in ident.items()
        },
        "identity_frames_pts": [round(float(f.obs.pts), 3) for f in pool],
    }
    (workdir / "stage1.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    if progress:
        progress(1.0, "keyframes ready")
    return man
