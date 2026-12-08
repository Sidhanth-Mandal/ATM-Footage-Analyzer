"""Appearance + behaviour stage of the job graph.

coarse (persons.coarse_pass with capture) -> `write_captures` + `create_rows` -> describe job:
  1. SigLIP 2 vectors of every person's best body crops (GPU, FP16)
  2. release the other GPU models, start llama-server (Qwen3-VL-4B, parallel slots)
  3. clothing / accessories / carried objects per person (parallel requests)
  4. episode audit per presence window (4 scene frames + telemetry + people seen), fused risk score
  5. Milvus appearance rows (vectors + BM25 text) and DB rows
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import cv2
import numpy as np
from sqlmodel import Session, select

from .. import paths
from ..core.bodycap import pick_keyframes, visibility_and_upper
from ..core.index import AppearanceIndex
from ..core.types import PersonTrack
from ..db.models import Clip, Episode, PersonProfile, Track, now
from ..media.probe import sha256_file
from . import episodes as E
from . import profile as P
from . import vocab as V

log = logging.getLogger(__name__)
TIER_RANK = {"FULL_BODY": 3, "UPPER_BODY_ONLY": 2, "HEAD_SHOULDERS_ONLY": 1}


def _write(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return sha256_file(path)


def write_captures(clip: Clip, tracks: list[PersonTrack], capture: dict, meta: dict, cfg) -> dict:
    """Write keyframe crops and scene snapshots to disk (outside any DB transaction).

    Returns {"people": {track_no: {...}}, "episodes": [{...}]} for `create_rows`.
    """
    cdir = paths.clip_dir(clip.case_id, clip.id)
    for d in ("people", "scenes"):
        shutil.rmtree(cdir / d, ignore_errors=True)
    k = int((cfg.get("appearance") or {}).get("keyframes", 5))
    people: dict[int, dict] = {}
    for t in tracks:
        if t.source != "person":
            continue
        kfs = pick_keyframes(capture.get("body", {}).get(t.track_id, []), k)
        if not kfs:
            continue
        out, tiers = [], []
        for i, c in enumerate(kfs):
            tier, (ux0, uy0, ux1, uy1) = visibility_and_upper(c.bbox, c.kpts)
            p = cdir / "people" / str(t.track_id) / f"kf{i}.jpg"
            sha = _write(p, c.jpg)
            up_rel = None
            im = cv2.imdecode(np.frombuffer(c.jpg, np.uint8), cv2.IMREAD_COLOR)
            if im is not None and uy1 > uy0 + 8 and ux1 > ux0 + 8:
                ok, buf = cv2.imencode(".jpg", im[uy0:uy1, ux0:ux1], [cv2.IMWRITE_JPEG_QUALITY, 92])
                if ok:
                    up = cdir / "people" / str(t.track_id) / f"kf{i}_upper.jpg"
                    _write(up, buf.tobytes())
                    up_rel = paths.rel(up)
            head = bool(c.kpts is not None and len(c.kpts) >= 5 and float(np.max(c.kpts[:5, 2])) >= 0.3)
            out.append(
                {
                    "pts": round(c.pts, 3),
                    "path": paths.rel(p),
                    "sha256": sha,
                    "upper_path": up_rel,
                    "quality": round(c.q, 3),
                    "tier": tier,
                    "head_visible": head,
                    "bbox": [round(float(v), 1) for v in c.bbox],
                }
            )
            tiers.append(tier)
        people[t.track_id] = {"keyframes": out, "visibility": max(tiers, key=lambda x: TIER_RANK[x])}
    eps = []
    tamper = meta.get("tamper") or []
    for wi, (a, b) in enumerate(meta.get("windows") or []):
        shots = capture.get("scenes", {}).get(wi, [])
        if len(shots) > 4:
            shots = [shots[int(i)] for i in np.linspace(0, len(shots) - 1, 4).round().astype(int)]
        snaps = []
        for j, (pts, jpg) in enumerate(shots):
            p = cdir / "scenes" / f"w{wi}_{j}.jpg"
            snaps.append({"pts": round(pts, 2), "path": paths.rel(p), "sha256": _write(p, jpg)})
        nos = [t.track_id for t in tracks if t.source == "person" and t.t_end >= a and t.t_start <= b]
        if not nos and not snaps:
            continue
        eps.append(
            {
                "idx": wi,
                "t_start": float(a),
                "t_end": float(b),
                "track_nos": nos,
                "snapshots": snaps,
                "tamper": [x for x in tamper if not (x["t_end"] < a or x["t_start"] > b)],
            }
        )
    return {"people": people, "episodes": eps}


def delete_rows(s: Session, clip_id: str) -> None:
    for p in s.exec(select(PersonProfile).where(PersonProfile.clip_id == clip_id)).all():
        s.delete(p)
    for e in s.exec(select(Episode).where(Episode.clip_id == clip_id)).all():
        s.delete(e)
    try:
        AppearanceIndex().remove_clip(clip_id)
    except Exception as e:  # noqa: BLE001  (vectors are re-written by the next describe job)
        log.warning("could not remove appearance vectors of clip %s: %s", clip_id, e)


def create_rows(s: Session, clip: Clip, rows_by_no: dict[int, Track], written: dict) -> int:
    n = 0
    for no, d in written["people"].items():
        tr = rows_by_no.get(no)
        if tr is None:
            continue
        s.add(
            PersonProfile(
                track_id=tr.id,
                clip_id=clip.id,
                case_id=clip.case_id,
                keyframes_json=d["keyframes"],
                visibility=d["visibility"],
            )
        )
        n += 1
    for e in written["episodes"]:
        s.add(
            Episode(
                clip_id=clip.id,
                case_id=clip.case_id,
                idx=e["idx"],
                t_start=e["t_start"],
                t_end=e["t_end"],
                track_nos_json=e["track_nos"],
                snapshots_json=e["snapshots"],
                tamper_json=e["tamper"],
            )
        )
    return n


# ------------------------------------------------------------------ describe job


def _img(rel: str | None) -> np.ndarray | None:
    if not rel:
        return None
    p = paths.absp(rel)
    return cv2.imread(str(p)) if p and p.exists() else None


def _pick_two(kfs: list[dict]) -> list[int]:
    """Best keyframe (visibility tier, then quality) + the one furthest from it in time (another angle)."""
    if not kfs:
        return []
    best = max(range(len(kfs)), key=lambda i: (TIER_RANK.get(kfs[i]["tier"], 0), kfs[i]["quality"]))
    if len(kfs) == 1:
        return [best]
    other = max(
        (i for i in range(len(kfs)) if i != best),
        key=lambda i: (
            abs(kfs[i]["pts"] - kfs[best]["pts"]) > 1.0,
            TIER_RANK.get(kfs[i]["tier"], 0),
            abs(kfs[i]["pts"] - kfs[best]["pts"]),
        ),
    )
    return [best, other]


def h_describe(payload: dict, ctx) -> dict:
    from ..jobs import _track_objs  # local import: jobs imports this module
    from ..vlm import get_vlm

    cfg = ctx.cfg
    acfg = cfg.get("appearance") or {}
    force = bool(payload.get("force"))
    with ctx.write() as s:
        clip = s.get(Clip, payload["clip_id"])
        profs = s.exec(select(PersonProfile).where(PersonProfile.clip_id == clip.id)).all()
        eps = s.exec(select(Episode).where(Episode.clip_id == clip.id).order_by(Episode.idx)).all()
        no_of = {t.id: t.track_no for t in s.exec(select(Track).where(Track.clip_id == clip.id)).all()}
        todo = [
            (p.id, p.track_id, no_of.get(p.track_id), list(p.keyframes_json or []), p.visibility)
            for p in profs
            if force or p.status != "described" or not p.embedded
        ]
        ep_todo = [
            (
                e.id,
                e.idx,
                e.t_start,
                e.t_end,
                list(e.track_nos_json or []),
                list(e.snapshots_json or []),
                list(e.tamper_json or []),
            )
            for e in eps
            if force or e.status != "audited"
        ]
        case_id, clip_id = clip.case_id, clip.id
    if not todo and not ep_todo:
        return {"people": 0, "episodes": 0}
    tracks, meta = _track_objs(clip)
    fps = float(meta.get("sample_fps") or cfg.coarse.sample_fps)
    W, H = int(meta.get("width") or 0), int(meta.get("height") or 0)
    with ctx.write() as s:
        from ..db.models import Atm

        atm = s.get(Atm, clip.atm_id) if clip.atm_id else None
        rois = dict((atm.rois_json if atm else {}) or {})
        cam = atm.camera_type if atm and atm.camera_type in ("fascia", "lobby") else "fascia"

    # 1. images + spectral mode (night IR clips get no colour attributes)
    ctx.progress(0.02, "loading person crops")
    crops = {pid: [(_img(k["path"]), _img(k.get("upper_path"))) for k in kfs] for pid, _, _, kfs, _ in todo}
    scene_imgs = {
        eid: [im for im in (_img(x["path"]) for x in snaps) if im is not None] for eid, _, _, _, _, snaps, _ in ep_todo
    }
    sample = [im for v in scene_imgs.values() for im in v][:6] or [
        c[0][0] for c in crops.values() if c and c[0][0] is not None
    ][:6]
    spectral = P.spectral_mode(sample)

    # 2. SigLIP 2 vectors
    vecs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if todo:
        ctx.progress(0.05, "appearance vectors (SigLIP 2)")
        from .siglip import mean_unit

        sig = ctx.registry.siglip()
        for pid, *_ in todo:
            full = [f for f, _ in crops[pid] if f is not None]
            if not full:
                continue
            upper = [u if u is not None else f for f, u in crops[pid] if f is not None]
            fv = sig.encode_images(full)
            uv = sig.encode_images(upper)
            vecs[pid] = (mean_unit(fv), mean_unit(uv))
    # 3. free the GPU for llama-server
    ctx.registry.release_all()
    vlm = get_vlm()
    ctx.progress(0.12, "starting Qwen3-VL")
    vlm.start(verify=True)
    max_tok = int(acfg.get("max_tokens", 420))

    def describe(item):
        pid, _tid, _no, kfs, vis = item
        idx = _pick_two(kfs)
        ims = [crops[pid][i][0] for i in idx if crops[pid][i][0] is not None]
        if not ims:
            return None
        return vlm.chat_json(
            V.CLOTHING_SYSTEM, P.clothing_request(ims, spectral, vis or "FULL_BODY"), V.CLOTHING_SCHEMA, max_tok
        )

    n_total = max(1, len(todo) + len(ep_todo))
    done = [0]

    def tick(_i, _r, _e):
        done[0] += 1
        ctx.progress(0.15 + 0.83 * done[0] / n_total, f"Qwen3-VL {done[0]}/{n_total}")

    t_res = vlm.map_parallel(describe, todo, tick)
    attrs_by_no: dict[int, dict] = {}
    rows = []
    with ctx.write() as s:
        for (pid, tid, no, _kfs, _vis), raw in zip(todo, t_res):
            p = s.get(PersonProfile, pid)
            if p is None:
                continue
            a = P.normalise(raw, spectral)
            kfs = p.keyframes_json or []
            if kfs and not any(k.get("head_visible", True) for k in kfs) and a["face_concealment"] != "none":
                # no head keypoint in any crop (legs/torso only): a face-cover answer cannot be grounded
                a["face_concealment_unverified"] = a["face_concealment"]
                a["face_concealment"] = "none"
            kin_t = next((t for t in tracks if t.track_id == no), None)
            ratio, kflags = E.track_kinematics(kin_t, cfg) if kin_t else (0.0, [])
            p.attrs_json, p.vlm_json, p.spectral = a, raw, spectral
            p.flags_json = sorted(set(P.flags_of(a) + kflags))
            p.kinematics_json = {
                "hands_near_head": ratio,
                "crouch_ratio": E.crouch_ratio(kin_t) if kin_t else None,
                "dwell_s": round(kin_t.duration, 1) if kin_t else None,
            }
            p.summary = a.get("summary") or P.summary_line(a) or None
            p.search_text = P.search_text(a)
            p.status = "described" if raw else "failed"
            p.models_json = {"vlm": vlm.cfg.model, "siglip": ctx.registry.files.get("siglip")}
            p.updated_at = now()
            if no is not None:
                attrs_by_no[no] = a
            if pid in vecs:
                rows.append(
                    {
                        "id": tid,
                        "case_id": case_id,
                        "clip_id": clip_id,
                        "full": vecs[pid][0],
                        "upper": vecs[pid][1],
                        "text": p.search_text,
                    }
                )
                p.embedded = True
        # people described earlier (not in todo) still count for the episode audit
        for p in s.exec(select(PersonProfile).where(PersonProfile.clip_id == clip_id)).all():
            no = no_of.get(p.track_id)
            if no is not None and no not in attrs_by_no and p.attrs_json:
                attrs_by_no[no] = p.attrs_json
    AppearanceIndex().upsert(rows)

    # 4. episode audits
    tels = {eid: E.telemetry(tracks, a, b, fps, cfg, W, H, rois, cam) for eid, _, a, b, _, _, _ in ep_todo}

    def audit(item):
        eid, idx, a, b, nos, _snaps, tamper = item
        ims = scene_imgs.get(eid) or []
        if not ims:
            return None
        subj = [
            f"person #{n}: {P.summary_line(attrs_by_no[n]) or attrs_by_no[n].get('summary') or 'unknown'}"
            for n in nos
            if n in attrs_by_no
        ]
        return vlm.chat_json(
            V.SUSPICION_SYSTEM,
            E.audit_request(ims, f"W{idx}", b - a, spectral, tels[eid], tamper, subj),
            V.SUSPICION_SCHEMA,
            300,
        )

    e_res = vlm.map_parallel(audit, ep_todo, tick)
    n_susp = 0
    with ctx.write() as s:
        for (eid, _idx, a, b, nos, _snaps, tamper), raw in zip(ep_todo, e_res):
            e = s.get(Episode, eid)
            if e is None:
                continue
            au = E.normalise_audit(raw)
            fused = E.fuse(a, b, tels[eid], [{"track_no": n, "attrs": attrs_by_no.get(n)} for n in nos], tamper, au)
            e.telemetry_json, e.audit_json = tels[eid], au
            e.risk_score, e.risk_level, e.is_suspicious = (
                fused["risk_score"],
                fused["risk_level"],
                fused["is_suspicious"],
            )
            e.categories_json, e.transaction_behavior = fused["categories"], fused["transaction_behavior"]
            e.reasoning, e.status = fused["reasoning"], ("audited" if au else "failed")
            n_susp += int(e.is_suspicious)
        ctx.audit(
            s,
            "appearance_described",
            "clip",
            clip_id,
            {
                "people": len(todo),
                "embedded": len(rows),
                "episodes": len(ep_todo),
                "suspicious": n_susp,
                "spectral": spectral,
                "vlm": vlm.cfg.model,
            },
        )
    return {
        "people": len(todo),
        "embedded": len(rows),
        "episodes": len(ep_todo),
        "suspicious_episodes": n_susp,
        "spectral": spectral,
    }
