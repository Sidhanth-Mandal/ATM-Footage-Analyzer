"""Video -> face extraction -> Milvus face similarity matching (no Qwen VLM)."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from sqlmodel import select

from .. import audit, paths
from ..db.models import Case, Clip, FaceRow, Track, VideoFaceSearch, now
from ..media.probe import FrameSource, ingest, sha256_file
from . import embed as emb
from .detview import detview
from .faces import dense_pass
from .index import FACES, MAX_LIMIT, FaceIndex, band_of, effective_bands
from .persons import FACE_TRACK_OFFSET, coarse_pass, iod_from_lmk, iou
from .quality import score_faces
from .select import select_best
from .types import PersonTrack, ScoredFace, TrackSample

log = logging.getLogger(__name__)
MIN_STORE_SCORE = 0.15
MAX_MATCHES_PER_TRACK = 40


def _write_png(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if ok:
        path.write_bytes(buf.tobytes())


def _prefilter(obs: list, n: int) -> list:
    if len(obs) <= n:
        return obs
    key = [o.det_conf * min(60.0, float(np.linalg.norm(o.lmk5[1] - o.lmk5[0]))) for o in obs]
    keep = sorted(np.argsort(key)[::-1][:n])
    return [obs[i] for i in keep]


def _score_with_oom_retry(obs, ctx, progress):
    try:
        return score_faces(obs, ctx.registry, ctx.cfg, progress)
    except Exception as e:
        if "out of memory" not in str(e).lower() and type(e).__name__ != "OutOfMemoryError":
            raise
        log.warning("CUDA OOM while scoring; halving batch and retrying once")
        try:
            ctx.registry.torch.cuda.empty_cache()
        except Exception:
            pass
        ctx.cfg.dense["batch"] = max(1, int(ctx.cfg.dense.batch) // 2)
        return score_faces(obs, ctx.registry, ctx.cfg, progress)


def _fallback_face_tracks(src: FrameSource, reg, cfg) -> list[PersonTrack]:
    """Direct SCRFD pass for short/close-up clips where full-body coarse tracking found no tracks."""
    from uniface import BYTETracker

    fps = float(cfg.coarse.sample_fps)
    fdet = reg.face_det()
    tracker = BYTETracker(
        track_thresh=float(cfg.coarse.face_track_conf),
        track_buffer=max(1, round(float(cfg.coarse.lost_s) * fps)),
        match_thresh=0.8,
    )
    by_id: dict[int, PersonTrack] = {}
    for pts, _idx, frame in src.iter_sampled(fps):
        view, _ = detview(frame, cfg)
        fs = fdet.detect(view)
        fb = np.array([[*f.bbox[:4], f.confidence] for f in fs], np.float32).reshape(-1, 5)
        fl = np.array([f.landmarks for f in fs], np.float32).reshape(-1, 5, 2)
        fo = tracker.update(fb.astype(np.float64)) if len(fb) else tracker.update(np.empty((0, 5)))
        for frow in fo:
            box, ftid = frow[:4], int(frow[4])
            j = int(np.argmax([iou(box, d[:4]) for d in fb])) if len(fb) else -1
            if j < 0 or iou(box, fb[j, :4]) < 0.3:
                continue
            d = fb[j]
            tid = FACE_TRACK_OFFSET + ftid
            ft = by_id.setdefault(tid, PersonTrack(tid, "face"))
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
    return [t for t in by_id.values() if t.samples]


def _serialize_query_face(face_key: str, search_id: str, sf: ScoredFace, fdir: Path) -> dict:
    _write_png(fdir / f"{face_key}_crop.png", sf.obs.raw_crop)
    _write_png(fdir / f"{face_key}_aligned.png", sf.obs.aligned)
    return {
        "key": face_key,
        "pts": round(float(sf.obs.pts), 3),
        "total": round(float(sf.q.total), 2),
        "grade": sf.q.grade,
        "searchable": bool(sf.q.searchable),
        "flags": list(sf.q.flags),
        "crop_url": f"/media/face-search/{search_id}/{face_key}/crop",
        "aligned_url": f"/media/face-search/{search_id}/{face_key}/aligned",
    }


def _db_face_brief(f: FaceRow, sim: float | None) -> dict:
    return {
        "face_id": f.id,
        "score": round(float(sim), 4) if sim is not None else None,
        "pts": round(float(f.pts), 3),
        "wall_time": f.wall_time,
        "total": round(float(f.total), 2),
        "grade": f.grade,
        "flags": list(f.flags_json or []),
        "crop_url": f"/media/face/{f.id}/crop",
        "aligned_url": f"/media/face/{f.id}/aligned",
        "frame_url": f"/media/face/{f.id}/frame" if f.frame_path else None,
    }


def run_video_face_search(search_id: str, ctx) -> dict:
    """Ingest -> coarse track -> dense face extraction -> AdaFace embed -> Milvus search (no Qwen)."""
    cfg = ctx.cfg
    with ctx.write() as s:
        vfs = s.get(VideoFaceSearch, search_id)
        if not vfs:
            raise RuntimeError(f"VideoFaceSearch {search_id} not found")
        vfs.status = "running"
        vfs.job_id = ctx.job.id
        orig_path = paths.absp(vfs.orig_path)
        orig_sha = vfs.orig_sha256

    workdir = paths.face_search_dir(search_id)
    ctx.progress(0.02, "probing and preparing video")
    res = ingest(orig_path, workdir, cfg, sha=orig_sha)
    if res.error:
        raise RuntimeError(res.error.message)

    rot = 0 if res.normalised else int(res.probe.rotation_deg)
    ctx.progress(0.12, "detecting people and faces")
    with FrameSource(res.analysis_path, rot) as src:
        tracks, _meta = coarse_pass(
            src,
            ctx.registry,
            cfg,
            "fascia",
            progress=lambda f, m: ctx.progress(0.12 + 0.33 * f, m),
            capture=None,
        )
        if not tracks:
            ctx.progress(0.40, "running direct face scan")
            tracks = _fallback_face_tracks(src, ctx.registry, cfg)

        min_h = 12.0 * float(cfg.quality.iod_min_px)
        big = [t for t in tracks if t.source == "face" or max(smp.bbox[3] - smp.bbox[1] for smp in t.samples) >= min_h]
        small = [t for t in tracks if t not in big]

        dense_res = {}
        if big:
            dense_res = dense_pass(
                src,
                big,
                ctx.registry,
                cfg,
                step=int(cfg.search.gallery_frame_step),
                progress=lambda f, m: ctx.progress(0.45 + 0.33 * f, f"extracting faces: {m}"),
            )

    fdir = workdir / "faces"
    track_entries: list[tuple[dict, np.ndarray | None]] = []

    for pt in small:
        track_entries.append(
            (
                {
                    "track_no": pt.track_id,
                    "source": pt.source,
                    "t_start": round(float(pt.t_start), 2),
                    "t_end": round(float(pt.t_end), 2),
                    "faces_scored": 0,
                    "searchable_count": 0,
                    "skipped_reason": f"person box shorter than {min_h:.0f} px (face too small)",
                    "best_faces": [],
                    "matches": [],
                },
                None,
            )
        )

    for i, pt in enumerate(big):
        ctx.progress(0.78 + 0.08 * i / max(1, len(big)), f"scoring faces for person {i + 1}/{len(big)}")
        obs, _stats = dense_res.get(pt.track_id, ([], None))
        obs = _prefilter(obs, max(60, 12 * int(cfg.search.faces_per_track)))
        scored = _score_with_oom_retry(obs, ctx, None) if obs else []
        picks = select_best(scored, int(cfg.select.top_k), float(cfg.select.min_gap_s), only_searchable=True)
        show = picks or select_best(scored, 3, float(cfg.select.min_gap_s), only_searchable=False)

        best_faces = [_serialize_query_face(f"t{pt.track_id}_f{j}", search_id, sf, fdir) for j, sf in enumerate(show)]

        q_tmpl = None
        skipped_reason = None
        if picks:
            vecs = emb.embed(
                ctx.registry,
                [sf.obs.aligned for sf in picks],
                enhanced=[False] * len(picks),
                searchable=[True] * len(picks),
                batch=int(cfg.dense.batch),
            )
            q_tmpl, _ = emb.template(vecs, [sf.q.total for sf in picks])
        else:
            skipped_reason = "no face detected" if not scored else "no searchable face (grade C or covered)"

        track_entries.append(
            (
                {
                    "track_no": pt.track_id,
                    "source": pt.source,
                    "t_start": round(float(pt.t_start), 2),
                    "t_end": round(float(pt.t_end), 2),
                    "faces_scored": len(scored),
                    "searchable_count": sum(1 for f in scored if f.q.searchable),
                    "skipped_reason": skipped_reason,
                    "best_faces": best_faces,
                    "matches": [],
                },
                q_tmpl,
            )
        )

    ctx.progress(0.88, "matching extracted face embeddings against Milvus database")
    idx = FaceIndex()
    n_faces_idx = idx.faces.ntotal
    n_tmpl_idx = idx.templates.ntotal
    bands, calibrated = effective_bands(dict(cfg.search.bands))

    with ctx.write() as s:
        f2t = {f.id: f.track_id for f in s.exec(select(FaceRow).where(FaceRow.embedding.is_not(None))).all()}
        cases_by_id = {c.id: c for c in s.exec(select(Case)).all()}
        clips_by_id = {c.id: c for c in s.exec(select(Clip)).all()}
        tracks_by_id = {t.id: t for t in s.exec(select(Track)).all()}

        for entry, q_tmpl in track_entries:
            if q_tmpl is None or (n_faces_idx == 0 and n_tmpl_idx == 0):
                continue
            raw = idx.search(q_tmpl, f2t, k_faces=max(2000, n_faces_idx))
            face_sims: dict[int, float] = {}
            if n_faces_idx:
                fhits = idx.c.search(
                    FACES,
                    data=[q_tmpl.astype(np.float32).ravel().tolist()],
                    anns_field="vector",
                    limit=min(max(2000, n_faces_idx), n_faces_idx, MAX_LIMIT),
                    search_params={"metric_type": "IP"},
                    output_fields=["id"],
                )[0]
                face_sims = {int(h["id"]): float(h["distance"]) for h in fhits}

            matches: list[dict] = []
            for tid, r in sorted(raw.items(), key=lambda kv: -kv[1]["score"]):
                score = float(r["score"])
                if score < MIN_STORE_SCORE:
                    continue
                tr = tracks_by_id.get(tid)
                if not tr:
                    continue
                clip = clips_by_id.get(tr.clip_id)
                if not clip:
                    continue
                case = cases_by_id.get(clip.case_id)

                top_fids = list(r.get("top_face_ids", []))
                top_rows = [s.get(FaceRow, fid) for fid in top_fids]
                top_rows = [f for f in top_rows if f is not None]
                if not top_rows:
                    top_rows = s.exec(
                        select(FaceRow)
                        .where(FaceRow.track_id == tid, FaceRow.embedding.is_not(None))
                        .order_by(FaceRow.total.desc())
                        .limit(4)
                    ).all()

                face_items = []
                for f in top_rows[:4]:
                    sim = face_sims.get(f.id)
                    if sim is None and f.embedding is not None:
                        sim = float(np.dot(q_tmpl, np.frombuffer(f.embedding, np.float32)))
                    face_items.append(_db_face_brief(f, sim))
                face_items.sort(key=lambda x: -(x["score"] if x["score"] is not None else -1.0))

                matches.append(
                    {
                        "track_id": tr.id,
                        "track_no": tr.track_no,
                        "clip_id": clip.id,
                        "clip_name": clip.orig_name,
                        "case_id": clip.case_id,
                        "case_ref": case.ref_no if case else "",
                        "case_title": case.title if case else "",
                        "score": round(score, 4),
                        "band": band_of(score, bands) or "low",
                        "template_sim": round(float(r["template_sim"]), 4)
                        if r.get("template_sim") is not None
                        else None,
                        "top3_mean": round(float(r["top3_mean"]), 4) if r.get("top3_mean") is not None else None,
                        "faces": face_items,
                    }
                )
                if len(matches) >= MAX_MATCHES_PER_TRACK:
                    break
            entry["matches"] = matches

        result = {
            "bands": bands,
            "calibrated": calibrated,
            "index_faces": n_faces_idx,
            "index_templates": n_tmpl_idx,
            "tracks": [entry for entry, _ in track_entries],
        }
        vfs = s.get(VideoFaceSearch, search_id)
        vfs.status = "done"
        vfs.error = None
        vfs.finished_at = now()
        vfs.result_json = result
        audit.append(
            s,
            "video_face_search_completed",
            user_id=ctx.job.created_by,
            role="system/worker",
            object_type="video_face_search",
            object_id=search_id,
            details={
                "tracks": len(track_entries),
                "total_matches": sum(len(e["matches"]) for e, _ in track_entries),
                "index_faces": n_faces_idx,
                "index_templates": n_tmpl_idx,
            },
        )
    return {
        "search_id": search_id,
        "tracks": len(track_entries),
        "matches": sum(len(e["matches"]) for e, _ in track_entries),
    }
