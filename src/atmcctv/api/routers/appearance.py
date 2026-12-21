"""Whole-person appearance (Qwen3-VL descriptions), natural-language people search and episode alerts.

Text queries are embedded with the SigLIP 2 text tower on the CPU in this process (loaded on first search);
vectors and the BM25 description index live in Milvus.
"""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends, Query
from sqlmodel import Session, select

from ... import audit, paths
from ...core import timemap as tmap
from ...core.types import TimeMap
from ...db.models import Clip, Episode, PersonProfile, Track, User, now
from ...db.session import read_session, write_session
from ...queue import enqueue
from .. import schemas as S
from ..deps import (
    APIError,
    accessible_case_ids,
    case_or_404,
    clip_or_404,
    get_db,
    investigator,
    media_user,
    not_found,
    track_or_404,
    viewer,
)
from .misc import _file

router = APIRouter(tags=["appearance"])


def _wall(clip: Clip, pts: float) -> str | None:
    try:
        return tmap.wall_iso(TimeMap.from_json(clip.timemap_json), pts)
    except Exception:  # noqa: BLE001
        return None


def _episode_of(eps: list[Episode], track_no: int) -> Episode | None:
    best = None
    for e in eps:
        if track_no in (e.track_nos_json or []) and (best is None or e.risk_score > best.risk_score):
            best = e
    return best


def _person(p: PersonProfile, tr: Track, clip: Clip, eps: list[Episode] | None = None) -> dict:
    e = _episode_of(eps or [], tr.track_no)
    kfs = [
        S.KeyframeOut(
            index=i,
            pts=k["pts"],
            wall_time=_wall(clip, k["pts"]),
            tier=k.get("tier"),
            url=f"/media/person/{tr.id}/{i}",
            upper_url=f"/media/person/{tr.id}/{i}?upper=1" if k.get("upper_path") else None,
        )
        for i, k in enumerate(p.keyframes_json or [])
    ]
    return dict(
        track_id=tr.id,
        track_no=tr.track_no,
        clip_id=clip.id,
        clip_name=clip.orig_name,
        case_id=clip.case_id,
        t_start=tr.t_start,
        t_end=tr.t_end,
        wall_start=_wall(clip, tr.t_start),
        status=p.status,
        visibility=p.visibility,
        spectral=p.spectral,
        summary=p.summary,
        attrs=p.attrs_json or {},
        flags=p.flags_json or [],
        keyframes=kfs,
        risk_level=e.risk_level if e else None,
        risk_score=e.risk_score if e else None,
        episode_id=e.id if e else None,
    )


@router.get("/clips/{clip_id}/people", response_model=list[S.PersonOut])
def clip_people(clip_id: str, u: User = Depends(viewer), s: Session = Depends(get_db)):
    c = clip_or_404(s, u, clip_id)
    eps = s.exec(select(Episode).where(Episode.clip_id == c.id)).all()
    out = []
    for p in s.exec(select(PersonProfile).where(PersonProfile.clip_id == c.id)).all():
        tr = s.get(Track, p.track_id)
        if tr:
            out.append(S.PersonOut(**_person(p, tr, c, eps)))
    return sorted(out, key=lambda x: x.t_start)


@router.get("/tracks/{track_id}/profile", response_model=S.PersonOut)
def track_profile(track_id: int, u: User = Depends(viewer), s: Session = Depends(get_db)):
    tr, c = track_or_404(s, u, track_id)
    p = s.exec(select(PersonProfile).where(PersonProfile.track_id == tr.id)).first()
    if not p:
        raise not_found("appearance profile")
    eps = s.exec(select(Episode).where(Episode.clip_id == c.id)).all()
    return S.PersonOut(**_person(p, tr, c, eps))


@router.post("/clips/{clip_id}/describe", response_model=S.JobOut)
def redescribe(clip_id: str, u: User = Depends(investigator)):
    from .. import serial

    with write_session() as s:
        c = clip_or_404(s, u, clip_id)
        if (
            not s.exec(select(PersonProfile).where(PersonProfile.clip_id == c.id)).first()
            and not s.exec(select(Episode).where(Episode.clip_id == c.id)).first()
        ):
            raise APIError(409, "NOT_TRACKED", "run tracking first (no people or episodes for this clip)")
        j = enqueue(s, "describe", {"clip_id": c.id, "force": True}, case_id=c.case_id, user_id=u.id)
        audit.append(
            s,
            "describe_requested",
            user_id=u.id,
            role=u.role,
            object_type="clip",
            object_id=c.id,
            details={"job_id": j.id},
        )
        return serial.job(j)


# ------------------------------------------------------------------ search


@router.post("/appearance/search", response_model=S.AppearanceSearchOut)
def appearance_search(body: S.AppearanceSearchIn, u: User = Depends(viewer)):
    from ...appearance import search as A
    from ...appearance.siglip import text_encoder
    from ...core.index import AppearanceIndex

    t0 = time.perf_counter()
    q = A.parse(body.query)
    # Read profiles & run SigLIP/Milvus outside write_session so CPU embedding never holds SQLite's write lock.
    with read_session() as s:
        allowed = accessible_case_ids(s, u)
        if body.case_id:
            case_or_404(s, u, body.case_id)
            cases = [body.case_id]
        else:
            cases = None if allowed is None else sorted(allowed)
        stmt = select(PersonProfile)
        if cases is not None:
            stmt = stmt.where(PersonProfile.case_id.in_(cases))
        if body.clip_ids:
            stmt = stmt.where(PersonProfile.clip_id.in_(body.clip_ids))
        profs = [p for p in s.exec(stmt).all() if p.status == "described" or p.embedded]
        n = len(profs)
        vis: dict[int, float] = {}
        kw: dict[int, float] = {}
        if profs:
            idx = AppearanceIndex()
            qv = text_encoder().encode_texts([A.prompt(body.query)])[0]
            lim = max(200, n)
            full = idx.dense(qv, "full", lim, cases)
            upper = idx.dense(qv, "upper", lim, cases)
            upper_q = any(A._kind(w) == "upper" for w, _ in q.garments)
            for tid in set(full) | set(upper):
                f, up = full.get(tid, 0.0), upper.get(tid, 0.0)
                vis[tid] = 0.65 * up + 0.35 * f if upper_q else max(f, up)
            kw = idx.keyword(body.query, lim, cases)
        kw_max = max(kw.values(), default=0.0) or 1.0
        clips: dict[str, Clip] = {}
        eps_by_clip: dict[str, list[Episode]] = {}
        hits = []
        for p in profs:
            st = A.structured(q, p.attrs_json or {})
            parts = dict(st["parts"])
            parts["visual"] = A.visual_norm(vis[p.track_id]) if p.track_id in vis else 0.0
            parts["keyword"] = (kw.get(p.track_id, 0.0) / kw_max) if kw else 0.0
            score = A.combine(parts)
            if score < body.min_score:
                continue
            hits.append((score, p, parts, st["why"], vis.get(p.track_id)))
        hits.sort(key=lambda h: -h[0])
        out = []
        for score, p, parts, why, raw_vis in hits:
            tr = s.get(Track, p.track_id)
            if tr is None:
                continue
            c = clips.get(p.clip_id) or s.get(Clip, p.clip_id)
            clips[c.id] = c
            if c.id not in eps_by_clip:
                eps_by_clip[c.id] = s.exec(select(Episode).where(Episode.clip_id == c.id)).all()
            d = _person(p, tr, c, eps_by_clip[c.id])
            if body.suspicious_only and not (p.flags_json or (d["risk_level"] in ("medium", "high", "critical"))):
                continue
            out.append(
                S.AppearanceHitOut(
                    **d,
                    score=round(score, 4),
                    matched=why,
                    parts={k: (round(v, 3) if v is not None else None) for k, v in parts.items()}
                    | {"visual_cosine": round(raw_vis, 4) if raw_vis is not None else None},
                )
            )
            if len(out) >= body.top_k:
                break
    took = round((time.perf_counter() - t0) * 1000, 1)
    with write_session() as s:
        audit.append(
            s,
            "appearance_search",
            user_id=u.id,
            role=u.role,
            object_type="case",
            object_id=body.case_id,
            details={"query": body.query, "hits": len(out), "searched": n, "top": [h.track_id for h in out[:10]]},
        )
    parsed = {
        "colours": [[c, k] for c, k in q.colour_constraints],
        "garments": [w for w, _ in q.garments],
        "items": [w for w, _ in q.items],
        "features": q.features,
        "gender": q.gender,
        "age": q.age,
        "concealment": q.concealment,
    }
    return S.AppearanceSearchOut(query=body.query, parsed=parsed, searched=n, hits=out, took_ms=took)


# ------------------------------------------------------------------ episodes / alerts


def _episode(s: Session, e: Episode, clip: Clip, with_people: bool = True) -> S.EpisodeOut:
    people = []
    if with_people:
        rows = {t.track_no: t for t in s.exec(select(Track).where(Track.clip_id == clip.id)).all()}
        for no in e.track_nos_json or []:
            tr = rows.get(no)
            if not tr:
                continue
            p = s.exec(select(PersonProfile).where(PersonProfile.track_id == tr.id)).first()
            if p:
                people.append(S.PersonOut(**_person(p, tr, clip, [e])))
    snaps = [
        {"index": i, "pts": x["pts"], "wall_time": _wall(clip, x["pts"]), "url": f"/media/scene/{e.id}/{i}"}
        for i, x in enumerate(e.snapshots_json or [])
    ]
    return S.EpisodeOut(
        id=e.id,
        clip_id=clip.id,
        clip_name=clip.orig_name,
        case_id=clip.case_id,
        idx=e.idx,
        t_start=e.t_start,
        t_end=e.t_end,
        wall_start=_wall(clip, e.t_start),
        status=e.status,
        risk_score=e.risk_score,
        risk_level=e.risk_level,
        is_suspicious=e.is_suspicious,
        categories=[c for c in (e.categories_json or []) if c != "none"],
        transaction_behavior=e.transaction_behavior,
        reasoning=e.reasoning,
        telemetry={k: v for k, v in (e.telemetry_json or {}).items() if k != "tracks"},
        tamper=e.tamper_json or [],
        snapshots=snaps,
        people=people,
        review=e.review,
        reviewed_by=e.reviewed_by,
        reviewed_at=e.reviewed_at,
        note=e.note,
    )


@router.get("/clips/{clip_id}/episodes", response_model=list[S.EpisodeOut])
def clip_episodes(clip_id: str, u: User = Depends(viewer), s: Session = Depends(get_db)):
    c = clip_or_404(s, u, clip_id)
    return [
        _episode(s, e, c) for e in s.exec(select(Episode).where(Episode.clip_id == c.id).order_by(Episode.idx)).all()
    ]


@router.get("/cases/{case_id}/alerts", response_model=list[S.EpisodeOut])
def case_alerts(
    case_id: str,
    min_score: int = Query(38, ge=0, le=100),
    include_dismissed: bool = False,
    u: User = Depends(viewer),
    s: Session = Depends(get_db),
):
    case_or_404(s, u, case_id)
    q = (
        select(Episode)
        .where(Episode.case_id == case_id, Episode.risk_score >= min_score)
        .order_by(Episode.risk_score.desc(), Episode.id)
    )
    out = []
    for e in s.exec(q).all():
        if e.review == "dismissed" and not include_dismissed:
            continue
        out.append(_episode(s, e, s.get(Clip, e.clip_id)))
    return out


@router.post("/episodes/{episode_id}/review", response_model=S.EpisodeOut)
def review_episode(episode_id: int, body: S.EpisodeReviewIn, u: User = Depends(investigator)):
    with write_session() as s:
        e = s.get(Episode, episode_id)
        if not e:
            raise not_found("episode")
        c = clip_or_404(s, u, e.clip_id)
        prev = e.review
        e.review, e.reviewed_by, e.reviewed_at, e.note = body.decision, u.id, now(), body.note
        audit.append(
            s,
            f"alert_{body.decision}",
            user_id=u.id,
            role=u.role,
            object_type="episode",
            object_id=e.id,
            details={
                "clip_id": c.id,
                "risk_score": e.risk_score,
                "categories": e.categories_json,
                "previous": prev,
                "note": body.note,
            },
        )
        return _episode(s, e, c)


# ------------------------------------------------------------------ media


@router.get("/media/person/{track_id}/{index}", tags=["media"])
def media_person(
    track_id: int, index: int, upper: bool = False, u: User = Depends(media_user), s: Session = Depends(get_db)
):
    tr, _ = track_or_404(s, u, track_id)
    p = s.exec(select(PersonProfile).where(PersonProfile.track_id == tr.id)).first()
    if not p or not (0 <= index < len(p.keyframes_json or [])):
        raise not_found("keyframe")
    k = p.keyframes_json[index]
    return _file(paths.absp(k.get("upper_path") if upper and k.get("upper_path") else k["path"]), "image/jpeg")


@router.get("/media/scene/{episode_id}/{index}", tags=["media"])
def media_scene(episode_id: int, index: int, u: User = Depends(media_user), s: Session = Depends(get_db)):
    e = s.get(Episode, episode_id)
    if not e:
        raise not_found("episode")
    clip_or_404(s, u, e.clip_id)
    if not (0 <= index < len(e.snapshots_json or [])):
        raise not_found("snapshot")
    return _file(paths.absp(e.snapshots_json[index]["path"]), "image/jpeg")
