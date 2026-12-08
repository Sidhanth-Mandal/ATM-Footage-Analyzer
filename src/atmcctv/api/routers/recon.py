"""Multi-view frontal face reconstruction: request, status, results, RBAC-checked media.

Reconstructions are investigative visual aids. They are never embedded, indexed or used for search.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Optional

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlmodel import Session, select

from ... import audit, paths
from ...db.models import Job, Reconstruction, User
from ...db.session import write_session
from ...queue import enqueue
from ..deps import APIError, can_access_case, get_db, investigator, media_user, not_found, track_or_404, viewer

router = APIRouter(tags=["reconstruction"])
NOCACHE = {"Cache-Control": "private, no-store"}


class ReconstructIn(BaseModel):
    """Optional overrides; defaults come from config `recon:`."""

    max_keyframes: Optional[int] = Field(default=None, ge=2, le=16)
    frame_step: Optional[int] = Field(default=None, ge=1, le=10)


class ReconOutput(BaseModel):
    name: str
    label: str
    track: str  # "A" camera-derived | "B" AI-restored
    url: str
    sha256: str
    verdict: Optional[str] = None
    audit: dict[str, Any] = {}
    params: dict[str, Any] = {}


class ReconKeyframe(BaseModel):
    index: int
    pts: float
    yaw: float
    pitch: float
    pose_bin: Optional[str]
    iod: float
    quality_total: float
    grade: str
    used: bool
    url: str
    info: dict[str, Any] = {}


class ReconstructionOut(BaseModel):
    id: int
    track_id: int
    clip_id: str
    status: str
    job_id: Optional[int] = None
    progress: Optional[float] = None
    message: Optional[str] = None
    error: Optional[str] = None
    created_at: datetime
    finished_at: Optional[datetime] = None
    primary: Optional[str] = None
    outputs: list[ReconOutput] = []
    keyframes: list[ReconKeyframe] = []
    coverage_url: Optional[str] = None
    contact_sheet_url: Optional[str] = None
    reconstruction: dict[str, Any] = {}
    geometry: dict[str, Any] = {}
    pose_bins: dict[str, int] = {}
    notes: list[str] = []


def _out(s: Session, r: Reconstruction) -> ReconstructionOut:
    j = s.get(Job, r.job_id) if r.job_id else None
    o = ReconstructionOut(
        id=r.id,
        track_id=r.track_id,
        clip_id=r.clip_id,
        status=r.status,
        job_id=r.job_id,
        progress=j.progress if j else None,
        message=j.message if j else None,
        error=r.error,
        created_at=r.created_at,
        finished_at=r.finished_at,
    )
    res = r.result_json or {}
    if r.status == "done" and res:
        base = f"/media/recon/{r.id}"
        o.primary = res.get("primary")
        o.outputs = [
            ReconOutput(
                name=n,
                label=v["short"],
                track=v["track"],
                url=f"{base}/{n}",
                sha256=v["sha256"],
                verdict=v.get("audit", {}).get("verdict"),
                audit=v.get("audit", {}),
                params=v.get("params", {}),
            )
            for n, v in res.get("outputs", {}).items()
        ]
        o.keyframes = [
            ReconKeyframe(
                index=k["index"],
                pts=k["pts"],
                yaw=k["yaw"],
                pitch=k["pitch"],
                pose_bin=k.get("pose_bin"),
                iod=k["iod"],
                quality_total=k["quality_total"],
                grade=k["grade"],
                used=k["used"],
                url=f"{base}/keyframe/{k['index']}",
                info={
                    x: k[x]
                    for x in ("reproj_px", "key_region_share", "masked_vertex_frac", "dropped", "flags")
                    if x in k
                },
            )
            for k in res.get("keyframes", [])
        ]
        o.coverage_url, o.contact_sheet_url = f"{base}/coverage", f"{base}/contact_sheet"
        o.reconstruction, o.geometry = res.get("reconstruction", {}), res.get("geometry", {})
        o.pose_bins, o.notes = res.get("pose_bins", {}), res.get("notes", [])
    return o


def _recon_or_404(s: Session, u: User, rid: int) -> Reconstruction:
    r = s.get(Reconstruction, rid)
    if not r or not can_access_case(s, u, r.case_id):
        raise not_found("reconstruction")
    return r


@router.post("/tracks/{track_id}/reconstruct", response_model=ReconstructionOut)
def reconstruct(track_id: int, body: ReconstructIn | None = None, u: User = Depends(investigator)):
    """Collect the angles of this person across the track and build a frontal face (queued GPU job)."""
    body = body or ReconstructIn()
    with write_session() as s:
        t, c = track_or_404(s, u, track_id)
        busy = s.exec(
            select(Reconstruction).where(
                Reconstruction.track_id == t.id, Reconstruction.status.in_(["queued", "running"])
            )
        ).first()
        if busy:
            raise APIError(409, "RECON_IN_PROGRESS", f"reconstruction {busy.id} for this track is still {busy.status}")
        params = body.model_dump(exclude_none=True)
        r = Reconstruction(track_id=t.id, clip_id=c.id, case_id=c.case_id, params_json=params, created_by=u.id)
        s.add(r)
        s.flush()
        j = enqueue(s, "reconstruct", {"reconstruction_id": r.id}, case_id=c.case_id, user_id=u.id)
        r.job_id = j.id
        audit.append(
            s,
            "reconstruction_requested",
            user_id=u.id,
            role=u.role,
            object_type="track",
            object_id=t.id,
            details={"reconstruction_id": r.id, "params": params, "job_id": j.id},
        )
        s.flush()
        return _out(s, r)


@router.get("/tracks/{track_id}/reconstructions", response_model=list[ReconstructionOut])
def list_reconstructions(track_id: int, u: User = Depends(viewer), s: Session = Depends(get_db)):
    t, _ = track_or_404(s, u, track_id)
    rows = s.exec(
        select(Reconstruction).where(Reconstruction.track_id == t.id).order_by(Reconstruction.id.desc())
    ).all()
    return [_out(s, r) for r in rows]


@router.get("/reconstructions/{recon_id}", response_model=ReconstructionOut)
def get_reconstruction(recon_id: int, u: User = Depends(viewer), s: Session = Depends(get_db)):
    return _out(s, _recon_or_404(s, u, recon_id))


@router.get("/media/recon/{recon_id}/keyframe/{index}", tags=["media"])
def media_recon_keyframe(recon_id: int, index: int, u: User = Depends(media_user), s: Session = Depends(get_db)):
    r = _recon_or_404(s, u, recon_id)
    kf = next((k for k in (r.result_json or {}).get("keyframes", []) if k["index"] == index), None)
    if kf is None:
        raise not_found("keyframe")
    return _file(r, kf["crop_path"])


@router.get("/media/recon/{recon_id}/{name}", tags=["media"])
def media_recon(recon_id: int, name: str, u: User = Depends(media_user), s: Session = Depends(get_db)):
    """Labelled output PNG (banner burned in, provenance in PNG text chunks)."""
    r = _recon_or_404(s, u, recon_id)
    res = r.result_json or {}
    if not re.fullmatch(r"[A-Za-z0-9_]+", name):
        raise not_found("file")
    if name in ("coverage", "contact_sheet"):
        rel = res.get(name, {}).get("path")
    else:
        rel = res.get("outputs", {}).get(name, {}).get("path")
    if not rel:
        raise not_found("file")
    return _file(r, rel)


def _file(r: Reconstruction, rel: str) -> FileResponse:
    root = paths.absp(r.workdir).resolve()
    p = (root / rel).resolve()
    if root not in p.parents or not p.exists():
        raise not_found("file")
    return FileResponse(p, media_type="image/png", headers=NOCACHE)
