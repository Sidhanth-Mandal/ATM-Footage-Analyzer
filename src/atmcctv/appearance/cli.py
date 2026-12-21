"""Appearance / episode CLI commands (the teammate v5 `atm-forensics` commands on top of the main pipeline).

  atmcctv extract-episodes <video|dir> ... [--json-out FILE]      stage-1 presence windows only, no database
  atmcctv index <video|dir> ... [--case REF] [--faces]            full job graph in-process, HTML dashboard
  atmcctv search "<query>" [--case REF] [--top-k N]               clothing / accessory / object search
  atmcctv list-suspicious [--case REF] [--min-score N]            flagged episodes, HTML alert dashboard
  atmcctv list-episodes [--case REF]
  atmcctv list-tracks [--case REF]

`index` registers the videos as clips of a case (created when missing) exactly like an upload, then runs the
queued jobs of that case in this process (ingest -> timemap -> coarse -> describe [-> index with --faces]).
Do not run it while the GPU worker (`python -m atmcctv.worker`) is processing jobs: both would use the GPU.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import sys
import time
import uuid
from pathlib import Path

VIDEO_EXTS = {
    ".mp4",
    ".avi",
    ".mkv",
    ".mov",
    ".wmv",
    ".flv",
    ".mpg",
    ".mpeg",
    ".m4v",
    ".ts",
    ".264",
    ".h264",
    ".265",
    ".h265",
    ".dav",
}
EXT_RE = re.compile(r"^\.[A-Za-z0-9]{1,8}$")  # same rule as the upload route


# ------------------------------------------------------------------ helpers


def videos(args: list[str]) -> list[Path]:
    """Files as given plus every video file under given directories (recursive, sorted)."""
    out: list[Path] = []
    for a in args:
        p = Path(a)
        if p.is_dir():
            out += [f for f in sorted(p.rglob("*")) if f.is_file() and f.suffix.lower() in VIDEO_EXTS]
        elif p.is_file():
            out.append(p)
        else:
            print(f"warning: not found: {a}", file=sys.stderr)
    return out


def table(title: str, headers: list[str], rows: list[list], max_w: int = 60) -> None:
    cells = [[str(c) if c is not None else "" for c in r] for r in rows]
    cells = [[c if len(c) <= max_w else c[: max_w - 3] + "..." for c in r] for r in cells]
    widths = [max([len(h)] + [len(r[i]) for r in cells]) for i, h in enumerate(headers)]
    print(f"\n{title}")
    print("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    print("  ".join("-" * w for w in widths))
    for r in cells:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)))
    if not rows:
        print("(none)")


def _report_path(a, name: str) -> Path:
    from ..settings import data_dir

    return Path(a.report) if a.report else data_dir() / "reports" / f"{name}.html"


def _case_ids(s, ref: str | None) -> list[str] | None:
    """Case ids for --case (ref no. or id), None = all cases."""
    from sqlmodel import or_, select

    from ..db.models import Case

    if not ref:
        return None
    ids = [c.id for c in s.exec(select(Case).where(or_(Case.ref_no == ref, Case.id == ref))).all()]
    if not ids:
        sys.exit(f"no case with ref no. or id {ref!r}")
    return ids


def _cli_user():
    """In-memory admin identity for calling API functions from the CLI (never stored)."""
    from ..db.models import User

    return User(username="cli", password_hash="", role="admin")


def person_dict(p, tr, clip, eps) -> dict:
    """Report/table dict for one PersonProfile (API fields + local keyframe files)."""
    from .. import paths
    from ..api.routers.appearance import _person

    d = _person(p, tr, clip, eps)
    d["keyframes"] = [(float(k["pts"]), paths.absp(k["path"])) for k in p.keyframes_json or []]
    d["kinematics"] = p.kinematics_json or {}
    return d


def alert_dict(e, clip) -> dict:
    from .. import paths

    return {
        "clip_name": clip.orig_name,
        "idx": e.idx,
        "t_start": e.t_start,
        "t_end": e.t_end,
        "status": e.status,
        "risk_score": e.risk_score,
        "risk_level": e.risk_level,
        "is_suspicious": e.is_suspicious,
        "categories": [c for c in e.categories_json or [] if c != "none"],
        "transaction_behavior": e.transaction_behavior,
        "reasoning": e.reasoning,
        "telemetry": e.telemetry_json or {},
        "n_people": len(e.track_nos_json or []),
        "snapshots": [(float(x["pts"]), paths.absp(x["path"])) for x in e.snapshots_json or []],
    }


def _people(s, case_ids: list[str] | None, clip_ids: list[str] | None = None) -> list[dict]:
    from sqlmodel import select

    from ..db.models import Clip, Episode, PersonProfile, Track

    q = select(PersonProfile)
    if case_ids is not None:
        q = q.where(PersonProfile.case_id.in_(case_ids))
    if clip_ids is not None:
        q = q.where(PersonProfile.clip_id.in_(clip_ids))
    out, clips, eps = [], {}, {}
    for p in s.exec(q).all():
        tr = s.get(Track, p.track_id)
        if tr is None:
            continue
        if p.clip_id not in clips:
            clips[p.clip_id] = s.get(Clip, p.clip_id)
            eps[p.clip_id] = s.exec(select(Episode).where(Episode.clip_id == p.clip_id)).all()
        out.append(person_dict(p, tr, clips[p.clip_id], eps[p.clip_id]))
    return sorted(out, key=lambda d: (d["clip_name"], d["t_start"]))


def _episodes(
    s,
    case_ids: list[str] | None,
    clip_ids: list[str] | None = None,
    min_score: int | None = None,
    include_dismissed: bool = True,
) -> list[dict]:
    from sqlmodel import select

    from ..db.models import Clip, Episode

    q = select(Episode)
    if case_ids is not None:
        q = q.where(Episode.case_id.in_(case_ids))
    if clip_ids is not None:
        q = q.where(Episode.clip_id.in_(clip_ids))
    if min_score is not None:
        q = q.where(Episode.risk_score >= min_score)
    out = []
    clips: dict = {}
    for e in s.exec(q).all():
        if e.review == "dismissed" and not include_dismissed:
            continue
        clips.setdefault(e.clip_id, s.get(Clip, e.clip_id))
        out.append(alert_dict(e, clips[e.clip_id]))
    return out


def _alert_rows(alerts: list[dict]) -> list[list]:
    return [
        [
            f"{str(a['risk_level']).upper()} ({a['risk_score']})",
            a["clip_name"],
            f"W{a['idx']}",
            f"{a['t_start']:.1f}s - {a['t_end']:.1f}s",
            ", ".join(a["categories"]) or "-",
            a["transaction_behavior"] or "",
            a["reasoning"] or "",
        ]
        for a in alerts
    ]


ALERT_HEADERS = ["Risk", "Clip", "Episode", "Time", "Categories", "Transaction", "Reasoning"]


# ------------------------------------------------------------------ commands


def cmd_extract_episodes(a) -> None:
    """Probe / normalise each video and run the stage-1 presence finder (no database, no tracking)."""
    from ..core.persons import presence_windows
    from ..core.registry import get_registry
    from ..media.probe import FrameSource, ingest
    from ..settings import get_config

    vids = videos(a.videos)
    if not vids:
        sys.exit("no videos")
    cfg = get_config()
    reg = get_registry(cfg)
    records, rows = [], []
    for i, v in enumerate(vids):
        wd = Path(a.out) / f"{i:03d}_{re.sub(r'[^A-Za-z0-9_.-]+', '_', v.stem)[:60]}"
        res = ingest(v, wd, cfg, proxy=False)
        if res.error:
            records.append({"video": str(v), "error": res.error.to_json()})
            rows.append([v.name, "-", "-", f"REJECTED: {res.error.code}", "-", "-"])
            continue
        rot = 0 if res.normalised else res.probe.rotation_deg
        extras: dict = {}
        with FrameSource(res.analysis_path, rot) as src:
            t = time.perf_counter()
            wins = presence_windows(
                src, reg, cfg, progress=lambda f, m: print(f"\r  {v.name}: {m}   ", end="", flush=True), extras=extras
            )
            el = time.perf_counter() - t
            dur = float(src.duration)
        print()
        pr = res.probe
        speed = dur / el if el > 0 else 0.0
        records.append(
            {
                "video": str(v),
                "sha256": pr.sha256,
                "duration_s": round(dur, 2),
                "codec": pr.video_codec,
                "resolution": f"{pr.width}x{pr.height}",
                "r_fps": pr.r_fps,
                "avg_fps": pr.avg_fps,
                "is_vfr": pr.is_vfr,
                "normalised": res.normalised,
                "decisions": res.decisions,
                "presence": cfg.coarse.get("presence", "motion"),
                "elapsed_s": round(el, 2),
                "x_realtime": round(speed, 1),
                "episodes": [
                    {"start_s": round(w0, 2), "end_s": round(w1, 2), "duration_s": round(w1 - w0, 2)} for w0, w1 in wins
                ],
                "tamper": extras.get("tamper", []),
                "static_ghosts": extras.get("ghosts", []),
                "stats": (extras.get("presence_stats") or [None])[0],
            }
        )
        if not wins:
            rows.append([v.name, f"{dur:.1f}", "(no people)", "-", len(extras.get("tamper", [])), f"{speed:.1f}x"])
        for k, (w0, w1) in enumerate(wins):
            rows.append(
                [
                    v.name,
                    f"{dur:.1f}",
                    f"W{k}",
                    f"{w0:.2f}s - {w1:.2f}s ({w1 - w0:.1f}s)",
                    len(extras.get("tamper", [])),
                    f"{speed:.1f}x",
                ]
            )
    table("People-present windows (stage 1)", ["Video", "Dur(s)", "Window", "Time", "Tamper", "Speed"], rows)
    if a.json_out:
        p = Path(a.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(records, indent=2), encoding="utf-8")
        print(f"\nsaved {p}")


def _copy_hashed(src: Path, dest: Path) -> tuple[str, int]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    size = 0
    with open(src, "rb") as fi, open(dest, "wb") as fo:
        while chunk := fi.read(1 << 20):
            h.update(chunk)
            size += len(chunk)
            fo.write(chunk)
    os.chmod(dest, stat.S_IREAD)  # originals are immutable after hashing (same as uploads)
    return h.hexdigest(), size


def register_clips(
    vids: list[Path], case_ref: str, title: str | None, kind: str, atm_code: str | None
) -> tuple[str, list[str]]:
    """Create (or reuse) the case, copy each video in as a clip and queue its ingest job."""
    from sqlmodel import select

    from .. import audit, paths
    from ..db.models import Atm, Case, Clip
    from ..db.session import write_session
    from ..queue import enqueue

    with write_session() as s:
        case = s.exec(select(Case).where(Case.ref_no == case_ref).order_by(Case.created_at.desc())).first()
        if case is None:
            case = Case(ref_no=case_ref, title=title or f"CLI index {case_ref}")
            s.add(case)
            s.flush()
            audit.append(
                s,
                "case_created",
                user_id=None,
                role="cli",
                object_type="case",
                object_id=case.id,
                details={"ref_no": case.ref_no, "title": case.title},
            )
        case_id = case.id
        atm_id = None
        if atm_code:
            atm = s.exec(select(Atm).where(Atm.atm_code == atm_code)).first()
            if atm is None:
                sys.exit(f"unknown ATM code {atm_code!r} (add it in the UI or config/atms first)")
            atm_id = atm.id
    clip_ids = []
    for v in vids:
        clip_id = str(uuid.uuid4())
        ext = v.suffix.lower() if EXT_RE.match(v.suffix) else ".bin"
        dest = paths.clip_dir(case_id, clip_id) / f"original{ext}"
        sha, size = _copy_hashed(v, dest)
        with write_session() as s:
            c = Clip(
                id=clip_id,
                case_id=case_id,
                atm_id=atm_id,
                kind=kind,
                orig_name=v.name[:255],
                orig_path=paths.rel(dest),
                orig_sha256=sha,
                size=size,
            )
            s.add(c)
            s.flush()
            j = enqueue(s, "ingest", {"clip_id": c.id}, case_id=case_id)
            audit.append(
                s,
                "clip_uploaded",
                user_id=None,
                role="cli",
                object_type="clip",
                object_id=c.id,
                details={
                    "orig_name": c.orig_name,
                    "sha256": sha,
                    "size": size,
                    "kind": kind,
                    "atm_id": atm_id,
                    "job_id": j.id,
                    "source": str(v),
                },
            )
        clip_ids.append(clip_id)
        print(f"registered {v.name} as clip {clip_id} ({size / 1e6:.1f} MB, sha256 {sha[:12]}...)")
    return case_id, clip_ids


def run_case_jobs(case_id: str) -> dict[str, int]:
    """Run every queued job of one case in this process until none is left (worker.Runner, same handlers)."""
    from ..db.models import Job
    from ..db.session import read_session
    from ..settings import get_config
    from ..vlm import stop_vlm
    from ..worker import Runner, claim

    runner = Runner(get_config())
    counts: dict[str, int] = {}
    try:
        while (job := claim(case_id)) is not None:
            t = time.perf_counter()
            print(f"[job {job.id}] {job.type} ...", flush=True)
            runner.run(job)
            with read_session() as s:
                j = s.get(Job, job.id)
                status, msg = j.status, j.message
            counts[status] = counts.get(status, 0) + 1
            print(
                f"[job {job.id}] {job.type} {status} in {time.perf_counter() - t:.1f}s"
                + (f": {msg}" if status != "done" else ""),
                flush=True,
            )
    finally:
        stop_vlm()
    return counts


def cmd_index(a) -> None:
    from ..db.session import init_db, read_session

    vids = videos(a.videos)
    if not vids:
        sys.exit("no videos")
    init_db()
    case_id, clip_ids = register_clips(vids, a.case, a.title, "gallery" if a.faces else "transaction", a.atm)
    counts = run_case_jobs(case_id)
    with read_session() as s:
        people = _people(s, None, clip_ids)
        eps = _episodes(s, None, clip_ids)
    flagged = sorted([e for e in eps if e["is_suspicious"]], key=lambda e: -e["risk_score"])
    table(f"Suspicious episodes ({len(flagged)}/{len(eps)})", ALERT_HEADERS, _alert_rows(flagged))
    from . import report

    p = report.write(
        _report_path(a, "index"),
        report.render("ATM CCTV: suspicion alerts and people (clothing / accessories)", people, eps),
    )
    print(f"\njobs: {counts} | people: {len(people)} | episodes: {len(eps)} | case: {a.case} ({case_id})")
    print(f"dashboard: {p}")
    if counts.get("failed"):
        sys.exit(1)


def cmd_search(a) -> None:
    from sqlmodel import select

    from ..api import schemas as S
    from ..api.routers.appearance import appearance_search
    from ..db.models import Clip, Episode, PersonProfile, Track
    from ..db.session import init_db, read_session

    init_db()
    with read_session() as s:
        cases = _case_ids(s, a.case)
    if cases and len(cases) > 1:
        sys.exit(f"--case {a.case!r} matches {len(cases)} cases; pass the case id instead")
    body = S.AppearanceSearchIn(
        query=a.query,
        case_id=cases[0] if cases else None,
        top_k=a.top_k,
        min_score=a.min_score,
        suspicious_only=a.suspicious_only,
    )
    res = appearance_search(body, u=_cli_user())
    hits = []
    with read_session() as s:
        for h in res.hits:
            p = s.exec(select(PersonProfile).where(PersonProfile.track_id == h.track_id)).first()
            tr, clip = s.get(Track, h.track_id), s.get(Clip, h.clip_id)
            if not (p and tr and clip):
                continue
            d = person_dict(p, tr, clip, s.exec(select(Episode).where(Episode.clip_id == clip.id)).all())
            d.update(score=h.score, parts={k: v for k, v in h.parts.items() if v is not None}, matched=h.matched)
            hits.append(d)
    rows = [
        [
            i,
            f"{d['score']:.3f}",
            f"{d['risk_level']}({d['risk_score']})" if (d["risk_score"] or 0) >= 38 else "-",
            d["clip_name"],
            f"{d['t_start']:.1f}s - {d['t_end']:.1f}s",
            f"#{d['track_no']}",
            d["summary"] or "",
        ]
        for i, d in enumerate(hits, 1)
    ]
    table(
        f"Search: {a.query!r} ({len(hits)} of {res.searched} people, {res.took_ms:.0f} ms)",
        ["#", "Score", "Risk", "Clip", "Time", "Person", "Summary"],
        rows,
    )
    print(f"parsed: {json.dumps(res.parsed)}")
    from . import report

    p = report.write(_report_path(a, "search"), report.render("ATM CCTV: appearance search", hits, None, a.query))
    print(f"report: {p}")


def cmd_list_suspicious(a) -> None:
    from ..db.session import init_db, read_session

    init_db()
    with read_session() as s:
        eps = _episodes(s, _case_ids(s, a.case), min_score=a.min_score, include_dismissed=a.include_dismissed)
    eps.sort(key=lambda e: (-e["risk_score"], e["clip_name"], e["t_start"]))
    table(f"Flagged episodes (score >= {a.min_score}: {len(eps)})", ALERT_HEADERS, _alert_rows(eps))
    from . import report

    p = report.write(_report_path(a, "suspicious"), report.render("ATM CCTV: suspicion alerts", [], eps))
    print(f"\ndashboard: {p}")


def cmd_list_episodes(a) -> None:
    from ..db.session import init_db, read_session

    init_db()
    with read_session() as s:
        eps = _episodes(s, _case_ids(s, a.case))
    eps.sort(key=lambda e: (e["clip_name"], e["t_start"]))
    rows = [
        [
            e["clip_name"],
            f"W{e['idx']}",
            f"{e['t_start']:.2f}s - {e['t_end']:.2f}s",
            f"{e['t_end'] - e['t_start']:.1f}",
            e["n_people"],
            e["telemetry"].get("max_simultaneous_people", "-"),
            e["status"],
            f"{e['risk_level']} ({e['risk_score']})",
        ]
        for e in eps
    ]
    table(f"Episodes ({len(eps)})", ["Clip", "Episode", "Time", "Dur(s)", "People", "MaxPpl", "Status", "Risk"], rows)


def cmd_list_tracks(a) -> None:
    from ..db.session import init_db, read_session

    init_db()
    with read_session() as s:
        people = _people(s, _case_ids(s, a.case))
    rows = [
        [
            d["clip_name"],
            f"#{d['track_no']}",
            f"{d['t_start']:.1f}s - {d['t_end']:.1f}s",
            d["visibility"] or "-",
            d["status"],
            d["kinematics"].get("crouch_ratio", "-"),
            d["summary"] or "",
        ]
        for d in people
    ]
    table(f"People ({len(people)})", ["Clip", "Person", "Time", "Visibility", "Status", "Crouch", "Summary"], rows)


def add_commands(sp) -> None:
    p = sp.add_parser("extract-episodes", help="stage-1 people-present windows for videos (no database)")
    p.add_argument("videos", nargs="+", help="video files or directories (searched recursively)")
    p.add_argument("--json-out", help="also write the windows, probe info and tamper events as JSON")
    p.add_argument("--out", default="data/cli_out/episodes", help="work dir for normalised copies")
    p.set_defaults(fn=cmd_extract_episodes)

    p = sp.add_parser("index", help="register videos in a case and run the whole pipeline in this process")
    p.add_argument("videos", nargs="+", help="video files or directories (searched recursively)")
    p.add_argument("--case", default="CLI-INDEX", help="case ref no. (created when missing)")
    p.add_argument("--title", help="title for a new case")
    p.add_argument("--atm", help="ATM code to link the clips to (camera type, ROIs, time zone)")
    p.add_argument("--faces", action="store_true", help="gallery clips: also index faces for face search")
    p.add_argument("--report", help="HTML dashboard path (default data/reports/index.html)")
    p.set_defaults(fn=cmd_index)

    p = sp.add_parser("search", help="search people by clothing, accessories and carried objects")
    p.add_argument("query")
    p.add_argument("--case", help="case ref no. or id (default: all cases)")
    p.add_argument("--top-k", type=int, default=15)
    p.add_argument("--min-score", type=float, default=0.30)
    p.add_argument("--suspicious-only", action="store_true")
    p.add_argument("--report", help="HTML report path (default data/reports/search.html)")
    p.set_defaults(fn=cmd_search)

    p = sp.add_parser("list-suspicious", help="flagged episodes and an HTML alert dashboard")
    p.add_argument("--case", help="case ref no. or id (default: all cases)")
    p.add_argument("--min-score", type=int, default=38)
    p.add_argument("--include-dismissed", action="store_true")
    p.add_argument("--report", help="HTML dashboard path (default data/reports/suspicious.html)")
    p.set_defaults(fn=cmd_list_suspicious)

    p = sp.add_parser("list-episodes", help="people-present episodes stored in the database")
    p.add_argument("--case", help="case ref no. or id (default: all cases)")
    p.set_defaults(fn=cmd_list_episodes)

    p = sp.add_parser("list-tracks", help="described people stored in the database")
    p.add_argument("--case", help="case ref no. or id (default: all cases)")
    p.set_defaults(fn=cmd_list_tracks)


__all__ = ["add_commands", "videos"]
