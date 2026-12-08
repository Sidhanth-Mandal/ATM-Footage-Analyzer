"""Extract metadata for all raw_videos and run the full gallery pipeline one video at a time (shortest first).

Every clip runs `ingest -> timemap -> coarse -> (describe + index)` through the running GPU worker so that
each video's clothing/accessories (Milvus `appearance`), episode alerts, and face embeddings (Milvus `faces` +
`templates`) are stored and immediately searchable before moving on to the next video.

Usage:
  .venv\\Scripts\\python.exe scripts\\experiments\\process_raw_videos.py
  .venv\\Scripts\\python.exe scripts\\experiments\\process_raw_videos.py --metadata-only
  .venv\\Scripts\\python.exe scripts\\experiments\\process_raw_videos.py --limit 10
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sqlmodel import select  # noqa: E402

from atmcctv import paths  # noqa: E402
from atmcctv.core.index import AppearanceIndex, FaceIndex  # noqa: E402
from atmcctv.db.models import Case, CaseMember, Clip, Episode, FaceRow, Job, PersonProfile, Template, User  # noqa: E402
from atmcctv.db.session import init_db, read_session, write_session  # noqa: E402
from atmcctv.media.probe import _fraction, ffprobe_json  # noqa: E402
from atmcctv.queue import enqueue  # noqa: E402
from atmcctv.settings import data_dir  # noqa: E402

DEFAULT_RAW_DIR = ROOT / "PS04_demo_data" / "raw_videos"
SKIP_EXTS = {".zip", ".txt", ".pdf", ".json", ".csv", ".md", ".log"}
CASE_REF = "RAW-CORPUS-01"
CASE_TITLE = "Raw Videos Corpus (All Clips)"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def extract_metadata(raw_dir: Path, out_dir: Path) -> list[dict]:
    files = sorted(p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() not in SKIP_EXTS)
    rows: list[dict] = []
    for p in files:
        info = ffprobe_json(p, timeout=20)
        fmt = (info or {}).get("format", {})
        vs = next((s for s in (info or {}).get("streams", []) if s.get("codec_type") == "video"), None)
        dur = _fraction(vs.get("duration")) if vs else 0.0
        if not dur:
            dur = _fraction(fmt.get("duration"))
        ct = (fmt.get("tags") or {}).get("creation_time") or (
            (vs.get("tags") or {}).get("creation_time") if vs else None
        )
        rows.append(
            {
                "rel_path": str(p.relative_to(raw_dir)),
                "abs_path": str(p),
                "filename": p.name,
                "ext": p.suffix.lower(),
                "size_bytes": p.stat().st_size,
                "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                "sha256": sha256_file(p),
                "duration_s": round(float(dur or 0.0), 3),
                "format_name": fmt.get("format_name"),
                "video_codec": vs.get("codec_name") if vs else None,
                "profile": vs.get("profile") if vs else None,
                "width": int(vs.get("width") or 0) if vs else 0,
                "height": int(vs.get("height") or 0) if vs else 0,
                "r_fps": round(_fraction(vs.get("r_frame_rate")), 3) if vs else 0.0,
                "avg_fps": round(_fraction(vs.get("avg_frame_rate")), 3) if vs else 0.0,
                "nb_frames": int(vs["nb_frames"]) if vs and str(vs.get("nb_frames", "")).isdigit() else None,
                "has_audio": any(s.get("codec_type") == "audio" for s in (info or {}).get("streams", [])),
                "creation_time": ct,
                "has_video": vs is not None,
            }
        )
    rows.sort(key=lambda r: (not r["has_video"], r["duration_s"] <= 0, r["duration_s"], r["size_bytes"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "raw_videos_metadata.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if rows:
        with open(out_dir / "raw_videos_metadata.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return rows


def ensure_corpus_case() -> tuple[str, int | None]:
    with write_session() as s:
        admin = s.exec(select(User).where(User.role == "admin").order_by(User.id)).first()
        uid = admin.id if admin else None
        case = s.exec(select(Case).where(Case.ref_no == CASE_REF)).first()
        if not case:
            case = Case(ref_no=CASE_REF, title=CASE_TITLE, created_by=uid)
            s.add(case)
            s.flush()
        existing_members = {m.user_id for m in s.exec(select(CaseMember).where(CaseMember.case_id == case.id)).all()}
        for u in s.exec(select(User)).all():
            if u.id not in existing_members:
                s.add(CaseMember(case_id=case.id, user_id=u.id))
        return case.id, uid


def clip_jobs_pending(case_id: str, clip_id: str) -> list[Job]:
    with read_session() as s:
        jobs = s.exec(select(Job).where(Job.case_id == case_id, Job.status.in_(["queued", "running"]))).all()
        return [j for j in jobs if (j.payload_json or {}).get("clip_id") == clip_id]


def wait_for_clip(case_id: str, clip_id: str, poll_s: float = 2.0) -> tuple[str, list[dict]]:
    while True:
        pending = clip_jobs_pending(case_id, clip_id)
        if not pending:
            with read_session() as s:
                c = s.get(Clip, clip_id)
                jobs = [
                    j
                    for j in s.exec(select(Job).where(Job.case_id == case_id).order_by(Job.id)).all()
                    if (j.payload_json or {}).get("clip_id") == clip_id
                ]
                summary = [
                    {
                        "id": j.id,
                        "type": j.type,
                        "status": j.status,
                        "elapsed_s": (j.result_json or {}).get("elapsed_s"),
                        "message": j.message,
                    }
                    for j in jobs
                ]
                return (c.status if c else "missing"), summary
        time.sleep(poll_s)


def milvus_counts() -> dict[str, int]:
    fi = FaceIndex()
    ai = AppearanceIndex()
    return {"faces": fi.faces.ntotal, "templates": fi.templates.ntotal, "appearance": ai.ntotal}


def clip_stats(clip_id: str) -> dict[str, int]:
    with read_session() as s:
        return {
            "profiles": len(s.exec(select(PersonProfile).where(PersonProfile.clip_id == clip_id)).all()),
            "described": len(
                s.exec(
                    select(PersonProfile).where(PersonProfile.clip_id == clip_id, PersonProfile.status == "described")
                ).all()
            ),
            "episodes": len(s.exec(select(Episode).where(Episode.clip_id == clip_id)).all()),
            "faces": len(s.exec(select(FaceRow).where(FaceRow.clip_id == clip_id)).all()),
            "templates": len(s.exec(select(Template)).all()),
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    ap.add_argument("--metadata-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="Process at most N new clips (0 = all)")
    ap.add_argument("--retry-failed", action="store_true")
    args = ap.parse_args()

    init_db()
    ddir = data_dir()
    rows = extract_metadata(args.raw_dir, ddir)
    print(f"Extracted metadata for {len(rows)} files -> {ddir / 'raw_videos_metadata.json'}", flush=True)
    if args.metadata_only:
        return

    case_id, uid = ensure_corpus_case()
    seen_sha: set[str] = set()
    unique_rows = []
    for r in rows:
        if not r["has_video"]:
            continue
        if r["sha256"] in seen_sha:
            print(f"[skip-dup] {r['rel_path']} (duplicate sha256)", flush=True)
            continue
        seen_sha.add(r["sha256"])
        unique_rows.append(r)

    print(f"Case {CASE_REF} ({case_id}): {len(unique_rows)} unique video(s) queued shortest-first", flush=True)
    prog_log = ddir / "raw_pipeline_progress.jsonl"
    processed = 0

    for idx, r in enumerate(unique_rows, 1):
        with read_session() as s:
            existing = s.exec(select(Clip).where(Clip.case_id == case_id, Clip.orig_sha256 == r["sha256"])).first()
            if existing:
                pending = clip_jobs_pending(case_id, existing.id)
                if pending:
                    print(
                        f"[{idx}/{len(unique_rows)}] waiting for in-progress clip {existing.orig_name} ({existing.id})",
                        flush=True,
                    )
                    st, jobs = wait_for_clip(case_id, existing.id)
                    print(
                        f"  done: status={st} jobs={[(j['type'], j['status'], j['elapsed_s']) for j in jobs]} "
                        f"milvus={milvus_counts()}",
                        flush=True,
                    )
                    continue
                if existing.status == "indexed":
                    print(f"[{idx}/{len(unique_rows)}] [already indexed] {r['rel_path']}", flush=True)
                    continue
                if existing.status == "failed" and not args.retry_failed:
                    print(
                        f"[{idx}/{len(unique_rows)}] [skip failed] {r['rel_path']} ({existing.error_json})", flush=True
                    )
                    continue

        if args.limit and processed >= args.limit:
            print(f"Reached --limit {args.limit}; stopping.", flush=True)
            break

        src = Path(r["abs_path"])
        t0 = time.perf_counter()
        with write_session() as s:
            existing = s.exec(select(Clip).where(Clip.case_id == case_id, Clip.orig_sha256 == r["sha256"])).first()
            if existing and existing.status == "failed" and args.retry_failed:
                clip_id = existing.id
                existing.status = "uploaded"
                existing.error_json = None
                enqueue(s, "ingest", {"clip_id": clip_id}, case_id=case_id, user_id=uid)
            else:
                c = Clip(
                    case_id=case_id,
                    kind="gallery",
                    orig_name=r["filename"],
                    orig_path="",
                    orig_sha256=r["sha256"],
                    size=r["size_bytes"],
                    status="uploaded",
                )
                s.add(c)
                s.flush()
                clip_id = c.id
                dest = paths.clip_dir(case_id, clip_id) / f"original{src.suffix.lower()}"
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dest)
                c.orig_path = paths.rel(dest)
                enqueue(s, "ingest", {"clip_id": clip_id}, case_id=case_id, user_id=uid)

        print(
            f"[{idx}/{len(unique_rows)}] started {r['rel_path']} ({r['duration_s']}s, {r['size_mb']} MB) "
            f"clip={clip_id}",
            flush=True,
        )
        status, jobs = wait_for_clip(case_id, clip_id)
        wall = round(time.perf_counter() - t0, 1)
        stats = clip_stats(clip_id)
        mv = milvus_counts()
        rec = {
            "index": idx,
            "total": len(unique_rows),
            "clip_id": clip_id,
            "rel_path": r["rel_path"],
            "duration_s": r["duration_s"],
            "status": status,
            "wall_s": wall,
            "stats": stats,
            "milvus": mv,
            "jobs": jobs,
        }
        with open(prog_log, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"  -> {status} in {wall}s | people={stats['described']}/{stats['profiles']} "
            f"episodes={stats['episodes']} faces={stats['faces']} | milvus={mv}",
            flush=True,
        )
        processed += 1


if __name__ == "__main__":
    main()
