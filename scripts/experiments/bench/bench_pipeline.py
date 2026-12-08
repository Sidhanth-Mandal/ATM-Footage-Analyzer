"""Run the real job graph (worker handlers) on clips in an isolated sandbox and report per-stage timings.

Usage: python scripts/experiments/bench/bench_pipeline.py [--kind gallery|transaction] <video> [<video> ...]

Sandbox: data_bench/ (own SQLite DB, case files) and its own Milvus Lite server on port 19540, so the real
data/ is never touched.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SANDBOX = ROOT / "data_bench"
SANDBOX.mkdir(exist_ok=True)
cfg_path = SANDBOX / "bench.yaml"
cfg_path.write_text(
    f"app:\n  data_dir: {SANDBOX.as_posix()}\nvectors:\n  uri: http://127.0.0.1:19540\n", encoding="utf-8"
)
os.environ["ATMCCTV_CONFIG"] = str(cfg_path)
os.environ.pop("ATMCCTV_DB", None)
os.environ.pop("ATMCCTV_MILVUS_URI", None)
sys.path.insert(0, str(ROOT / "src"))

from sqlmodel import select  # noqa: E402

from atmcctv import (
    paths,  # noqa: E402
    worker,  # noqa: E402
)
from atmcctv.db.models import Case, Clip, Episode, Job, PersonProfile  # noqa: E402
from atmcctv.db.session import init_db, read_session, write_session  # noqa: E402
from atmcctv.queue import enqueue  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("videos", nargs="*")
ap.add_argument("--kind", default="gallery")
ap.add_argument("--no-warmup", action="store_true")
ap.add_argument("--redescribe", metavar="CASE_ID", help="re-run only the describe job (force) on an existing case")
a = ap.parse_args()

init_db()
if a.redescribe:
    with write_session() as s:
        clip_ids = [(c.id, c.orig_name) for c in s.exec(select(Clip).where(Clip.case_id == a.redescribe)).all()]
        for cid, _ in clip_ids:
            enqueue(s, "describe", {"clip_id": cid, "force": True}, case_id=a.redescribe)
        case_id = a.redescribe
with write_session() as s:
    if a.redescribe:
        a.videos = []
    if not a.redescribe:
        case = Case(ref_no=f"BENCH-{int(time.time())}", title="pipeline benchmark")
        s.add(case)
        s.flush()
        clip_ids, case_id = [], case.id
    for v in a.videos:
        c = Clip(case_id=case.id, kind=a.kind, orig_name=Path(v).name, orig_path="", orig_sha256="", size=0)
        s.add(c)
        s.flush()
        d = paths.clip_dir(case.id, c.id)
        d.mkdir(parents=True, exist_ok=True)
        dest = d / f"original{Path(v).suffix.lower()}"
        shutil.copyfile(v, dest)
        c.orig_path, c.size = paths.rel(dest), dest.stat().st_size
        c.orig_sha256 = hashlib.sha256(dest.read_bytes()).hexdigest()
        enqueue(s, "ingest", {"clip_id": c.id}, case_id=case.id)
        clip_ids.append((c.id, c.orig_name))
t0 = time.perf_counter()
worker.main(["--once"] + (["--no-warmup"] if a.no_warmup else []))
wall = time.perf_counter() - t0
with read_session() as s:
    jobs = s.exec(select(Job).where(Job.case_id == case_id).order_by(Job.id)).all()
    per: dict[str, float] = {}
    for j in jobs:
        el = (j.result_json or {}).get("elapsed_s", 0.0)
        per[j.type] = per.get(j.type, 0.0) + float(el or 0)
        if j.status != "done":
            print(f"  job {j.id} {j.type} {j.status}: {j.message}")
    dur = 0.0
    for cid, name in clip_ids:
        c = s.get(Clip, cid)
        d = float((c.probe_json or {}).get("analysis_duration") or 0)
        dur += d
        profs = s.exec(select(PersonProfile).where(PersonProfile.clip_id == cid)).all()
        eps = s.exec(select(Episode).where(Episode.clip_id == cid).order_by(Episode.idx)).all()
        print(
            f"\n{name} ({d:.0f}s, status {c.status}): {len(profs)} people, {len(eps)} episodes, "
            f"tamper={len((c.tracks_meta_json or {}).get('tamper') or [])}"
        )
        for p in profs[:8]:
            print(
                f"   person {p.track_id}: [{p.status}] {p.summary} | {p.attrs_json.get('accessories')} "
                f"{p.attrs_json.get('carried_objects')} flags={p.flags_json}"
            )
        for e in eps:
            print(
                f"   episode {e.idx} {e.t_start:.0f}-{e.t_end:.0f}s: {e.risk_level.upper()} ({e.risk_score}) "
                f"{e.categories_json} | {e.reasoning[:160] if e.reasoning else ''}"
            )
print(f"\ncase {case_id}: {dur:.0f}s of video in {wall:.1f}s wall ({dur / max(wall, 1e-6):.1f}x real time)")
print("per stage (s):", {k: round(v, 1) for k, v in per.items()})
