"""Developer harness: run reconstruction stages for one DB track without the worker/job queue.

    python scripts/recon_dev.py <track_id> [--stage 1|3|4|5|all] [--out data/tmp/recon_dev/<track_id>]
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sqlmodel import select  # noqa: E402

from atmcctv import paths  # noqa: E402
from atmcctv.core.registry import ModelRegistry  # noqa: E402
from atmcctv.db.models import Clip, Track  # noqa: E402
from atmcctv.db.session import read_session  # noqa: E402
from atmcctv.jobs import _clip_src, _track_objs  # noqa: E402
from atmcctv.recon import pipeline  # noqa: E402
from atmcctv.settings import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("track_id", type=int)
    ap.add_argument("--stage", default="all")
    ap.add_argument("--out")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    cfg = load_config()
    with read_session() as s:
        tr = s.get(Track, a.track_id)
        clip = s.get(Clip, tr.clip_id)
    wd = Path(a.out) if a.out else paths.tmp_dir() / "recon_dev" / str(a.track_id)
    reg = ModelRegistry(cfg)

    def prog(f, m):
        print(f"[{f:5.2f}] {m}", flush=True)

    stages = ["1", "3", "4", "5"] if a.stage == "all" else a.stage.split(",")
    if "1" in stages:
        tracks, _ = _track_objs(clip)
        pt = next(t for t in tracks if t.track_id == tr.track_no)
        from atmcctv.recon.keyframes import extract
        with _clip_src(clip) as src:
            extract(src, pt, reg, cfg, wd, prog)
    if "3" in stages:
        reg.release_all()
        pipeline.run_geom(cfg, wd, prog)
    if "4" in stages:
        reg.release_all()
        pipeline.run_restore(cfg, wd, prog)
    if "5" in stages:
        print(pipeline.finalize(cfg, reg, wd, {"track_no": tr.track_no, "clip": clip.orig_name}, prog))


if __name__ == "__main__":
    main()
