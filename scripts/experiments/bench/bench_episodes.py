"""Benchmark person-present window extraction: current presence_windows vs teammate extract_people_episodes.

Usage: python scripts/experiments/bench/bench_episodes.py <video> [<video> ...]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "teammate-pipeline" / "src"))

from atmcctv.core.persons import presence_windows  # noqa: E402
from atmcctv.core.registry import ModelRegistry  # noqa: E402
from atmcctv.media.probe import FrameSource  # noqa: E402
from atmcctv.settings import load_config  # noqa: E402


def overlap(a: list, b: list) -> float:
    return sum(max(0.0, min(x1, y1) - max(x0, y0)) for x0, x1 in a for y0, y1 in b)


def main(videos: list[str]) -> None:
    cfg = load_config()
    reg = ModelRegistry(cfg)
    from atm_forensics.config import PipelineConfig
    from atm_forensics.episodes import PersonDetector, extract_people_episodes
    from atm_forensics.ingest import probe_video

    det = PersonDetector(backend="yolo26_pose", conf_thresh=0.42, device="cuda")
    # warm both models
    import numpy as np

    reg.person_pose().predict(np.zeros((480, 640, 3), np.uint8), verbose=False, device=reg.device)
    det.detect_persons(np.zeros((480, 640, 3), np.uint8))
    for v in videos:
        p = Path(v)
        with FrameSource(p) as src:
            dur = src.duration
            t = time.perf_counter()
            cur = presence_windows(src, reg, cfg)
            t_cur = time.perf_counter() - t
        probe = probe_video(p, run_clock_ocr=False)
        t = time.perf_counter()
        res = extract_people_episodes(probe, PipelineConfig(), det)
        t_tm = time.perf_counter() - t
        tm = [(e.start_sec, e.end_sec) for e in res.episodes]
        cov_c = sum(b - a for a, b in cur)
        cov_t = sum(b - a for a, b in tm)
        ov = overlap(cur, tm)
        print(f"\n== {p.name}  dur={dur:.0f}s")
        print(
            f"  current : {t_cur:6.1f}s ({dur / max(t_cur, 1e-6):5.1f}x RT)  {len(cur)} windows, {cov_c:.0f}s covered"
        )
        print(
            f"  teammate: {t_tm:6.1f}s ({dur / max(t_tm, 1e-6):5.1f}x RT)  {len(tm)} episodes, {cov_t:.0f}s covered, "
            f"tamper={len(res.tamper_events)}"
        )
        print(f"  overlap {ov:.0f}s | cur-only {cov_c - ov:.0f}s | tm-only {cov_t - ov:.0f}s")
        print(f"  cur: {[(round(a, 1), round(b, 1)) for a, b in cur]}")
        print(f"  tm : {[(round(a, 1), round(b, 1)) for a, b in tm]}")


if __name__ == "__main__":
    main(sys.argv[1:])
