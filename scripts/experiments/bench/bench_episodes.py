"""Benchmark the stage-1 presence finders on real clips: `coarse.presence: motion` (default) vs `scan`.

Usage: python scripts/experiments/bench/bench_episodes.py <video> [<video> ...]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from atmcctv.core.persons import presence_windows  # noqa: E402
from atmcctv.core.registry import ModelRegistry  # noqa: E402
from atmcctv.media.probe import FrameSource  # noqa: E402
from atmcctv.settings import load_config  # noqa: E402


def overlap(a: list, b: list) -> float:
    return sum(max(0.0, min(x1, y1) - max(x0, y0)) for x0, x1 in a for y0, y1 in b)


def run(src, reg, backend: str) -> tuple[list, float, dict]:
    cfg = load_config(overrides={"coarse": {"presence": backend}})
    extras: dict = {}
    t = time.perf_counter()
    wins = presence_windows(src, reg, cfg, extras=extras)
    return wins, time.perf_counter() - t, extras


def main(videos: list[str]) -> None:
    cfg = load_config()
    reg = ModelRegistry(cfg)
    import numpy as np

    reg.person_pose().predict(np.zeros((480, 640, 3), np.uint8), verbose=False, device=reg.device)  # warm-up
    for v in videos:
        p = Path(v)
        with FrameSource(p) as src:
            dur = src.duration
            mo, t_mo, ex_mo = run(src, reg, "motion")
            sc, t_sc, ex_sc = run(src, reg, "scan")
        cov_m = sum(b - a for a, b in mo)
        cov_s = sum(b - a for a, b in sc)
        ov = overlap(mo, sc)
        stats = (ex_mo.get("presence_stats") or [{}])[0]
        print(f"\n== {p.name}  dur={dur:.0f}s")
        print(
            f"  motion: {t_mo:6.1f}s ({dur / max(t_mo, 1e-6):5.1f}x RT)  {len(mo)} windows, {cov_m:.0f}s covered, "
            f"detector on {stats.get('detected_frames')}/{stats.get('frames')} frames, "
            f"tamper={len(ex_mo.get('tamper', []))}"
        )
        print(
            f"  scan  : {t_sc:6.1f}s ({dur / max(t_sc, 1e-6):5.1f}x RT)  {len(sc)} windows, {cov_s:.0f}s covered, "
            f"tamper={len(ex_sc.get('tamper', []))}"
        )
        print(f"  overlap {ov:.0f}s | motion-only {cov_m - ov:.0f}s | scan-only {cov_s - ov:.0f}s")
        print(f"  motion: {[(round(a, 1), round(b, 1)) for a, b in mo]}")
        print(f"  scan  : {[(round(a, 1), round(b, 1)) for a, b in sc]}")


if __name__ == "__main__":
    main(sys.argv[1:])
