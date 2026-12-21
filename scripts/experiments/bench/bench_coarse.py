"""Time the coarse pass (presence scan + tracked pose pass) on clips.

Usage: python scripts/experiments/bench/bench_coarse.py [--cam fascia|lobby] <video> [...]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from atmcctv.core.persons import coarse_pass  # noqa: E402
from atmcctv.core.registry import ModelRegistry  # noqa: E402
from atmcctv.media.probe import FrameSource  # noqa: E402
from atmcctv.settings import load_config  # noqa: E402


def main(argv: list[str]) -> None:
    cam = "fascia"
    if argv and argv[0] == "--cam":
        cam, argv = argv[1], argv[2:]
    cfg = load_config()
    reg = ModelRegistry(cfg)
    reg.warmup()
    for v in argv:
        with FrameSource(v) as src:
            dur = src.duration
            marks = {}
            t0 = time.perf_counter()

            def prog(f, m):
                if "coarse pass" in m and "stage2" not in marks:
                    marks["stage2"] = time.perf_counter()

            cap: dict = {}
            tracks, meta = coarse_pass(src, reg, cfg, cam, prog, capture=cap)
            el = time.perf_counter() - t0
        s1 = marks.get("stage2", time.perf_counter()) - t0
        cov = sum(b - a for a, b in meta["windows"])
        extra = {
            "crops": sum(len(v) for v in cap.get("body", {}).values()),
            "scenes": sum(len(v) for v in cap.get("scenes", {}).values()),
            "tamper": len(meta.get("tamper", [])),
            "ghosts": len(meta.get("static_ghosts", [])),
            "ghost_tracks": meta.get("ghost_tracks_dropped"),
            "face_samples": sum(1 for t in tracks for s in t.samples if s.face_bbox is not None),
            "face_tracks": sum(1 for t in tracks if t.source == "face"),
        }
        print(
            f"{Path(v).name[:50]:50s} dur={dur:5.0f}s total={el:6.1f}s ({dur / el:5.1f}x RT) "
            f"scan={s1:5.1f}s track={el - s1:5.1f}s over {cov:.0f}s -> {len(tracks)} tracks {extra}"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
