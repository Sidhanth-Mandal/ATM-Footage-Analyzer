"""Run the face reconstruction pipeline on still images (treated as views of one person).

    python scripts/experiments/recon_stills.py scripts/experiments/bad_faces [--out data/tmp/recon_stills] [--each]

Each image becomes one 'frame' of a synthetic face track, so stage 1 (keyframes), stage 3 (3D fusion),
stage 4 (restoration) and stage 5 (identity audit, labels, contact sheet) run unchanged.
With --each every image is reconstructed on its own (stage 1 needs >= 2 views, so a single image is
duplicated at a different pts; expect weak geometry).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from atmcctv.core.registry import ModelRegistry  # noqa: E402
from atmcctv.core.types import PersonTrack, TrackSample  # noqa: E402
from atmcctv.recon import pipeline  # noqa: E402
from atmcctv.recon.keyframes import extract  # noqa: E402
from atmcctv.settings import load_config  # noqa: E402

CANVAS = 640
FACE_H = 480


class StillSource:
    fps = 1.0

    def __init__(self, frames: list[np.ndarray]):
        self.frames = frames

    def iter_all(self, t0=0.0, t1=None, step=1):
        for i, f in enumerate(self.frames):
            if i >= t0 - 1e-6 and (t1 is None or i <= t1 + 1e-6) and i % step == 0:
                yield float(i), i, f.copy()

    def get(self, pts):
        i = int(round(pts))
        return self.frames[i].copy() if 0 <= i < len(self.frames) else None


def to_canvas(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    s = FACE_H / h
    nw, nh = min(CANVAS, int(round(w * s))), FACE_H
    big = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_CUBIC)
    top, left = (CANVAS - nh) // 2, (CANVAS - nw) // 2
    can = cv2.copyMakeBorder(big, top, CANVAS - nh - top, left, CANVAS - nw - left, cv2.BORDER_REPLICATE)
    box = np.array([left, top, left + nw, top + nh], np.float32)
    return can, box


def build(paths_: list[Path]):
    frames, samples = [], []
    for i, p in enumerate(paths_):
        img = cv2.imread(str(p))
        can, box = to_canvas(img)
        frames.append(can)
        samples.append(
            TrackSample(
                pts=float(i),
                bbox=box,
                kpts=np.zeros((17, 3), np.float32),
                conf=1.0,
                touches_top=False,
                face_bbox=box,
                face_iod=0.0,
            )
        )
    return StillSource(frames), PersonTrack(track_id=1, source="face", samples=samples)


def run(paths_: list[Path], wd: Path, cfg, reg, name: str) -> dict:
    wd.mkdir(parents=True, exist_ok=True)
    src, tr = build(paths_)

    def prog(f, m):
        print(f"[{f:5.2f}] {m}", flush=True)

    extract(src, tr, reg, cfg, wd, prog)
    reg.release_all()
    pipeline.run_geom(cfg, wd, prog)
    reg.release_all()
    pipeline.run_restore(cfg, wd, prog)
    return pipeline.finalize(cfg, reg, wd, {"track_no": 1, "clip": name}, prog)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", default="data/tmp/recon_stills")
    ap.add_argument("--each", action="store_true")
    ap.add_argument(
        "--min-det-conf",
        type=float,
        default=0.5,
        help="keyframe detector-confidence floor (pipeline default 0.5); lower it for very poor stills",
    )
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    if a.min_det_conf != 0.5:
        from atmcctv.recon import keyframes as K

        orig = K._usable

        def relaxed(sf, min_iod):
            sf.obs.det_conf = max(sf.obs.det_conf, 0.5) if sf.obs.det_conf >= a.min_det_conf else sf.obs.det_conf
            return orig(sf, min_iod)

        K._usable = relaxed
    imgs = sorted(p for p in Path(a.folder).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    cfg = load_config()
    reg = ModelRegistry(cfg)
    out = Path(a.out)
    if a.each:
        for p in imgs:
            try:
                run([p, p], out / p.stem.replace(" ", "_"), cfg, reg, p.name)
            except Exception as e:  # keep going; report per image
                print(f"FAILED {p.name}: {type(e).__name__}: {e}")
    else:
        run(imgs, out / "combined", cfg, reg, "bad faces (combined)")


if __name__ == "__main__":
    main()
