"""Break down stage-2 coarse cost: decode (PyAV vs FFmpeg pipe), pose+track, SCRFD."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from atmcctv.core.persons import _tracker_yaml  # noqa: E402
from atmcctv.core.registry import ModelRegistry  # noqa: E402
from atmcctv.media.decode import iter_frames  # noqa: E402
from atmcctv.media.probe import FrameSource  # noqa: E402
from atmcctv.settings import load_config  # noqa: E402

v = sys.argv[1]
span = float(sys.argv[2]) if len(sys.argv) > 2 else 120.0
cfg = load_config()
reg = ModelRegistry(cfg)
reg.warmup()
with FrameSource(v) as src:
    t = time.perf_counter()
    frames = [f for _, _, f in src.iter_sampled(5, 0, span)]
    t_pyav = time.perf_counter() - t
    W, H = src.width, src.height
t = time.perf_counter()
ff = [f for _, f in iter_frames(v, (W, H), 5, t0=0, t1=span)]
t_ff = time.perf_counter() - t
print(f"{W}x{H} {len(frames)} frames: pyav={t_pyav:.1f}s ffmpeg-pipe={t_ff:.1f}s ({len(ff)} frames)")
m = reg.person_pose()
tr = _tracker_yaml(cfg)
t = time.perf_counter()
for i, f in enumerate(frames):
    m.track(
        f,
        persist=i > 0,
        tracker=tr,
        classes=[0],
        conf=0.3,
        quantize=reg.precision,
        verbose=False,
        imgsz=640,
        device=reg.device,
    )
t_track = time.perf_counter() - t
t = time.perf_counter()
for i in range(0, len(frames), 16):
    m.predict(
        frames[i : i + 16], classes=[0], conf=0.3, quantize=reg.precision, verbose=False, imgsz=640, device=reg.device
    )
t_pred = time.perf_counter() - t
fd = reg.face_det()
t = time.perf_counter()
for f in frames:
    fd.detect(f)
t_face = time.perf_counter() - t
n = len(frames)
print(
    f"track b1={t_track:.1f}s ({n / t_track:.0f} fps)  predict b16={t_pred:.1f}s ({n / t_pred:.0f} fps)  "
    f"scrfd={t_face:.1f}s ({n / t_face:.0f} fps)"
)
