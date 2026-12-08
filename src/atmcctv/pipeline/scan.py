"""Pass 1: person + pose detection over a whole clip at a low, fixed rate.

The result (`Scan`) is the presence timeline every later stage starts from: visits, the terminal
zone estimate, transaction-event detection and tracking all read it instead of re-decoding.

Storage: `scan.npz` with flat arrays (one row per detection) plus per-frame times.
Coordinates are normalised to [0, 1] of the frame so they do not depend on the scan resolution.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from ..media.decode import iter_frames

# COCO-17 keypoint indices
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP = 11, 12


@dataclass
class Scan:
    fps: float
    size: tuple[int, int]  # (w, h) of the scanned frames
    src_size: tuple[int, int]  # (w, h) of the source video
    t: np.ndarray  # (F,) frame times, s
    det_frame: np.ndarray  # (N,) frame index of each detection
    boxes: np.ndarray  # (N, 4) xyxy normalised
    conf: np.ndarray  # (N,)
    kpts: np.ndarray  # (N, 17, 3) x, y normalised + confidence
    luma: np.ndarray  # (F,) mean frame luma 0..1 (cheap scene signal)

    def frame_dets(self, i: int) -> np.ndarray:
        return np.nonzero(self.det_frame == i)[0]

    @property
    def count(self) -> np.ndarray:
        """People per frame."""
        return np.bincount(self.det_frame, minlength=len(self.t))

    def save(self, path: Path) -> None:
        np.savez_compressed(
            path,
            t=self.t,
            det_frame=self.det_frame,
            boxes=self.boxes,
            conf=self.conf,
            kpts=self.kpts,
            luma=self.luma,
            meta=json.dumps({"fps": self.fps, "size": self.size, "src_size": self.src_size}),
        )

    @staticmethod
    def load(path: Path) -> "Scan":
        d = np.load(path)
        m = json.loads(str(d["meta"]))
        return Scan(
            m["fps"],
            tuple(m["size"]),
            tuple(m["src_size"]),
            d["t"],
            d["det_frame"],
            d["boxes"],
            d["conf"],
            d["kpts"],
            d["luma"],
        )


def run_scan(
    path: str | Path,
    src_size: tuple[int, int],
    model,
    fps: float = 2.0,
    width: int = 960,
    conf: float = 0.25,
    imgsz: int = 640,
    batch: int = 16,
    input_args: tuple[str, ...] = (),
    progress: Callable[[float], None] | None = None,
    duration: float | None = None,
) -> Scan:
    """Detect people + 17 keypoints at `fps`. `model` is an Ultralytics pose model."""
    ts: list[float] = []
    luma: list[float] = []
    det_frame, boxes, confs, kpts = [], [], [], []
    buf: list[np.ndarray] = []
    size = None

    def flush():
        if not buf:
            return
        res = model.predict(buf, imgsz=imgsz, quantize=16, device=0, verbose=False, classes=[0], conf=conf)
        base = len(ts) - len(buf)
        h, w = buf[0].shape[:2]
        for k, r in enumerate(res):
            if r.boxes is None or not len(r.boxes):
                continue
            b = r.boxes.xyxy.cpu().numpy() / [w, h, w, h]
            kp = r.keypoints.data.cpu().numpy() if r.keypoints is not None else np.zeros((len(b), 17, 3))
            kp[..., 0] /= w
            kp[..., 1] /= h
            det_frame.extend([base + k] * len(b))
            boxes.append(b.astype(np.float32))
            confs.append(r.boxes.conf.cpu().numpy().astype(np.float32))
            kpts.append(kp.astype(np.float32))
        buf.clear()

    for t, frame in iter_frames(path, src_size, fps=fps, width=width, input_args=input_args):
        size = (frame.shape[1], frame.shape[0])
        ts.append(t)
        luma.append(float(frame[::8, ::8].mean()) / 255.0)
        buf.append(frame)
        if len(buf) == batch:
            flush()
            if progress and duration:
                progress(min(0.999, t / duration))
    flush()
    return Scan(
        fps=fps,
        size=size or (0, 0),
        src_size=tuple(src_size),
        t=np.asarray(ts, np.float64),
        det_frame=np.asarray(det_frame, np.int32),
        boxes=np.concatenate(boxes) if boxes else np.zeros((0, 4), np.float32),
        conf=np.concatenate(confs) if confs else np.zeros(0, np.float32),
        kpts=np.concatenate(kpts) if kpts else np.zeros((0, 17, 3), np.float32),
        luma=np.asarray(luma, np.float32),
    )


@dataclass
class Visit:
    t_start: float
    t_end: float
    max_people: int

    @property
    def duration(self) -> float:
        return self.t_end - self.t_start


def visits(
    scan: Scan, min_conf: float = 0.4, merge_gap_s: float = 6.0, min_len_s: float = 2.0, min_height: float = 0.12
) -> list[Visit]:
    """Intervals with at least one person (box taller than `min_height` of the frame).

    Gaps shorter than `merge_gap_s` are bridged (missed detections, people bending down).
    """
    keep = (scan.conf >= min_conf) & ((scan.boxes[:, 3] - scan.boxes[:, 1]) >= min_height)
    cnt = np.bincount(scan.det_frame[keep], minlength=len(scan.t))
    out: list[Visit] = []
    cur = None
    for i, c in enumerate(cnt):
        t = float(scan.t[i])
        if c:
            if cur and t - cur[1] <= merge_gap_s:
                cur[1], cur[2] = t, max(cur[2], int(c))
            else:
                if cur:
                    out.append(Visit(*cur))
                cur = [t, t, int(c)]
    if cur:
        out.append(Visit(*cur))
    dt = 1.0 / scan.fps
    return [Visit(v.t_start, v.t_end + dt, v.max_people) for v in out if v.t_end + dt - v.t_start >= min_len_s]
