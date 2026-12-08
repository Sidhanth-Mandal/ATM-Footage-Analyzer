"""Stage 0 & Stage 1: Forensic video ingestion, SHA-256 custody hash, PTS decoding, spectral mode & DVR clock OCR."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Generator, Optional

import av
import cv2
import numpy as np

av.logging.set_level(av.logging.FATAL)


@dataclass
class VideoProbe:
    path: str
    filename: str
    sha256: str
    size_bytes: int
    is_supported: bool
    unsupported_reason: Optional[str] = None
    container_format: Optional[str] = None
    codec: Optional[str] = None
    width: int = 0
    height: int = 0
    duration_sec: float = 0.0
    r_fps: float = 0.0
    avg_fps: float = 0.0
    is_vfr_anomalous: bool = False
    spectral_mode: str = "RGB_VISIBLE"  # RGB_VISIBLE or NIR_GRAYSCALE
    burned_in_clock_sample: Optional[str] = None


def compute_sha256(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def check_magic_bytes(path: Path) -> Optional[str]:
    """Return error message if file is proprietary DHAV (.dav) or invalid."""
    with path.open("rb") as f:
        header = f.read(16)
    if len(header) < 4:
        return "Empty or truncated video file."
    if header[:4] == b"DHAV":
        return (
            "Unsupported Proprietary DVR format (DHAV / .dav). "
            "Export using vendor Smart Player to MP4/AVI, or if raw H.264 stream run: "
            "ffmpeg -f h264 -r 6 -i input.264 -c copy output.mp4"
        )
    return None


def _parse_frac(s: Optional[str]) -> float:
    if not s or "/" not in s:
        try:
            return float(s or 0.0)
        except ValueError:
            return 0.0
    a, b = s.split("/", 1)
    try:
        den = float(b)
        return float(a) / den if den != 0 else 0.0
    except ValueError:
        return 0.0


def detect_spectral_mode(frames: list[np.ndarray], sat_thresh: float = 14.0, chroma_thresh: float = 10.0) -> str:
    """Classify clip as RGB_VISIBLE or NIR_GRAYSCALE using mean HSV saturation and RGB divergence."""
    if not frames:
        return "RGB_VISIBLE"
    sats = []
    diffs = []
    for bgr in frames:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        sats.append(float(np.mean(hsv[:, :, 1])))
        b, g, r = cv2.split(bgr.astype(np.int16))
        diff = np.mean(np.abs(r - g) + np.abs(g - b))
        diffs.append(float(diff))
    mean_sat = float(np.mean(sats))
    mean_diff = float(np.mean(diffs))
    if mean_sat < sat_thresh and mean_diff < chroma_thresh:
        return "NIR_GRAYSCALE"
    return "RGB_VISIBLE"


_OCR_ENGINE = None


def _get_ocr():
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR
        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


DATE_RE = re.compile(r"\b(\d{2,4}[-/]\d{2}[-/]\d{2,4})\b")
TIME_RE = re.compile(r"\b(\d{2}:\d{2}:\d{2})\b")


def ocr_burned_in_clock(bgr: np.ndarray) -> Optional[str]:
    """Check top-left and top-right bands for DVR burned-in timestamp."""
    h, w = bgr.shape[:2]
    crops = [
        bgr[0 : max(50, int(h * 0.14)), 0 : max(250, int(w * 0.45))],
        bgr[0 : max(50, int(h * 0.14)), int(w * 0.55) : w],
    ]
    ocr = _get_ocr()
    for crop in crops:
        res, _ = ocr(crop)
        if not res:
            continue
        joined = " ".join(item[1] for item in res)
        dm = DATE_RE.search(joined)
        tm = TIME_RE.search(joined)
        if dm and tm:
            return f"{dm.group(1)} {tm.group(1)}"
        if tm:
            return tm.group(1)
    return None


def probe_video(path: Path, run_clock_ocr: bool = True) -> VideoProbe:
    """Stage 0 forensic probe: SHA-256, magic bytes, ffprobe metadata, spectral mode, sample OCR."""
    path = Path(path)
    sha256 = compute_sha256(path)
    size_bytes = path.stat().st_size

    magic_err = check_magic_bytes(path)
    if magic_err:
        return VideoProbe(
            path=str(path),
            filename=path.name,
            sha256=sha256,
            size_bytes=size_bytes,
            is_supported=False,
            unsupported_reason=magic_err,
        )

    cmd = ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(path)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not proc.stdout.strip():
        return VideoProbe(
            path=str(path),
            filename=path.name,
            sha256=sha256,
            size_bytes=size_bytes,
            is_supported=False,
            unsupported_reason=f"ffprobe failed: {proc.stderr.strip()}",
        )

    meta = json.loads(proc.stdout)
    fmt = meta.get("format", {})
    vstreams = [s for s in meta.get("streams", []) if s.get("codec_type") == "video"]
    if not vstreams:
        return VideoProbe(
            path=str(path),
            filename=path.name,
            sha256=sha256,
            size_bytes=size_bytes,
            is_supported=False,
            unsupported_reason="No video stream found.",
        )

    vs = vstreams[0]
    dur = float(fmt.get("duration") or vs.get("duration") or 0.0)
    r_fps = _parse_frac(vs.get("r_frame_rate"))
    avg_fps = _parse_frac(vs.get("avg_frame_rate"))
    is_vfr_anomalous = (r_fps > 40.0) or (r_fps > 0 and avg_fps > 0 and abs(r_fps - avg_fps) > 2.0)

    # Sample up to 3 frames for spectral mode & OCR
    sample_frames: list[np.ndarray] = []
    try:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            step = max(1, int((dur * max(avg_fps, 4.0)) // 4)) if dur > 0 else 25
            for idx, frame in enumerate(container.decode(video=0)):
                if idx % step == 0:
                    sample_frames.append(frame.to_ndarray(format="bgr24"))
                    if len(sample_frames) >= 3:
                        break
    except Exception:
        pass

    spectral = detect_spectral_mode(sample_frames)
    clock_str = None
    if run_clock_ocr and sample_frames:
        try:
            clock_str = ocr_burned_in_clock(sample_frames[0])
        except Exception:
            clock_str = None

    return VideoProbe(
        path=str(path),
        filename=path.name,
        sha256=sha256,
        size_bytes=size_bytes,
        is_supported=True,
        container_format=fmt.get("format_name"),
        codec=vs.get("codec_name"),
        width=int(vs.get("width") or 0),
        height=int(vs.get("height") or 0),
        duration_sec=round(dur, 3),
        r_fps=round(r_fps, 3),
        avg_fps=round(avg_fps, 3),
        is_vfr_anomalous=is_vfr_anomalous,
        spectral_mode=spectral,
        burned_in_clock_sample=clock_str,
    )


def iter_pts_frames(
    video_path: Path,
    target_fps: float = 2.0,
    start_sec: float = 0.0,
    end_sec: Optional[float] = None,
    skip_duplicate_mae: float = 0.0,
) -> Generator[tuple[int, float, np.ndarray], None, None]:
    """
    Decode frames using true Presentation Timestamps (frame.pts * time_base),
    immune to anomalous 100 fps VFR headers.
    Yields (frame_idx, pts_sec, bgr_ndarray).
    """
    min_dt = 1.0 / target_fps if target_fps > 0 else 0.0
    last_yield_t = -1e9
    prev_small = None

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        tb = float(stream.time_base) if stream.time_base else (1.0 / 25.0)

        if start_sec > 2.0:
            try:
                seek_pts = int((start_sec - 1.5) / tb)
                container.seek(seek_pts, stream=stream, any_frame=False, backward=True)
            except Exception:
                pass

        for idx, frame in enumerate(container.decode(video=0)):
            if frame.pts is not None:
                t_sec = float(frame.pts * tb)
            else:
                t_sec = idx / max(float(stream.average_rate or 25.0), 1.0)

            if t_sec < start_sec:
                continue
            if end_sec is not None and t_sec > end_sec:
                break
            if t_sec - last_yield_t < min_dt - 1e-4:
                continue

            bgr = frame.to_ndarray(format="bgr24")
            if skip_duplicate_mae > 0:
                small = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (160, 90))
                if prev_small is not None:
                    mae = float(np.mean(np.abs(small.astype(np.float32) - prev_small.astype(np.float32))))
                    if mae < skip_duplicate_mae:
                        continue
                prev_small = small

            last_yield_t = t_sec
            yield idx, t_sec, bgr
