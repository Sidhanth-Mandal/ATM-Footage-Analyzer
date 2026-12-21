"""Fast sequential decoding through an FFmpeg pipe.

`FFmpegReader` yields frames resampled to a fixed rate and size. It is the workhorse for full-clip
scans (activity, obstruction, person tracking) because FFmpeg's threaded decoder plus its `fps`
and `scale` filters are 20-150x faster than decoding every frame in Python.

Timing: the `fps` filter emits frames on a regular grid starting at the stream's first PTS, so the
n-th frame has `t = t0 + n / fps` seconds (exact to within one source frame interval). Stages
that need exact source PTS (face extraction, evidence frames) use PyAV via `media.frames`.
"""

from __future__ import annotations

import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from .probe import WHITELIST, ffmpeg_bin


@dataclass(frozen=True)
class DecodeSpec:
    fps: float  # output frame rate (frames are resampled to this grid)
    width: int | None = None  # output width; height keeps aspect ratio (rounded to even)
    gray: bool = False
    t0: float = 0.0  # start, seconds from the beginning of the stream
    t1: float | None = None  # end (exclusive); None = to the end
    input_args: tuple[str, ...] = ()  # e.g. ("-f", "h264", "-framerate", "6") for raw streams
    crop: tuple[int, int, int, int] | None = None  # x, y, w, h in source pixels, applied before scaling


class FFmpegReader:
    """Iterate `(t_seconds, frame)` from a video at `spec.fps`.

    frame is HxW uint8 (gray) or HxWx3 BGR uint8. `src_size` must be the decoded source size
    (after rotation), used to compute the output size.
    """

    def __init__(self, path: str | Path, src_size: tuple[int, int], spec: DecodeSpec):
        self.path = str(path)
        self.spec = spec
        sw, sh = (spec.crop[2], spec.crop[3]) if spec.crop else src_size
        if spec.width and spec.width < sw:
            w = int(spec.width) // 2 * 2
            h = max(2, int(round(sh * w / sw / 2)) * 2)
        else:
            w, h = sw // 2 * 2, sh // 2 * 2
        self.size = (w, h)
        self.channels = 1 if spec.gray else 3
        self._proc: subprocess.Popen | None = None

    def _cmd(self) -> list[str]:
        s = self.spec
        args = [ffmpeg_bin(), "-nostdin", "-v", "error", "-threads", "0", *WHITELIST, *s.input_args]
        if s.t0 > 0:
            args += ["-ss", f"{s.t0:.3f}"]
        args += ["-i", self.path]
        if s.t1 is not None:
            args += ["-t", f"{max(0.0, s.t1 - s.t0):.3f}"]
        w, h = self.size
        vf = [f"fps={s.fps:.6f}"]
        if s.crop:
            cx, cy, cw, ch = s.crop
            vf.append(f"crop={cw}:{ch}:{cx}:{cy}")
        vf.append(f"scale={w}:{h}:flags=area")
        args += [
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-vf",
            ",".join(vf),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray" if s.gray else "bgr24",
            "-",
        ]
        return args

    def __iter__(self) -> Iterator[tuple[float, np.ndarray]]:
        w, h = self.size
        nbytes = w * h * self.channels
        shape = (h, w) if self.channels == 1 else (h, w, 3)
        self._proc = subprocess.Popen(
            self._cmd(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, bufsize=nbytes * 4
        )
        err: list[bytes] = []
        drain = threading.Thread(target=lambda: err.append(self._proc.stderr.read()), daemon=True)
        drain.start()
        n = 0
        try:
            while True:
                buf = self._proc.stdout.read(nbytes)
                if len(buf) < nbytes:
                    break
                yield self.spec.t0 + n / self.spec.fps, np.frombuffer(buf, np.uint8).reshape(shape)
                n += 1
        finally:
            self.close()
            drain.join(timeout=2)
        self.stderr = (err[0] if err else b"").decode("utf-8", "replace")[-4000:]
        self.n_frames = n

    def close(self) -> None:
        p = self._proc
        if p and p.poll() is None:
            p.kill()
            p.wait(timeout=5)


def iter_frames(
    path: str | Path,
    src_size: tuple[int, int],
    fps: float,
    width: int | None = None,
    gray: bool = False,
    t0: float = 0.0,
    t1: float | None = None,
    input_args: tuple[str, ...] = (),
    crop: tuple[int, int, int, int] | None = None,
) -> Iterator[tuple[float, np.ndarray]]:
    """Convenience wrapper around `FFmpegReader`."""
    yield from FFmpegReader(path, src_size, DecodeSpec(fps, width, gray, t0, t1, tuple(input_args), crop))


def iter_exact(
    path: str | Path, t0: float, t1: float, crop: tuple[int, int, int, int] | None = None
) -> Iterator[tuple[float, np.ndarray]]:
    """Every decoded frame in [t0, t1) with its exact PTS (seconds), via PyAV. For short windows only."""
    import av

    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        tb = float(s.time_base)
        start = float(s.start_time * s.time_base) if s.start_time else 0.0
        if t0 > 1.0:
            c.seek(int((start + max(0.0, t0 - 2.0)) / tb), stream=s, backward=True)
        for f in c.decode(s):
            if f.pts is None:
                continue
            t = f.pts * tb - start
            if t < t0:
                continue
            if t >= t1:
                break
            img = f.to_ndarray(format="bgr24")
            if crop:
                x, y, w, h = crop
                img = img[y : y + h, x : x + w]
            yield t, img
