"""Catalogue a folder of raw CCTV footage.

For every video under a root folder (recursively, after extracting archives whose content is missing):
SHA-256, container/codec/resolution, nominal and *effective* frame rate (from packet PTS, because DVR
exports often report 100 fps or 500/83 fps), duration, PTS gaps, duplicate detection and camera grouping.

Output: `catalog.json`, a list of `CatalogEntry` dicts. Duplicates are kept in the list with
`duplicate_of` set so nothing silently disappears.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import re
import subprocess
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..media.probe import WHITELIST, ffprobe_bin

log = logging.getLogger(__name__)

VIDEO_EXT = {
    ".mp4",
    ".avi",
    ".mkv",
    ".mov",
    ".wmv",
    ".flv",
    ".mpg",
    ".mpeg",
    ".ts",
    ".m4v",
    ".3gp",
    ".264",
    ".h264",
    ".265",
    ".h265",
    ".hevc",
    ".dav",
}


@dataclass
class CatalogEntry:
    id: str  # short stable id: first 12 hex chars of sha256
    path: str  # relative to the catalogue root
    sha256: str
    size: int
    container: str | None
    codec: str | None
    width: int
    height: int
    nominal_fps: float
    effective_fps: float  # packets / PTS span: the real capture rate
    duration_s: float
    n_packets: int
    max_gap_s: float  # largest PTS gap (dropped frames)
    vfr: bool
    has_audio: bool
    camera_group: str  # files believed to come from the same camera
    duplicate_of: str | None = None
    problems: list[str] = field(default_factory=list)
    saturation: float | None = None  # mean HSV saturation (0-255) of 5 frames; < 8 = monochrome / IR

    @property
    def monochrome(self) -> bool:
        return self.saturation is not None and self.saturation < 8.0


def mean_saturation(path: Path, duration: float, n: int = 5) -> float | None:
    import cv2

    vals = []
    for k in range(n):
        t = duration * (0.1 + 0.8 * k / max(1, n - 1))
        r = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "quiet",
                *WHITELIST,
                "-ss",
                f"{t:.2f}",
                "-i",
                str(path),
                "-frames:v",
                "1",
                "-vf",
                "scale=320:-2",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-",
            ],
            capture_output=True,
            timeout=60,
        )
        if not r.stdout:
            continue
        img = np.frombuffer(r.stdout, np.uint8)
        w = 320
        h = len(img) // (w * 3)
        if h == 0:
            continue
        hsv = cv2.cvtColor(img[: w * h * 3].reshape(h, w, 3), cv2.COLOR_BGR2HSV)
        vals.append(float(hsv[..., 1].mean()))
    return round(float(np.mean(vals)), 2) if vals else None


def sha256_file(path: Path, chunk: int = 4 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def extract_missing_archives(root: Path) -> list[str]:
    """Extract .zip archives whose video members are not already present next to the archive."""
    done = []
    for z in sorted(root.rglob("*.zip")):
        try:
            with zipfile.ZipFile(z) as zf:
                members = [m for m in zf.infolist() if Path(m.filename).suffix.lower() in VIDEO_EXT]
                missing = [
                    m
                    for m in members
                    if not any(
                        p.name == Path(m.filename).name and p.stat().st_size == m.file_size
                        for p in z.parent.rglob(Path(m.filename).name)
                    )
                ]
                for m in missing:
                    zf.extract(m, z.parent)
                    done.append(str((z.parent / m.filename).relative_to(root)))
        except zipfile.BadZipFile:
            log.warning("bad zip: %s", z)
    return done


def _fraction(s: str | None) -> float:
    try:
        if not s or s in ("0/0", "N/A"):
            return 0.0
        n, _, d = s.partition("/")
        return float(n) / float(d) if d else float(n)
    except (ValueError, ZeroDivisionError):
        return 0.0


def _probe(path: Path) -> dict:
    r = subprocess.run(
        [ffprobe_bin(), "-v", "error", *WHITELIST, "-show_format", "-show_streams", "-of", "json", str(path)],
        capture_output=True,
        timeout=60,
    )
    try:
        return json.loads(r.stdout or b"{}")
    except json.JSONDecodeError:
        return {}


def _packet_times(path: Path) -> np.ndarray:
    r = subprocess.run(
        [
            ffprobe_bin(),
            "-v",
            "error",
            *WHITELIST,
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts_time,dts_time",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        timeout=600,
    )
    ts = []
    for ln in r.stdout.decode("utf-8", "replace").splitlines():
        for tok in ln.split(","):
            try:
                ts.append(float(tok))
                break
            except ValueError:
                continue
    return np.sort(np.asarray(ts, np.float64))


_SEGMENT_RE = [
    re.compile(r"^(rec_\d+_\d+_\d+)_continous_"),  # rec_95817_43_3_continous_22092026_143900_60_p1
    re.compile(r"^(BOM_\d+_.+?\{[0-9A-F-]+\})_\d{14}", re.I),  # BOM_2547_..._{GUID}_20260401133703
    re.compile(r"^([A-Z]\d[A-Z]{2}\d{9})_"),  # U1BC000064026_2026-09-27_...
    re.compile(r"^(D\d+)_S\d{14}_E\d{14}"),  # D9_S20261019115400_E...
]


def camera_group(name: str) -> str:
    """Heuristic camera key from a DVR export file name; the clock/scene check later confirms it."""
    stem = Path(name).stem
    for rx in _SEGMENT_RE:
        m = rx.match(stem)
        if m:
            return m.group(1)
    return stem


def catalog_entry(root: Path, path: Path, sha: str) -> CatalogEntry:
    info = _probe(path)
    fmt = info.get("format", {})
    streams = info.get("streams", [])
    vs = next((s for s in streams if s.get("codec_type") == "video"), {})
    problems: list[str] = []
    ts = _packet_times(path) if vs else np.zeros(0)
    span = float(ts[-1] - ts[0]) if len(ts) > 1 else 0.0
    eff = (len(ts) - 1) / span if span > 0 else 0.0
    gaps = np.diff(ts) if len(ts) > 1 else np.zeros(1)
    nominal = _fraction(vs.get("r_frame_rate"))
    avg = _fraction(vs.get("avg_frame_rate"))
    duration = _fraction(fmt.get("duration")) or span
    vfr = bool(
        len(gaps) > 5
        and np.median(gaps) > 0
        and float(np.percentile(np.abs(gaps - np.median(gaps)), 95)) / float(np.median(gaps)) > 0.25
    )
    if nominal and eff and abs(nominal - eff) / eff > 0.2:
        problems.append(f"nominal {nominal:.2f} fps but real rate {eff:.2f} fps")
    if avg and nominal and abs(avg - nominal) / nominal > 0.01:
        vfr = True
    if len(gaps) and float(gaps.max()) > 3.0 / max(eff, 1e-3):
        problems.append(f"PTS gap {float(gaps.max()):.2f} s (dropped frames)")
    if not vs:
        problems.append("no video stream")
    return CatalogEntry(
        id=sha[:12],
        path=path.relative_to(root).as_posix(),
        sha256=sha,
        size=path.stat().st_size,
        container=fmt.get("format_name"),
        codec=vs.get("codec_name"),
        width=int(vs.get("width") or 0),
        height=int(vs.get("height") or 0),
        nominal_fps=round(nominal, 3),
        effective_fps=round(eff, 3),
        duration_s=round(duration, 3),
        n_packets=int(len(ts)),
        max_gap_s=round(float(gaps.max()), 3),
        vfr=vfr,
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
        camera_group=camera_group(path.name),
        problems=problems,
    )


def build_catalog(root: Path, out: Path, extract: bool = True) -> list[CatalogEntry]:
    """Scan `root`, write `out` (catalog.json) and return the entries. Re-uses hashes from a previous run."""
    root = Path(root).resolve()
    prev = {}
    if out.exists():
        for d in json.loads(out.read_text(encoding="utf-8")):
            prev[d["path"]] = d
    if extract:
        for p in extract_missing_archives(root):
            log.info("extracted %s", p)
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXT)
    entries: list[CatalogEntry] = []
    seen: dict[str, str] = {}
    for p in files:
        rel = p.relative_to(root).as_posix()
        old = prev.get(rel)
        if old and old["size"] == p.stat().st_size:
            e = CatalogEntry(**old)
        else:
            e = catalog_entry(root, p, sha256_file(p))
        if e.saturation is None and e.duration_s:
            e.saturation = mean_saturation(p, e.duration_s)
        if e.sha256 in seen:  # byte-identical copy: keep listed, point at the original
            e.duplicate_of = seen[e.sha256]
            e.id = f"{e.sha256[:12]}-dup{sum(1 for x in entries if x.sha256 == e.sha256)}"
        else:
            e.duplicate_of = None
            seen[e.sha256] = e.id
        entries.append(e)
        log.info("%s %s %.0fs %.2ffps %s", e.id, rel, e.duration_s, e.effective_fps, e.duplicate_of or "")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([dataclasses.asdict(e) for e in entries], indent=1), encoding="utf-8")
    return entries


def load_catalog(path: Path) -> list[CatalogEntry]:
    return [CatalogEntry(**d) for d in json.loads(Path(path).read_text(encoding="utf-8"))]
