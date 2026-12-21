"""Corpus commands (temporary entry point until the new CLI lands).

python scripts/corpus.py catalog PS04_demo_data/raw_videos
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from atmcctv.dataset.catalog import build_catalog  # noqa: E402

CORPUS = ROOT / "data" / "corpus"


def cmd_catalog(a) -> None:
    entries = build_catalog(Path(a.root), CORPUS / "catalog.json")
    uniq = [e for e in entries if not e.duplicate_of]
    print(f"{len(entries)} files, {len(uniq)} unique, {sum(e.duration_s for e in uniq) / 3600:.2f} h unique footage")
    print("duplicates:", [(e.path, e.duplicate_of) for e in entries if e.duplicate_of])
    groups = Counter(e.camera_group for e in uniq)
    print("multi-file camera groups:", {g: n for g, n in groups.items() if n > 1})
    print("fps:", sorted(Counter(round(e.effective_fps) for e in uniq).items()))
    for e in uniq:
        if e.problems:
            print(f"  {e.id} {e.path[-60:]}: {'; '.join(e.problems)}")


def cmd_scan(a) -> None:
    """Pass-1 person/pose scan of every unique clip -> data/corpus/scans/<id>.npz (cached)."""
    import json
    import time

    from ultralytics import YOLO

    from atmcctv.dataset.catalog import load_catalog
    from atmcctv.pipeline.scan import Scan, run_scan, visits
    from atmcctv.settings import models_dir

    root = Path(a.root).resolve()
    out = CORPUS / "scans"
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(models_dir() / a.model))
    entries = [e for e in load_catalog(CORPUS / "catalog.json") if not e.duplicate_of]
    if a.only:
        entries = [e for e in entries if a.only in e.path]
    summary = {}
    t_all, video_s = time.time(), 0.0
    for i, e in enumerate(entries, 1):
        p = out / f"{e.id}.npz"
        t0 = time.time()
        if p.exists() and not a.force:
            sc = Scan.load(p)
        else:
            sc = run_scan(root / e.path, (e.width, e.height), model, fps=a.fps, width=a.width)
            sc.save(p)
        vs = visits(sc)
        video_s += e.duration_s
        summary[e.id] = {
            "path": e.path,
            "duration_s": e.duration_s,
            "visits": [[round(v.t_start, 1), round(v.t_end, 1), v.max_people] for v in vs],
        }
        busy = sum(v.duration for v in vs)
        print(
            f"[{i}/{len(entries)}] {e.id} {e.path[-48:]:48} {e.duration_s / 60:5.1f} min  visits {len(vs):3d}  "
            f"busy {busy / max(1, e.duration_s):4.0%}  {time.time() - t0:5.1f} s",
            flush=True,
        )
    (CORPUS / "visits.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    el = time.time() - t_all
    print(f"done: {video_s / 3600:.2f} h video in {el / 60:.1f} min ({video_s / max(el, 1e-6):.0f}x real time)")


def cmd_events(a) -> None:
    """Terminal zones, sessions and card-insert / cash-taken events for every scanned clip + HTML review page."""
    import html
    import json
    import subprocess
    import time

    import cv2
    import numpy as np

    from atmcctv.dataset.catalog import load_catalog
    from atmcctv.pipeline.events import HandObjectDetector, detect_events
    from atmcctv.pipeline.scan import Scan
    from atmcctv.pipeline.terminal import engagement_sessions, estimate_zones
    from atmcctv.pipeline.tracks import track
    from atmcctv.settings import models_dir

    root = Path(a.root).resolve()
    rev = CORPUS / "review"
    (rev / "img").mkdir(parents=True, exist_ok=True)
    det = HandObjectDetector(models_dir() / "yoloe-26l-seg.pt")
    entries = [e for e in load_catalog(CORPUS / "catalog.json") if not e.duplicate_of]
    if a.only:
        entries = [e for e in entries if a.only in e.path]
    out, rows = {}, []
    t_all = time.time()
    for i, e in enumerate(entries, 1):
        sc = Scan.load(CORPUS / "scans" / f"{e.id}.npz")
        trs = track(sc)
        zones, _ = estimate_zones(sc, trs)
        sess = [s for s in engagement_sessions(sc, trs, zones) if s.engaged_s >= a.min_engaged]
        vid = root / e.path
        clip = {"path": e.path, "zones": [z.to_json() for z in zones], "sessions": []}
        t0 = time.time()
        for si, s in enumerate(sess):
            tr = next(t for t in trs if t.id == s.track_id)
            evs, _ = detect_events(vid, (e.width, e.height), sc, tr, zones[s.zone], s, det)
            clip["sessions"].append({**s.to_json(), "events": [v.to_json() for v in evs]})
            for k, v in enumerate(evs):
                thumbs = []
                for dt in (-1.0, 0.0, 1.0):
                    name = f"{e.id}_{si}_{k}_{int(dt)}.jpg"
                    r = subprocess.run(
                        [
                            "ffmpeg",
                            "-v",
                            "quiet",
                            "-ss",
                            f"{max(0, v.t + dt):.2f}",
                            "-i",
                            str(vid),
                            "-frames:v",
                            "1",
                            "-f",
                            "image2pipe",
                            "-vcodec",
                            "png",
                            "-",
                        ],
                        capture_output=True,
                    )
                    img = cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR)
                    if img is None:
                        continue
                    scale = np.array([e.width, e.height, e.width, e.height], np.float64)
                    b = tr.boxes(sc)[int(np.argmin(np.abs(tr.t(sc) - v.t)))] * scale
                    z = np.array(zones[s.zone].box) * scale
                    x0, y0 = int(max(0, min(b[0], z[0]) - 40)), int(max(0, min(b[1], z[1]) - 40))
                    x1, y1 = int(min(e.width, max(b[2], z[2]) + 40)), int(min(e.height, max(b[3], z[3]) + 40))
                    crop = img[y0:y1, x0:x1]
                    crop = cv2.resize(crop, (260, int(crop.shape[0] * 260 / max(crop.shape[1], 1))))
                    cv2.imwrite(str(rev / "img" / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    thumbs.append(name)
                rows.append((e, si, s, v, thumbs))
        out[e.id] = clip
        print(
            f"[{i}/{len(entries)}] {e.path[-48:]:48} zones {len(zones)} sessions {len(sess):3d} "
            f"events {sum(len(c['events']) for c in clip['sessions']):3d}  {time.time() - t0:5.1f} s",
            flush=True,
        )
    (CORPUS / "events.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    h = [
        "<!doctype html><meta charset=utf-8><title>Event review</title><style>body{font:13px Segoe UI,Arial;margin:16px}"
        "td{border-bottom:1px solid #ccc;padding:4px;vertical-align:top}img{margin-right:4px}.k{font-weight:600}"
        ".card_insert{color:#0a58ca}.cash_taken{color:#198754}</style>",
        "<h2>Detected transaction events</h2><p>Frames at t-1 s, t, t+1 s. Mark wrong rows in your notes "
        "(clip id, session, event, correct second).</p><table>",
    ]
    for e, si, s, v, thumbs in rows:
        h.append(
            f"<tr><td><div class='k {v.kind}'>{v.kind} @ {v.t:.1f} s</div>{html.escape(e.path[-60:])}<br>"
            f"clip {e.id} · session {si} ({s.t_start:.0f}-{s.t_end:.0f} s)<br>{v.method} · conf {v.confidence:.2f}"
            f"{' · ' + ', '.join(v.flags) if v.flags else ''}</td><td>"
            + "".join(f"<img src='img/{t}'>" for t in thumbs)
            + "</td></tr>"
        )
    h.append("</table>")
    (rev / "index.html").write_text("\n".join(h), encoding="utf-8")
    print(f"done in {(time.time() - t_all) / 60:.1f} min; review: {rev / 'index.html'}")


def cmd_synth(a) -> None:
    """Draft a manifest from events.json and build a judge-style PS04 set with the organisers' tool."""
    import json
    import shutil
    import subprocess

    from atmcctv.bankdocs import load_atm_master
    from atmcctv.dataset.catalog import load_catalog
    from atmcctv.dataset.manifest import choose_sessions, write_manifest

    demo = Path(a.demo).resolve()
    out = Path(a.out).resolve()
    (out / "01_reference").mkdir(parents=True, exist_ok=True)
    shutil.copy2(demo / "01_reference" / "atm_master.csv", out / "01_reference" / "atm_master.csv")
    atms = list(load_atm_master(out / "01_reference" / "atm_master.csv"))
    cat = load_catalog(CORPUS / "catalog.json")
    events = json.loads((CORPUS / "events.json").read_text(encoding="utf-8"))
    picks = choose_sessions(cat, events, a.max_min)
    picks = sorted(picks, key=lambda p: not p.monochrome)[: a.n]  # keep every IR clip, then the rest
    import os

    prefix = os.path.relpath(demo / "raw_videos", out).replace("\\", "/")
    rows = write_manifest(picks, atms, out / "clip_manifest.csv", prefix)
    for r in rows:
        print(
            r["clip_id"],
            r["atm_id"],
            r["role"],
            r["txn_card_insert_sec"],
            r["txn_cash_taken_sec"],
            r["source_file"][-50:],
        )
    if a.build:
        tool = demo / "_tools" / "build_ps04.py"
        subprocess.run([sys.executable, str(tool), "build", str(out)], check=True)


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("catalog")
    p.add_argument("root")
    p.set_defaults(fn=cmd_catalog)
    p = sp.add_parser("scan")
    p.add_argument("root")
    p.add_argument("--model", default="yolo26l-pose.pt")
    p.add_argument("--fps", type=float, default=2.0)
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--only", help="substring filter on the clip path")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_scan)
    p = sp.add_parser("events")
    p.add_argument("root")
    p.add_argument("--only")
    p.add_argument("--min-engaged", type=float, default=15.0)
    p.set_defaults(fn=cmd_events)
    p = sp.add_parser("synth", help="draft clip_manifest.csv from detections and run build_ps04.py")
    p.add_argument("--demo", default=str(ROOT / "PS04_demo_data"))
    p.add_argument("--out", default=str(ROOT / "data" / "ps04_synth"))
    p.add_argument("--n", type=int, default=14)
    p.add_argument("--max-min", type=float, default=12.0)
    p.add_argument("--build", action="store_true")
    p.set_defaults(fn=cmd_synth)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
