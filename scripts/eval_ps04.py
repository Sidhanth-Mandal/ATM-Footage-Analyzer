"""Score time handling on a PS04 dataset built with `_tools/build_ps04.py` (uses its 99_answer_key).

    python scripts/eval_ps04.py data/ps04_synth

Per clip:
  clock      camera clock at video t=0 read from the overlay vs the answer key (s)
  offset     solved camera-bank offset vs the ATM's true offset (s); also the atm_master prior
  locate     RRN -> EJ -> video second of the EJ events vs where they truly are in the video (s)
Writes <root>/eval_time.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from atmcctv.pipeline.analyze import ClipAnalyzer  # noqa: E402
from atmcctv.pipeline.txnlink import load_case_docs, locate  # noqa: E402
from atmcctv.timebase.clock import cam_epoch  # noqa: E402
from atmcctv.timebase.offset import ej_evidence, solve_offset  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--only")
    ap.add_argument("--no-subsecond", action="store_true")
    a = ap.parse_args()
    root = Path(a.root)
    docs = load_case_docs(root / "01_reference", root / "03_transactions", root / "04_cases")
    with open(root / "99_answer_key" / "clips_ground_truth.csv", encoding="utf-8-sig") as f:
        gt = list(csv.DictReader(f))
    an = ClipAnalyzer()
    results = []
    for row in gt:
        if a.only and a.only not in row["clip_id"]:
            continue
        files = [x.strip() for x in row["files"].split(";")]
        for fi, rel in enumerate(files):
            path = root / rel
            atm = row["atm_id"]
            res = an.run(path, atm_id=atm)
            cm = res.clock
            start_bank = datetime.fromisoformat(row["video_start_bank_time"])
            start_cam = datetime.fromisoformat(row["video_start_camera_clock"])
            true_off = float(row["camera_offset_sec"])
            r = {
                "clip": row["clip_id"],
                "file": rel,
                "atm": atm,
                "role": row["role"],
                "difficulty": row["difficulty"],
                "clock_method": cm.method if cm else None,
                "true_offset": true_off,
            }
            if not cm or not cm.segments:
                r["error"] = "no clock"
                results.append(r)
                print(json.dumps(r), flush=True)
                continue
            r["clock_err_s"] = round(cm.wall(0.0) - cam_epoch(start_cam), 2)
            r["clock_slope"] = round(cm.segments[0].b, 4)
            r["clock_label"] = cm.region.sample if cm.region else None
            ev = res.evidence()
            prior = docs.atms[atm].clock_offset_s if atm in docs.atms else None
            est = solve_offset(ej_evidence(docs.sessions(atm)), [ev], prior_s=prior)
            r["solved_offset"] = est.offset_s
            r["offset_err_s"] = round(est.offset_s - true_off, 2) if est.offset_s is not None else None
            r["offset_conf"] = est.confidence
            r["offset_margin"] = round(est.margin, 3)
            r["n_sessions"] = len(res.sessions)
            r["video_cash"] = [round(cm.t_of(c), 1) for c in ev.cash_taken]
            # where the clip's own transaction is
            if row["rrn"]:
                tgt = docs.find(row["rrn"])
                if tgt:
                    for name, off in (("solved", est.offset_s), ("prior", prior)):
                        if off is None:
                            continue
                        loc = locate(tgt, cm, off, duration_s=res.duration_s)
                        true_t = (tgt.anchor - start_bank).total_seconds()
                        if fi == 1 and "_raw" in rel:  # raw stream runs at its own clock; same timeline
                            pass
                        r[f"locate_{name}_err_s"] = (
                            round(loc.t_anchor - true_t, 2) if loc.t_anchor is not None else "outside clip"
                        )
                    if tgt.t_notes_taken:
                        true_cash = (tgt.t_notes_taken - start_bank).total_seconds()
                        r["true_cash_s"] = round(true_cash, 1)
                        r["nearest_detected_cash_err_s"] = (
                            round(min(r["video_cash"], key=lambda c: abs(c - true_cash)) - true_cash, 1)
                            if r["video_cash"]
                            else None
                        )
            r["timings"] = res.timings
            results.append(r)
            print(json.dumps(r), flush=True)
    (root / "eval_time.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    ok = [r for r in results if "offset_err_s" in r and r["offset_err_s"] is not None]
    if ok:
        within = sum(abs(r["offset_err_s"]) <= 3 for r in ok)
        print(
            f"\noffset within 3 s: {within}/{len(ok)}; clock |err| median "
            f"{sorted(abs(r['clock_err_s']) for r in ok)[len(ok) // 2]:.2f} s"
        )


if __name__ == "__main__":
    main()
