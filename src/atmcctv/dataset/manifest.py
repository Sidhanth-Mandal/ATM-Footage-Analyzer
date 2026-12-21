"""Draft a PS04 `clip_manifest.csv` from detected transaction events.

The organisers' `_tools/build_ps04.py build` turns a manifest into the judge-style dataset
(re-encoded clips with a burned-in ATM clock, EJ journals, victim statements, complaints and an answer
key). Filling the manifest from our own detections gives us the same kind of test set before the final.

Each manifest row is one source clip with one primary customer. Times are seconds from clip start.
Rows are spread over the ATMs in `atm_master.csv`; monochrome/IR clips go to the IR ATM (UDR0019) first.
Person IDs are unique per row until face clustering can merge repeat visitors.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from .catalog import CatalogEntry

COLUMNS = [
    "clip_id",
    "source_file",
    "atm_id",
    "role",
    "person_id",
    "other_person_ids",
    "txn_person_enter_sec",
    "txn_card_insert_sec",
    "txn_cash_taken_sec",
    "txn_person_exit_sec",
    "other_txn_card_insert_sec",
    "occlusion",
    "lighting",
    "consent_form_id",
    "notes",
]


@dataclass
class Pick:
    entry: CatalogEntry
    session: dict
    card: float
    cash: float
    other_card: float | None
    monochrome: bool


def choose_sessions(
    catalog: list[CatalogEntry], events: dict, max_clip_min: float = 16.0, min_conf: float = 0.7
) -> list[Pick]:
    picks = []
    by_id = {e.id: e for e in catalog if not e.duplicate_of}
    for cid, clip in events.items():
        e = by_id.get(cid)
        if e is None or e.duration_s > max_clip_min * 60:
            continue
        good = []
        for s in clip["sessions"]:
            evs = s["events"]
            flags = set(evs[0]["flags"]) if evs else set()
            if "started_before_clip" in flags:
                continue
            cash = next(
                (
                    x
                    for x in evs
                    if x["kind"] == "cash_taken" and x["method"] == "hand_object" and x["confidence"] >= min_conf
                ),
                None,
            )
            card = next((x for x in evs if x["kind"] == "card_insert"), None)
            if cash and card and 15 <= cash["t"] - card["t"] <= 240 and s["t_leave"] - s["t_arrive"] < 600:
                good.append((s, card["t"], cash["t"]))
        if not good:
            continue
        s, card, cash = max(good, key=lambda g: g[2] - g[1])  # the clearest single customer
        others = [g for g in good if g[0] is not s and abs(g[1] - card) > 20]
        picks.append(Pick(e, s, card, cash, others[0][1] if others else None, e.monochrome))
    return picks


def write_manifest(
    picks: list[Pick],
    atm_ids: list[str],
    out: Path,
    source_prefix: str,
    ir_atm: str = "UDR0019",
    distractor_every: int = 3,
) -> list[dict]:
    """`source_prefix` is prepended to each catalog path (relative to the build root)."""
    rows = []
    normal = [a for a in atm_ids if a != ir_atm] or atm_ids
    k = 0
    for i, p in enumerate(sorted(picks, key=lambda p: (not p.monochrome, p.entry.path)), 1):
        if p.monochrome and ir_atm in atm_ids:
            atm = ir_atm
        else:
            atm = normal[k % len(normal)]
            k += 1
        s = p.session
        role = "distractor" if i % distractor_every == 0 else "primary"
        rows.append(
            {
                "clip_id": f"C{i:02d}",
                "source_file": f"{source_prefix}/{p.entry.path}",
                "atm_id": atm,
                "role": role,
                "person_id": f"P{i:02d}",
                "other_person_ids": f"P{i:02d}B" if p.other_card is not None else "",
                "txn_person_enter_sec": round(s["t_arrive"], 1),
                "txn_card_insert_sec": round(p.card, 1),
                "txn_cash_taken_sec": round(p.cash, 1),
                "txn_person_exit_sec": round(s["t_leave"], 1),
                "other_txn_card_insert_sec": round(p.other_card, 1) if p.other_card is not None else "",
                "occlusion": "none",
                "lighting": "night" if p.monochrome else "day",
                "consent_form_id": "",
                "notes": f"auto-drafted from detections (clip {p.entry.id}); verify times",
            }
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return rows
