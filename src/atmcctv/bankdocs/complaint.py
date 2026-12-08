"""Complaint brief (PS04 `04_cases/Vxx_complaint.md`).

    # Complaint V01: unauthorised ATM withdrawals
    **Complainant:** Ramesh Kumar (demo)  ·  **Card:** 4591XXXXXXXX2231  ·  **Reported:** 14-10-2026 18:41
    | Date & time (bank) | ATM ID | Location | Amount | RRN |
    |---|---|---|---|---|
    | 14-10-2026 13:22:36 | JPR0142 | MI Road, Jaipur | ₹10,000 | 628713004512 |
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

_FIELD = re.compile(r"\*\*(?P<k>[^*:]+):\*\*\s*(?P<v>[^·*]+)")


@dataclass
class ComplaintRow:
    t_bank: datetime | None
    atm_id: str
    location: str
    amount: float | None
    rrn: str


@dataclass
class Complaint:
    complaint_id: str
    complainant: str = ""
    card: str = ""
    reported: datetime | None = None
    rows: list[ComplaintRow] = field(default_factory=list)
    text: str = ""

    def to_json(self) -> dict:
        d = asdict(self)
        d.pop("text")
        d["reported"] = self.reported.isoformat() if self.reported else None
        d["rows"] = [{**asdict(r), "t_bank": r.t_bank.isoformat() if r.t_bank else None} for r in self.rows]
        return d


def _t(v: str) -> datetime | None:
    for fmt in ("%d-%m-%Y %H:%M:%S", "%d-%m-%Y %H:%M", "%d/%m/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(v.strip(), fmt)
        except ValueError:
            continue
    return None


def parse_complaint(text: str, complaint_id: str = "") -> Complaint:
    c = Complaint(complaint_id, text=text)
    m = re.search(r"Complaint\s+(?P<id>[A-Z]?\d+)", text)
    if m and not complaint_id:
        c.complaint_id = m["id"]
    for f in _FIELD.finditer(text):
        k, v = f["k"].strip().lower(), f["v"].strip()
        if k == "complainant":
            c.complainant = v
        elif k == "card":
            c.card = v
        elif k == "reported":
            c.reported = _t(v)
    for line in text.splitlines():
        cells = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(cells) < 5 or not re.match(r"\d", cells[0]):
            continue
        amt = re.sub(r"[^\d.]", "", cells[3])
        c.rows.append(ComplaintRow(_t(cells[0]), cells[1].upper(), cells[2], float(amt) if amt else None,
                                   re.sub(r"\D", "", cells[4])))
    return c


def load_complaint(path: str | Path) -> Complaint:
    p = Path(path)
    return parse_complaint(p.read_text(encoding="utf-8", errors="replace"), p.stem.split("_")[0])
