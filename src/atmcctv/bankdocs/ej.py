"""ATM electronic journal (EJ) parser.

Handles the PS04 layout (`00_format_samples/ej_journal_FORMAT_SAMPLE.txt`, written by `build_ps04.py`)
and tolerates common NCR / Diebold / Hitachi variations: other date orders, `CARD ENTERED`,
`PIN ENTRY`, `CASH PRESENTED`, `CASH TAKEN`, missing START/END markers, several ATMs per file.

A session runs from TRANSACTION START (or the first CARD INSERTED) to TRANSACTION END (or CARD TAKEN /
the next START). Inside it, each OPCODE line opens an operation and the next STAN/RRN/RESP line closes it.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

_TS = re.compile(r"^\s*(?P<d>\d{1,4}[/.-]\d{1,2}[/.-]\d{2,4})\s+(?P<t>\d{1,2}:\d{2}:\d{2})\s+(?P<msg>.*?)\s*$")
_ATM = re.compile(r"ATM\s*(?:ID)?\s*[:#]?\s*(?P<id>[A-Z0-9]{4,16})", re.I)
_STAN = re.compile(r"STAN\s*[:#]?\s*(?P<v>\d+)", re.I)
_RRN = re.compile(r"RRN\s*[:#]?\s*(?P<v>\d{6,16})", re.I)
_RESP = re.compile(r"RESP(?:ONSE)?(?:\s*CODE)?\s*[:#]?\s*(?P<v>[0-9A-Z]{2})\b(?:\s*\((?P<txt>[^)]*)\))?", re.I)
_AMOUNT = re.compile(r"AMOUNT\s*[:#]?\s*(?:RS\.?|INR|₹)?\s*(?P<v>[\d,]+(?:\.\d{1,2})?)", re.I)
_OPCODE = re.compile(r"OPCODE\s*[:#]?\s*(?P<v>[A-Z][A-Z /]+?)(?:\s{2,}|\s+AMOUNT|$)", re.I)
_CARD = re.compile(r"CARD\s*(?:NUMBER|NO\.?)\s*[:#]?\s*(?P<v>[0-9X*]{10,19})", re.I)
_NOTES = re.compile(r"TYPE\d\((?P<den>\d+)\)\s*x\s*(?P<n>\d+)", re.I)

RESP_TEXT = {
    "00": "approved",
    "51": "insufficient funds",
    "55": "incorrect PIN",
    "61": "exceeds limit",
    "75": "PIN tries exceeded",
    "91": "issuer unavailable",
    "05": "do not honour",
}


@dataclass
class EjOperation:
    opcode: str  # CASH WITHDRAWAL | BALANCE ENQUIRY | ...
    t_request: datetime
    amount: float | None = None
    t_response: datetime | None = None
    stan: str | None = None
    rrn: str | None = None
    resp: str | None = None
    resp_text: str | None = None

    @property
    def approved(self) -> bool:
        return self.resp == "00"


@dataclass
class EjSession:
    atm_id: str | None
    t_start: datetime
    t_end: datetime | None = None
    card_inserted: datetime | None = None
    card_number: str | None = None  # masked
    pin_entered: datetime | None = None
    notes_presented: datetime | None = None
    notes_taken: datetime | None = None
    card_taken: datetime | None = None
    notes: list[tuple[int, int]] = field(default_factory=list)  # (denomination, count)
    operations: list[EjOperation] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)

    @property
    def rrns(self) -> list[str]:
        return [o.rrn for o in self.operations if o.rrn]

    @property
    def withdrawal(self) -> EjOperation | None:
        return next((o for o in self.operations if "WITHDRAW" in o.opcode and o.approved), None)

    def events(self) -> list[tuple[str, datetime]]:
        """Timed physical events (bank clock) usable for aligning with video."""
        ev = [
            ("transaction_start", self.t_start),
            ("card_inserted", self.card_inserted),
            ("pin_entered", self.pin_entered),
            ("notes_presented", self.notes_presented),
            ("notes_taken", self.notes_taken),
            ("card_taken", self.card_taken),
            ("transaction_end", self.t_end),
        ]
        return [(k, t) for k, t in ev if t is not None]

    def to_json(self) -> dict:
        d = asdict(self)
        d.pop("lines")
        return {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in d.items()} | {
            "operations": [
                {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in asdict(o).items()}
                for o in self.operations
            ]
        }


def _dt(d: str, t: str, date_order: str) -> datetime | None:
    parts = re.split(r"[/.-]", d)
    try:
        if len(parts[0]) == 4:
            y, m, dd = map(int, parts)
        else:
            a, b, y = map(int, parts)
            y += 2000 if y < 100 else 0
            m, dd = (b, a) if date_order == "DMY" else (a, b)
        H, M, S = map(int, t.split(":"))
        return datetime(y, m, dd, H, M, S)
    except ValueError:
        return None


def parse_ej(text: str, date_order: str = "DMY", default_atm: str | None = None) -> list[EjSession]:
    sessions: list[EjSession] = []
    atm = default_atm
    cur: EjSession | None = None
    op: EjOperation | None = None

    def close(t_end: datetime | None = None):
        nonlocal cur, op
        if cur is not None:
            if t_end and cur.t_end is None:
                cur.t_end = t_end
            sessions.append(cur)
        cur, op = None, None

    for line in text.splitlines():
        m = _TS.match(line)
        if not m:
            ma = _ATM.search(line)
            if ma and ("***" in line or line.strip().upper().startswith("ATM")):
                close()
                atm = ma["id"].upper()
            continue
        t = _dt(m["d"], m["t"], date_order)
        if t is None:
            continue
        msg = m["msg"].upper()
        if "TRANSACTION START" in msg or ("CARD INSERTED" in msg or "CARD ENTERED" in msg) and cur is None:
            close()
            cur = EjSession(atm, t)
        if cur is None:
            cur = EjSession(atm, t)
        cur.lines.append(line.rstrip())
        if "CARD INSERTED" in msg or "CARD ENTERED" in msg:
            cur.card_inserted = cur.card_inserted or t
        if mc := _CARD.search(msg):
            cur.card_number = mc["v"]
        if "PIN ENTERED" in msg or "PIN ENTRY" in msg:
            cur.pin_entered = cur.pin_entered or t
        if mo := _OPCODE.search(msg):
            amt = _AMOUNT.search(msg)
            op = EjOperation(mo["v"].strip(), t, float(amt["v"].replace(",", "")) if amt else None)
            cur.operations.append(op)
        if (ms := _STAN.search(msg)) or _RRN.search(msg):
            if op is None or op.t_response is not None:
                op = EjOperation("UNKNOWN", t)
                cur.operations.append(op)
            op.t_response = t
            op.stan = ms["v"] if ms else op.stan
            if mr := _RRN.search(msg):
                op.rrn = mr["v"]
            if mp := _RESP.search(msg):
                op.resp = mp["v"]
                op.resp_text = (mp["txt"] or RESP_TEXT.get(mp["v"], "")).strip().lower() or None
        if "NOTES PRESENTED" in msg or "CASH PRESENTED" in msg:
            cur.notes_presented = t
            cur.notes = [(int(n["den"]), int(n["n"])) for n in _NOTES.finditer(msg)]
        if "NOTES TAKEN" in msg or "CASH TAKEN" in msg:
            cur.notes_taken = t
        if "CARD TAKEN" in msg or "CARD EJECTED" in msg or "CARD RETURNED" in msg:
            cur.card_taken = t
        if "TRANSACTION END" in msg:
            close(t)
    close()
    return sessions


def load_ej(path: str | Path, date_order: str = "DMY") -> list[EjSession]:
    p = Path(path)
    default_atm = p.stem.split("_")[0].upper() if "_EJ" in p.stem.upper() else None
    return parse_ej(p.read_text(encoding="utf-8", errors="replace"), date_order, default_atm)
