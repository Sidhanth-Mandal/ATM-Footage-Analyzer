"""Bank statement CSV (PS04 `victim_statements/*.csv`, `bank_statement_FORMAT_SAMPLE.csv`).

Columns: Txn Date, Value Date, Description, Ref No./Cheque No., Debit, Credit, Balance.
ATM withdrawals look like `ATM WDL/JPR0317/VAISHALI NAGAR JAIPUR/STAN 018822`; the Ref No. is the RRN.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

_ATM_WDL = re.compile(
    r"ATM\s*(?:WDL|CASH|WITHDRAWAL)\s*/\s*(?P<atm>[A-Z0-9]+)\s*/\s*(?P<loc>[^/]*?)\s*"
    r"(?:/\s*STAN\s*(?P<stan>\d+))?\s*$",
    re.I,
)


@dataclass
class StatementLine:
    t: datetime | None
    description: str
    ref_no: str
    debit: float | None
    credit: float | None
    balance: float | None
    is_atm_withdrawal: bool = False
    atm_id: str | None = None
    location: str | None = None
    stan: str | None = None

    @property
    def rrn(self) -> str | None:
        return self.ref_no if self.is_atm_withdrawal else None

    def to_json(self) -> dict:
        d = asdict(self)
        d["t"] = self.t.isoformat() if self.t else None
        return d


def _num(v: str | None) -> float | None:
    v = (v or "").replace(",", "").strip()
    try:
        return float(v) if v else None
    except ValueError:
        return None


def _time(v: str) -> datetime | None:
    v = (v or "").strip()
    for fmt in (
        "%d-%m-%Y %H:%M:%S",
        "%d/%m/%Y %H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%d-%m-%Y %H:%M",
        "%d/%m/%Y %H:%M",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%Y-%m-%d",
    ):
        try:
            return datetime.strptime(v, fmt)
        except ValueError:
            continue
    return None


def parse_statement(text: str) -> list[StatementLine]:
    rows = list(csv.DictReader(io.StringIO(text.lstrip("\ufeff"))))
    out = []
    for r in rows:
        r = {(k or "").strip().lower(): (v or "").strip() for k, v in r.items()}
        desc = r.get("description", "")
        ref = r.get("ref no./cheque no.") or r.get("ref no") or r.get("reference") or ""
        m = _ATM_WDL.search(desc)
        out.append(
            StatementLine(
                _time(r.get("txn date", "")),
                desc,
                ref,
                _num(r.get("debit")),
                _num(r.get("credit")),
                _num(r.get("balance")),
                bool(m),
                m["atm"].upper() if m else None,
                m["loc"].strip() if m else None,
                m["stan"] if m else None,
            )
        )
    return out


def load_statement(path: str | Path) -> list[StatementLine]:
    return parse_statement(Path(path).read_text(encoding="utf-8-sig", errors="replace"))
