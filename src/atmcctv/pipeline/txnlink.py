"""Transaction linking: complaint / statement RRN -> EJ session -> bank time -> camera clock -> video second.

    docs = load_case_docs(folder)                     # atm_master.csv, *_EJ.txt, statements, complaints
    target = docs.find("628713004512")               # RRN (or STAN, or ATM + bank time)
    loc = locate(target, clock_map, offset_s, before_s=90, after_s=30)
    loc.t_card, loc.t_cash, loc.window                # seconds in the clip

Offsets come from `timebase.offset` (manual > solved > atm_master); the window absorbs the residual
uncertainty and is investigator-configurable.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from ..bankdocs.atm_master import AtmRecord, load_atm_master
from ..bankdocs.complaint import Complaint, load_complaint
from ..bankdocs.ej import EjOperation, EjSession, load_ej
from ..bankdocs.statement import StatementLine, load_statement
from ..timebase.clock import ClockMap, cam_epoch


@dataclass
class TxnTarget:
    """One bank transaction to find on camera (all times bank clock, naive)."""

    atm_id: str
    rrn: str | None
    stan: str | None
    opcode: str
    amount: float | None
    resp: str | None
    card: str | None
    t_start: datetime
    t_end: datetime | None
    t_card_inserted: datetime | None
    t_notes_taken: datetime | None
    t_response: datetime | None
    session: EjSession | None = None
    source: str = "ej"  # ej | statement | complaint | manual

    @property
    def anchor(self) -> datetime:
        """Best single bank time for the transaction: card insert, else response, else start."""
        return self.t_card_inserted or self.t_response or self.t_start

    def to_json(self) -> dict:
        d = asdict(self)
        d.pop("session")
        return {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in d.items()}


@dataclass
class CaseDocs:
    atms: dict[str, AtmRecord] = field(default_factory=dict)
    ej: dict[str, list[EjSession]] = field(default_factory=dict)  # atm_id -> sessions
    statements: dict[str, list[StatementLine]] = field(default_factory=dict)
    complaints: list[Complaint] = field(default_factory=list)

    def sessions(self, atm_id: str) -> list[EjSession]:
        return self.ej.get(atm_id.upper(), [])

    def _target(self, s: EjSession, op: EjOperation | None, source: str = "ej") -> TxnTarget:
        return TxnTarget(
            s.atm_id or "",
            op.rrn if op else None,
            op.stan if op else None,
            op.opcode if op else "SESSION",
            op.amount if op else None,
            op.resp if op else None,
            s.card_number,
            s.t_start,
            s.t_end,
            s.card_inserted,
            s.notes_taken,
            op.t_response if op else None,
            s,
            source,
        )

    def find(self, ref: str) -> TxnTarget | None:
        """Look up by RRN (12 digits) or STAN (6 digits) across all journals."""
        ref = re.sub(r"\D", "", ref)
        for sessions in self.ej.values():
            for s in sessions:
                for op in s.operations:
                    if ref and (
                        op.rrn == ref or (len(ref) <= 6 and op.stan and op.stan.lstrip("0") == ref.lstrip("0"))
                    ):
                        return self._target(s, op)
        # not in any journal: fall back to the statement line (time = posting time, less precise)
        for lines in self.statements.values():
            for ln in lines:
                if ln.is_atm_withdrawal and ln.ref_no == ref and ln.t:
                    return TxnTarget(
                        ln.atm_id or "",
                        ref,
                        ln.stan,
                        "CASH WITHDRAWAL",
                        ln.debit,
                        "00",
                        None,
                        ln.t - timedelta(seconds=30),
                        ln.t + timedelta(seconds=30),
                        None,
                        None,
                        ln.t,
                        None,
                        "statement",
                    )
        return None

    def near(self, atm_id: str, t_bank: datetime, tol_s: float = 120.0) -> list[TxnTarget]:
        """EJ operations at an ATM within `tol_s` of a bank time (for 'I only know the time' cases)."""
        out = []
        for s in self.sessions(atm_id):
            if abs((s.t_start - t_bank).total_seconds()) <= tol_s or (s.t_end and s.t_start <= t_bank <= s.t_end):
                ops = [o for o in s.operations if "WITHDRAW" in o.opcode] or s.operations or [None]
                out.extend(self._target(s, o) for o in ops)
        return sorted(out, key=lambda x: abs((x.anchor - t_bank).total_seconds()))

    def disputed(self) -> list[tuple[Complaint, TxnTarget | None]]:
        """Every complaint row resolved against the journals."""
        out = []
        for c in self.complaints:
            for r in c.rows:
                out.append((c, self.find(r.rrn) if r.rrn else None))
        return out


def load_case_docs(*folders: str | Path, date_order: str = "DMY") -> CaseDocs:
    """Collect PS04-style documents from one or more folders (recursively)."""
    d = CaseDocs()
    for folder in folders:
        root = Path(folder)
        for p in root.rglob("atm_master*.csv"):
            d.atms.update(load_atm_master(p))
        for p in root.rglob("*.txt"):
            if "_EJ" in p.stem.upper() or p.parent.name.lower() in ("atm_ej", "ej"):
                for s in load_ej(p, date_order):
                    d.ej.setdefault((s.atm_id or p.stem.split("_")[0]).upper(), []).append(s)
        for p in root.rglob("*.csv"):
            if "statement" in p.stem.lower() or p.parent.name.lower() == "victim_statements":
                d.statements[p.stem] = load_statement(p)
        for p in root.rglob("*complaint*.md"):
            d.complaints.append(load_complaint(p))
    for v in d.ej.values():
        v.sort(key=lambda s: s.t_start)
    return d


@dataclass
class ClipLocation:
    """Where a transaction falls inside one clip (video seconds)."""

    in_clip: bool
    offset_s: float
    window: tuple[float, float] | None  # search window, clipped to the clip
    t_anchor: float | None  # anchor bank time mapped into the clip
    t_card: float | None
    t_cash: float | None
    t_start: float | None
    t_end: float | None
    camera_time: str | None  # anchor in camera-clock time (what the overlay shows)
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        return asdict(self)


def locate(
    target: TxnTarget,
    cm: ClockMap,
    offset_s: float,
    before_s: float = 90.0,
    after_s: float = 30.0,
    duration_s: float | None = None,
) -> ClipLocation:
    def to_t(t: datetime | None) -> float | None:
        return cm.t_of(cam_epoch(t) + offset_s) if t else None

    anchor_cam = cam_epoch(target.anchor) + offset_s
    t_anchor = cm.t_of(anchor_cam)
    lo, hi = cm.span
    notes = []
    if t_anchor is None:
        # outside the clip: report how far, so the investigator knows which clip / offset to try
        gap = lo - anchor_cam if anchor_cam < lo else anchor_cam - hi
        notes.append(
            f"transaction is {gap:.0f} s {'before' if anchor_cam < lo else 'after'} this clip "
            f"(camera clock {datetime.utcfromtimestamp(lo):%H:%M:%S}-{datetime.utcfromtimestamp(hi):%H:%M:%S})"
        )
        return ClipLocation(
            False,
            offset_s,
            None,
            None,
            None,
            None,
            None,
            None,
            datetime.utcfromtimestamp(anchor_cam).isoformat(),
            notes,
        )
    t0 = t_anchor - before_s
    t1 = t_anchor + after_s
    end = duration_s if duration_s is not None else max(s.t_to for s in cm.segments)
    if t0 < 0 or t1 > end:
        notes.append("search window clipped to the clip boundaries")
    return ClipLocation(
        True,
        offset_s,
        (max(0.0, t0), min(end, t1)),
        t_anchor,
        to_t(target.t_card_inserted),
        to_t(target.t_notes_taken),
        to_t(target.t_start),
        to_t(target.t_end),
        datetime.utcfromtimestamp(anchor_cam).isoformat(),
        notes,
    )


def atm_for_clip(file_name: str, clock_prefix: str, atms: dict[str, AtmRecord]) -> str | None:
    """Identify the ATM a clip belongs to from its overlay label or file name."""
    hay = (clock_prefix + " " + file_name).upper().replace(" ", "")
    for a in sorted(atms, key=len, reverse=True):
        if a.upper() in hay:
            return a
    return None
