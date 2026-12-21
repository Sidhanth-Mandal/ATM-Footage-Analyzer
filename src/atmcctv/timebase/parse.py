"""Parsing DVR overlay timestamps from OCR text.

Overlays seen in PS04 footage (and produced by `build_ps04.py`):
    27/03/2026 14:22:49        27-03-2026 14:17:39        2026-10-12 17:12:12
    19-08-2026 Wed 17:13:44    09/23/2026 Wed 14:59:03    JPR0142  2026-10-14 11:22:35
    13-09-2026-Sn 10:01:29     21/10/2026 1T:18:36 (OCR confusion)

`parse_candidates` returns every valid interpretation (day-first and month-first for ambiguous dates),
because the date order is decided per clip from all reads together (`resolve_date_order`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

# Characters OCR commonly returns for digits in DVR fonts.
_DIGIT_FIX = str.maketrans(
    {
        "O": "0",
        "o": "0",
        "D": "0",
        "Q": "0",
        "U": "0",
        "I": "1",
        "l": "1",
        "|": "1",
        "i": "1",
        "T": "1",
        "J": "1",
        "!": "1",
        "S": "5",
        "s": "5",
        "B": "8",
        "Z": "2",
        "z": "2",
        "G": "6",
        "b": "6",
        "g": "9",
        "q": "9",
        "A": "4",
        "?": "7",
    }
)
_SEP = "-/.:"
_MONTHS = {
    m: i + 1 for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])
}


def fix_digits(text: str) -> str:
    """Map look-alike letters to digits where both neighbours are digits or separators (`1T:18` -> `11:18`).

    Weekday tokens (`Tue`, `Sn`) and AM/PM are left alone because they touch spaces or other letters.
    """
    out = list(text)

    def digitish(c: str) -> bool:
        return c.isdigit() or c in _SEP

    for i, c in enumerate(text):
        if c.isdigit() or c.translate(_DIGIT_FIX) == c:
            continue
        left = text[i - 1] if i else ""
        right = text[i + 1] if i + 1 < len(text) else ""
        if left and right and digitish(left) and digitish(right) and (left.isdigit() or right.isdigit()):
            out[i] = c.translate(_DIGIT_FIX)
    return "".join(out)


_TIME = r"(?P<H>\d{1,2})\s?[:.]\s?(?P<M>\d{2})\s?[:.]\s?(?P<S>\d{2})(?:\s*(?P<ap>[AaPp][Mm]))?"
_GAP = r"[^\d]{0,14}?"  # weekday tokens, spaces, '-' between date and time
PATTERNS = [
    ("YMD", re.compile(r"(?P<y>(?:19|20)\d{2})\s?[-/.]\s?(?P<a>\d{1,2})\s?[-/.]\s?(?P<b>\d{1,2})" + _GAP + _TIME)),
    (
        "XXY",
        re.compile(r"(?<!\d)(?P<a>\d{1,2})\s?[-/.]\s?(?P<b>\d{1,2})\s?[-/.]\s?(?P<y>(?:19|20)\d{2})" + _GAP + _TIME),
    ),
    ("XXy", re.compile(r"(?<!\d)(?P<a>\d{1,2})\s?[-/.]\s?(?P<b>\d{1,2})\s?[-/.]\s?(?P<y>\d{2})(?!\d)" + _GAP + _TIME)),
    (
        "DbY",
        re.compile(
            r"(?<!\d)(?P<a>\d{1,2})\s?[-/ ]\s?(?P<mon>[A-Za-z]{3})[a-z]*\s?[-/ ]\s?(?P<y>\d{2,4})" + _GAP + _TIME
        ),
    ),
]


@dataclass(frozen=True)
class Stamp:
    dt: datetime  # naive camera-clock time
    order: str  # "DMY" | "MDY" | "YMD" (how the date was read)
    span: tuple[int, int]  # character span in the normalised text
    text: str  # normalised text


def _mk(y: int, mo: int, d: int, H: int, M: int, S: int, ap: str | None) -> datetime | None:
    ap = (ap or "").upper()
    if ap == "PM" and H < 12:
        H += 12
    elif ap == "AM" and H == 12:
        H = 0
    try:
        return datetime(y, mo, d, H, M, S)
    except ValueError:
        return None


def parse_candidates(text: str) -> list[Stamp]:
    """All plausible timestamps in `text` (each date-order interpretation is its own candidate)."""
    t = fix_digits(text)
    out: list[Stamp] = []
    for kind, rx in PATTERNS:
        for m in rx.finditer(t):
            g = m.groupdict()
            H, M, S = int(g["H"]), int(g["M"]), int(g["S"])
            y = int(g["y"])
            if y < 100:
                y += 2000
            if kind == "YMD":
                d = _mk(y, int(g["a"]), int(g["b"]), H, M, S, g.get("ap"))
                if d:
                    out.append(Stamp(d, "YMD", m.span(), t))
            elif kind == "DbY":
                mo = _MONTHS.get(g["mon"][:3].lower())
                d = _mk(y, mo, int(g["a"]), H, M, S, g.get("ap")) if mo else None
                if d:
                    out.append(Stamp(d, "DMY", m.span(), t))
            else:
                a, b = int(g["a"]), int(g["b"])
                for order, (mo, dd) in (("DMY", (b, a)), ("MDY", (a, b))):
                    d = _mk(y, mo, dd, H, M, S, g.get("ap"))
                    if d:
                        out.append(Stamp(d, order, m.span(), t))
        if out:
            break  # first pattern family that matches wins (YMD before XXY before XXy)
    return out


def resolve_date_order(reads: list[list[Stamp]], hint: str | None = None) -> str:
    """Pick the date order for a clip.

    Reads that parse only one way decide it (`23/09/2026` is day-first, `09/23/2026` is month-first).
    If every read is ambiguous, use `hint` (ATM config) or the Indian default DMY.
    """
    forced = {"DMY": 0, "MDY": 0}
    for cands in reads:
        orders = {c.order for c in cands}
        if orders == {"DMY"}:
            forced["DMY"] += 1
        elif orders == {"MDY"}:
            forced["MDY"] += 1
        elif orders == {"YMD"}:
            return "YMD"
    if forced["DMY"] != forced["MDY"]:
        return "DMY" if forced["DMY"] > forced["MDY"] else "MDY"
    return hint or "DMY"


def pick(cands: list[Stamp], order: str) -> Stamp | None:
    for c in cands:
        if c.order == order or c.order == "YMD":
            return c
    return None


_TOD = re.compile(
    r"(?<!\d)(?P<H>[01]?\d|2[0-3])\s?:\s?(?P<M>[0-5]\d)\s?:\s?(?P<S>[0-5]\d)(?!\d)(?:\s*(?P<ap>[AaPp][Mm]))?"
)


def parse_time_of_day(text: str) -> tuple[int, int, int] | None:
    """HH:MM:SS anywhere in the text (colon-separated only, to avoid matching dates)."""
    m = _TOD.search(fix_digits(text))
    if not m:
        return None
    H, M, S = int(m["H"]), int(m["M"]), int(m["S"])
    ap = (m["ap"] or "").upper()
    if ap == "PM" and H < 12:
        H += 12
    elif ap == "AM" and H == 12:
        H = 0
    return H, M, S
