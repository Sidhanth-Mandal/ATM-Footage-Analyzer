"""`atm_master.csv` (PS04 `01_reference/`): one row per ATM with camera and DVR facts."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class AtmRecord:
    atm_id: str
    bank: str = ""
    location: str = ""
    district: str = ""
    lat: float | None = None
    lon: float | None = None
    camera_position: str = ""
    camera_resolution: str = ""
    dvr_make_model: str = ""
    export_profile: str = ""
    clock_offset_s: float | None = None  # camera clock - bank clock, seconds (None = unknown)
    timezone_note: str = ""
    notes: str = ""

    def to_json(self) -> dict:
        return asdict(self)


def _f(v: str | None) -> float | None:
    v = (v or "").strip().replace("+", "")
    try:
        return float(v) if v else None
    except ValueError:
        return None


def load_atm_master(path: str | Path) -> dict[str, AtmRecord]:
    """Parse the CSV; unknown columns are ignored, missing ones get defaults."""
    out: dict[str, AtmRecord] = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            r = {(k or "").strip().lower(): (v or "").strip() for k, v in r.items()}
            atm = r.get("atm_id")
            if not atm:
                continue
            out[atm] = AtmRecord(
                atm_id=atm,
                bank=r.get("bank", ""),
                location=r.get("location", ""),
                district=r.get("district", ""),
                lat=_f(r.get("lat")),
                lon=_f(r.get("long") or r.get("lon")),
                camera_position=r.get("camera_position", ""),
                camera_resolution=r.get("camera_resolution", ""),
                dvr_make_model=r.get("dvr_make_model", ""),
                export_profile=r.get("dvr_export_profile", ""),
                clock_offset_s=_f(r.get("camera_clock_offset_sec")),
                timezone_note=r.get("timezone_note", ""),
                notes=r.get("notes", ""),
            )
    return out
