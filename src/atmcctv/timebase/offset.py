"""Camera-clock vs bank-clock offset: camera_time = bank_time + offset.

Sources, in order of trust:
1. `manual`: set by the investigator.
2. `solved`: estimated from the footage itself by matching EJ events to what the video shows.
3. `atm_master`: the value in the ATM master list (DVR clocks drift, so this is a prior, not a fact).

The solver (Gemini report "EJ-to-CCTV drift solver") scores every candidate offset on a 0.5 s grid
over +-`search_s` (default 4000 s, which covers a one-hour time-zone error such as UDR0019 +3600 s):

    score(offset) = sum over EJ sessions inside the clip of
        w_cash * K(notes_taken + offset - nearest detected cash_taken, sigma_cash)
      + w_card * K(card_inserted + offset - nearest detected card_insert, sigma_card)
      + w_occ  * fraction of [start, end] + offset covered by a person at the terminal

K is a Gaussian kernel. EJ transactions whose shifted time is outside the clip add nothing (journals
contain customers who are not in this clip), so unrelated transactions cannot pull the estimate.
`NOTES TAKEN` is the sharpest anchor: it is logged when the dispenser shutter senses the notes leave.
`CARD INSERTED` is logged when the reader accepts the card, a few seconds after the hand reaches it.

The result carries the full score profile, the runner-up peak and a margin so the UI can show how
certain the estimate is; the investigator always confirms it.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime

import numpy as np

from .clock import cam_epoch


@dataclass
class VideoEvidence:
    """Camera-clock times (epoch s) observed in one clip."""
    span: tuple[float, float]                         # camera-clock start / end of the clip
    card_insert: list[float] = field(default_factory=list)
    cash_taken: list[float] = field(default_factory=list)
    occupied: list[tuple[float, float]] = field(default_factory=list)   # person at the terminal


@dataclass
class EjEvidence:
    """Bank-clock times (epoch s) of one EJ session."""
    start: float
    end: float
    card_inserted: float | None = None
    notes_taken: float | None = None
    ref: str = ""                                    # RRN(s), for reporting matches


@dataclass
class SolverParams:
    search_s: float = 4000.0
    step_s: float = 0.5
    sigma_cash: float = 3.0
    sigma_card: float = 8.0
    w_cash: float = 1.0
    w_card: float = 0.5
    w_occ: float = 0.3
    exclusion_s: float = 45.0      # runner-up peak must be at least this far from the best one


@dataclass
class OffsetEstimate:
    offset_s: float | None
    method: str                    # solved | atm_master | manual | none
    score: float = 0.0
    runner_up_s: float | None = None
    runner_up_score: float = 0.0
    margin: float = 0.0            # (best - runner_up) / best, 0..1
    n_ej_in_clip: int = 0
    matches: list[dict] = field(default_factory=list)
    prior_s: float | None = None
    profile: list[tuple[float, float]] = field(default_factory=list)   # (offset, score), downsampled
    notes: list[str] = field(default_factory=list)

    @property
    def confidence(self) -> str:
        if self.method != "solved" or self.offset_s is None:
            return "n/a"
        if self.score >= 1.5 and self.margin >= 0.35:
            return "high"
        if self.score >= 0.8 and self.margin >= 0.2:
            return "medium"
        return "low"

    def to_json(self) -> dict:
        d = asdict(self)
        d["confidence"] = self.confidence
        return d


def ej_evidence(sessions) -> list[EjEvidence]:
    """From `bankdocs.ej.EjSession` objects (naive bank-time datetimes)."""
    out = []
    for s in sessions:
        e = lambda t: cam_epoch(t) if isinstance(t, datetime) else None   # noqa: E731 (same naive->epoch rule)
        out.append(EjEvidence(e(s.t_start), e(s.t_end or s.card_taken or s.t_start), e(s.card_inserted),
                              e(s.notes_taken), ",".join(s.rrns)))
    return out


def _kernel(shifted: np.ndarray, obs: np.ndarray, sigma: float) -> np.ndarray:
    """For each shifted time (n_offsets,), Gaussian of the distance to the nearest observation."""
    if obs.size == 0:
        return np.zeros_like(shifted)
    obs = np.sort(obs)
    i = np.clip(np.searchsorted(obs, shifted), 1, len(obs) - 1) if len(obs) > 1 else np.zeros(len(shifted), int)
    d = np.abs(shifted - obs[i])
    if len(obs) > 1:
        d = np.minimum(d, np.abs(shifted - obs[i - 1]))
    return np.exp(-0.5 * (d / sigma) ** 2)


def _coverage(a: np.ndarray, b: np.ndarray, intervals: list[tuple[float, float]]) -> np.ndarray:
    """Fraction of each [a_k, b_k] covered by the union of intervals."""
    cov = np.zeros_like(a)
    for s, e in intervals:
        cov += np.clip(np.minimum(b, e) - np.maximum(a, s), 0, None)
    return np.clip(cov / np.maximum(b - a, 1.0), 0, 1)


def solve_offset(ej: list[EjEvidence], video: list[VideoEvidence], prior_s: float | None = None,
                 p: SolverParams | None = None) -> OffsetEstimate:
    """Estimate camera - bank offset from one or more clips of the same camera."""
    p = p or SolverParams()
    centre = 0.0
    offs = np.arange(centre - p.search_s, centre + p.search_s + p.step_s, p.step_s)
    score = np.zeros_like(offs)
    for v in video:
        lo, hi = v.span
        cash = np.asarray(v.cash_taken, np.float64)
        card = np.asarray(v.card_insert, np.float64)
        for s in ej:
            # which offsets put this EJ session inside the clip?
            inside = (s.start + offs <= hi) & (s.end + offs >= lo)
            if not inside.any():
                continue
            if s.notes_taken is not None and cash.size:
                score += inside * p.w_cash * _kernel(s.notes_taken + offs, cash, p.sigma_cash)
            if s.card_inserted is not None and card.size:
                score += inside * p.w_card * _kernel(s.card_inserted + offs, card, p.sigma_card)
            if v.occupied:
                score += inside * p.w_occ * _coverage(s.start + offs, s.end + offs, v.occupied)
    est = OffsetEstimate(None, "none", prior_s=prior_s)
    if score.max() <= 1e-6:
        if prior_s is not None:
            est.offset_s, est.method = prior_s, "atm_master"
            est.notes.append("no EJ event could be matched to the footage; using the ATM master offset")
        else:
            est.notes.append("no EJ event could be matched to the footage and no prior offset is known")
        return est
    k = int(np.argmax(score))
    best = float(offs[k])
    far = np.abs(offs - best) >= p.exclusion_s
    k2 = int(np.argmax(np.where(far, score, -1)))
    est.offset_s, est.method, est.score = best, "solved", float(score[k])
    est.runner_up_s, est.runner_up_score = float(offs[k2]), float(score[k2])
    est.margin = float((score[k] - score[k2]) / score[k]) if score[k] > 0 else 0.0
    # downsampled profile for plotting (max-pool to ~800 points)
    n = max(1, len(offs) // 800)
    est.profile = [(float(offs[i]), float(score[i:i + n].max())) for i in range(0, len(offs), n)]
    # report what matched at the chosen offset
    for v in video:
        lo, hi = v.span
        for s in ej:
            if not (s.start + best <= hi and s.end + best >= lo):
                continue
            est.n_ej_in_clip += 1
            m = {"ref": s.ref, "ej_start_cam": s.start + best}
            if s.notes_taken is not None and v.cash_taken:
                d = min(v.cash_taken, key=lambda c: abs(c - (s.notes_taken + best)))
                m["cash_residual_s"] = round(d - (s.notes_taken + best), 2)
            if s.card_inserted is not None and v.card_insert:
                d = min(v.card_insert, key=lambda c: abs(c - (s.card_inserted + best)))
                m["card_residual_s"] = round(d - (s.card_inserted + best), 2)
            est.matches.append(m)
    if prior_s is not None:
        est.notes.append(f"ATM master offset {prior_s:+.0f} s; solved {best:+.1f} s "
                         f"(difference {best - prior_s:+.1f} s)")
    return est
