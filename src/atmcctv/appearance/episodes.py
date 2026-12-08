"""Episode (presence window) behaviour: pose/proximity telemetry, Qwen3-VL multi-frame audit, risk fusion.

Telemetry is computed from the coarse-pass tracks (boxes + 17 COCO keypoints at coarse.sample_fps), so it costs
no decoding. Risk fusion follows the teammate v5 calibration: single cues stay low unless corroborated by the
multi-frame audit or by sustained telemetry.
"""

from __future__ import annotations

import numpy as np

from ..core.types import PersonTrack
from . import vocab as V


def _iou(a, b) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return float(inter / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter))


def track_kinematics(t: PersonTrack, cfg) -> tuple[float, list[str]]:
    """(hands-near-head ratio, flags) for one person track."""
    hits = n = 0
    for s in t.samples:
        k = s.kpts
        if k is None or len(k) < 17:
            continue
        bh = max(1.0, float(s.bbox[3] - s.bbox[1]))
        head = [k[i] for i in range(5) if k[i][2] >= 0.3]
        wr = [k[i] for i in (9, 10) if k[i][2] >= 0.3]
        if not head:
            continue
        n += 1
        hx, hy = float(np.mean([p[0] for p in head])), float(np.mean([p[1] for p in head]))
        if any(abs(w[0] - hx) < 0.35 * bh and abs(w[1] - hy) < 0.28 * bh for w in wr):
            hits += 1
    ratio = hits / max(1, n)
    flags = []
    b = cfg.get("behaviour", {}) or {}
    if t.duration >= float(b.get("dwell_critical_s", 240)):
        flags.append("CRITICAL_EXTENDED_DWELL")
    elif t.duration >= float(b.get("dwell_warn_s", 150)):
        flags.append("EXTENDED_DWELL_TIME")
    if ratio >= 0.35 and n >= 4:
        flags.append("FREQUENT_HAND_NEAR_HEAD")
    return round(ratio, 3), flags


def crouch_ratio(t: PersonTrack) -> float:
    """Fraction of samples whose box is less than 1.15x as tall as wide (crouching or bent over the machine).

    Descriptive only: it does not raise a flag or change the risk score (teammate v5 behaviour).
    """
    if not t.samples:
        return 0.0
    hits = 0
    for s in t.samples:
        bw = max(1.0, float(s.bbox[2] - s.bbox[0]))
        bh = max(1.0, float(s.bbox[3] - s.bbox[1]))
        if bh / bw < 1.15:
            hits += 1
    return round(hits / len(t.samples), 3)


def _near(s, cam: str, W: int, H: int, rois: dict, cfg) -> bool:
    """Near the machine: the ATM-zone ROI when drawn, else a tall box (same rule as fascia linking)."""
    from ..core.linking import near

    if rois.get("atm_zone") or cam == "fascia":
        return near(s, cam, W, H, rois, cfg)
    return float(s.bbox[3] - s.bbox[1]) >= float(cfg.linking.near_h_frac) * H


def telemetry(
    tracks: list[PersonTrack],
    w0: float,
    w1: float,
    fps: float,
    cfg,
    W: int = 0,
    H: int = 0,
    rois: dict | None = None,
    cam: str = "fascia",
) -> dict:
    """Crowding / close-proximity / dwell telemetry for the person tracks inside [w0, w1].

    Pairs only count when one person is near the machine and the other is at a similar depth (box at least half
    as tall), so passers-by seen through the glass door or far behind do not count as crowding.
    """
    b = cfg.get("behaviour", {}) or {}
    surf = float(b.get("shoulder_surf_dist_ratio", 1.15))
    crowd_min = float(b.get("crowding_min_s", 3.0))
    rois = rois or {}
    inside = [t for t in tracks if t.source == "person" and t.t_end >= w0 and t.t_start <= w1]
    by_t: dict[float, list[tuple[int, np.ndarray, bool]]] = {}
    for t in inside:
        for s in t.samples:
            if w0 <= s.pts <= w1:
                nr = _near(s, cam, W, H, rois, cfg) if H else True
                by_t.setdefault(round(s.pts, 2), []).append((t.track_id, s.bbox, nr))
    dt = 1.0 / max(fps, 1e-6)
    max_ppl = max((len(v) for v in by_t.values()), default=0)
    multi = 0.0
    min_ratio = 9.99
    # Per PAIR of people: time spent together and time spent close together. Passers-by in a busy lobby add up
    # to a lot of "two people visible" time, but no single pair stays together for long.
    together: dict[tuple[int, int], float] = {}
    close: dict[tuple[int, int], float] = {}
    for _, dets in sorted(by_t.items()):
        if len(dets) < 2:
            continue
        multi += dt
        med_h = float(np.median([bb[3] - bb[1] for _, bb, _ in dets]))
        for i in range(len(dets)):
            for j in range(i + 1, len(dets)):
                (ti, bi, ni), (tj, bj, nj) = dets[i], dets[j]
                if _iou(bi, bj) > 0.40:  # duplicate boxes on one person
                    continue
                hi, hj = float(bi[3] - bi[1]), float(bj[3] - bj[1])
                if not (ni or nj) or min(hi, hj) < 0.5 * max(hi, hj):
                    continue
                key = (min(ti, tj), max(ti, tj))
                together[key] = together.get(key, 0.0) + dt
                ci = ((bi[0] + bi[2]) / 2, (bi[1] + bi[3]) / 2)
                cj = ((bj[0] + bj[2]) / 2, (bj[1] + bj[3]) / 2)
                r = float(np.hypot(ci[0] - cj[0], ci[1] - cj[1]) / max(med_h, 1.0))
                min_ratio = min(min_ratio, r)
                if r <= surf:
                    close[key] = close.get(key, 0.0) + dt
    pair_close = max(close.values(), default=0.0)
    pair_together = max(together.values(), default=0.0)
    per_track = {}
    flags: set[str] = set()
    for t in inside:
        r, f = track_kinematics(t, cfg)
        per_track[t.track_id] = {
            "hands_near_head": r,
            "crouch_ratio": crouch_ratio(t),
            "flags": f,
            "dwell_s": round(t.duration, 1),
        }
        flags.update(f)
    if pair_together >= crowd_min and max_ppl >= 2:
        flags.add("MULTI_PERSON_CROWDING")
    if pair_close >= crowd_min:
        flags.add("SHOULDER_SURFING_PROXIMITY")
    return {
        "n_tracks": len(inside),
        "max_simultaneous_people": int(max_ppl),
        "multi_person_duration_s": round(multi, 1),
        "pair_together_s": round(pair_together, 1),
        "close_proximity_duration_s": round(pair_close, 1),
        "min_pair_dist_ratio": round(min_ratio, 3),
        "max_dwell_s": round(max((t.duration for t in inside), default=0.0), 1),
        "kinematic_flags": sorted(flags),
        "tracks": per_track,
    }


def audit_request(
    snapshots: list, ep_label: str, duration: float, spectral: str, tel: dict, tamper: list[dict], subjects: list[str]
) -> list[dict]:
    from ..vlm import image_part

    content = [image_part(im, 512) for im in snapshots[:4]]
    tel_s = (
        f"max_simultaneous_people={tel.get('max_simultaneous_people')}, "
        f"longest_two_people_together_sec={tel.get('pair_together_s')}, "
        f"close_proximity_sec={tel.get('close_proximity_duration_s')}, "
        f"min_dist_ratio={tel.get('min_pair_dist_ratio')}, max_dwell_sec={tel.get('max_dwell_s')}, "
        f"kinematic_flags={tel.get('kinematic_flags')}, tamper_events={[t.get('reason') for t in tamper]}"
    )
    subj = "; ".join(subjects[:4]) or "none described"
    content.append(
        {
            "type": "text",
            "text": (
                f"Episode {ep_label} | duration={duration:.1f}s | mode={spectral}. The {len(content)} images are in time "
                f"order. Kinematic & track telemetry: {tel_s}. People seen: {subj}. Examine the frames for any suspicious "
                "ATM transaction or behaviour (helmet/mask/face wrap concealment, shoulder surfing/PIN peeking, "
                "multi-person coercion, skimming/tampering at card slot or camera, prolonged non-transaction loitering, "
                "weapons/tools). Return the JSON object."
            ),
        }
    )
    return content


def normalise_audit(v: dict | None) -> dict | None:
    if not v:
        return None
    try:
        score = int(float(v.get("suspicion_score") or 0))
    except (TypeError, ValueError):
        score = 0
    cats = v.get("suspicion_categories") or []
    if isinstance(cats, str):
        cats = [cats]
    tx = v.get("transaction_behavior")
    lvl = v.get("risk_level")
    return {
        "is_suspicious": bool(v.get("is_suspicious")),
        "suspicion_score": max(0, min(100, score)),
        "risk_level": lvl if lvl in ("normal", "low", "medium", "high", "critical") else None,
        "suspicion_categories": [c for c in cats if c in V.SUSPICION_CATEGORIES],
        "transaction_behavior": tx if tx in V.TX_BEHAVIOUR else "unclear",
        "reasoning": str(v.get("reasoning") or "")[:400],
    }


def fuse(t0: float, t1: float, tel: dict, profiles: list[dict], tamper: list[dict], audit: dict | None) -> dict:
    """Calibrated risk score (0-100), level, categories and reasons for one episode.

    profiles: [{track_no, attrs}] for the people in the episode.
    """
    cats: set[str] = set()
    kin = list(tel.get("kinematic_flags") or [])
    rule = 0
    reasons: list[str] = []
    vs = int(audit.get("suspicion_score") or 0) if audit else 0
    tx = (audit.get("transaction_behavior") or "unclear") if audit else "unclear"
    vcats = {c for c in (audit.get("suspicion_categories") or []) if c and c != "none"} if audit else set()
    vreason = (audit.get("reasoning") or "").strip() if audit else ""

    ep_tamper = [t for t in tamper if not (t["t_end"] < t0 or t["t_start"] > t1)]
    if ep_tamper:
        cats.add("camera_obstruction")
        rule = max(rule, 85)
        reasons.append(
            f"Camera obstruction ({ep_tamper[0]['reason']} {ep_tamper[0]['t_start']:.1f}-{ep_tamper[0]['t_end']:.1f}s)"
        )
    close_s = float(tel.get("close_proximity_duration_s") or 0)  # longest close time of one pair
    multi_s = float(tel.get("pair_together_s", tel.get("multi_person_duration_s")) or 0)
    if "SHOULDER_SURFING_PROXIMITY" in kin:
        if close_s >= 7.0 or vs >= 40 or vcats & {"shoulder_surfing", "coercion_or_crowding"}:
            cats.add("shoulder_surfing")
            rule = max(rule, 74)
            reasons.append(
                f"Sustained close bystander proximity ({close_s:.1f}s, "
                f"distance {tel.get('min_pair_dist_ratio', 0):.2f} x body height)"
            )
        else:
            rule = max(rule, 28)
            reasons.append(f"Brief close crossing ({close_s:.1f}s)")
    elif "MULTI_PERSON_CROWDING" in kin:
        if multi_s >= 20.0 or vs >= 40 or "coercion_or_crowding" in vcats:
            cats.add("coercion_or_crowding")
            rule = max(rule, 58)
            reasons.append(
                f"Two people stayed together in view for {multi_s:.1f}s "
                f"(up to {tel.get('max_simultaneous_people')} people at once)"
            )
        else:
            rule = max(rule, 24)
    if "CRITICAL_EXTENDED_DWELL" in kin:
        cats.add("abnormal_dwell_or_loitering")
        rule = max(rule, 46 if tx == "normal_withdrawal" and vs < 20 else 65)
        reasons.append(f"Extended dwell ({tel.get('max_dwell_s', 0):.0f}s)")
    elif "EXTENDED_DWELL_TIME" in kin:
        cats.add("abnormal_dwell_or_loitering")
        rule = max(rule, 35 if tx == "normal_withdrawal" and vs < 20 else 48)
        reasons.append(f"Long dwell ({tel.get('max_dwell_s', 0):.0f}s)")
    for p in profiles:
        a = p.get("attrs") or {}
        tn = p.get("track_no")
        conceal = a.get("face_concealment") or "none"
        if conceal in ("helmet", "mask", "cloth_wrap", "hood_cover"):
            # a helmet or face wrap inside an ATM is a strong cue on its own; masks and hoods are common and need
            # the scene review to agree
            if vs >= 35 or "face_concealment" in vcats or conceal in ("helmet", "cloth_wrap"):
                cats.add("face_concealment")
                rule = max(rule, 68 if conceal in ("helmet", "cloth_wrap", "hood_cover") else 52)
                reasons.append(f"Face concealment ({conceal.replace('_', ' ')}) on person #{tn}")
        carried = set(a.get("carried_objects") or [])
        if carried & {"weapon_sharp", "weapon_firearm"}:
            if vs >= 35 or "weapon_or_aggression" in vcats:
                cats.add("weapon_or_aggression")
                rule = max(rule, 90)
                reasons.append(f"Weapon cue on person #{tn}, confirmed by the scene review")
            else:
                rule = max(rule, 32)
                reasons.append(f"Unconfirmed hand-held object on person #{tn} (review)")
        elif "tools_screwdriver" in carried:
            if vs >= 35 or "card_skimming_or_tampering" in vcats:
                cats.add("card_skimming_or_tampering")
                rule = max(rule, 76)
                reasons.append(f"Tool/tampering cue on person #{tn}, confirmed by the scene review")
            else:
                rule = max(rule, 28)
    # The scene review alone can over-read a single cue (e.g. a top-down camera hides every face). Unless the
    # telemetry, a person description or a tamper event supports it, its score is capped at "medium" (review).
    corroborated = rule >= 45 or bool(vcats & cats)
    if not corroborated and vs > 55:
        reasons.append(
            f"Scene review score {vs} not supported by telemetry or person descriptions; capped for manual review"
        )
        vs = 55
    cats.update(vcats)
    score = max(rule, vs)
    if rule >= 45 and vs >= 45:
        score = min(100, score + 8)
    level = (
        "critical"
        if score >= 80
        else "high"
        if score >= 60
        else "medium"
        if score >= 38
        else "low"
        if score >= 20
        else "normal"
    )
    reason = " | ".join(r for r in [vreason, "; ".join(reasons)] if r) or "Routine ATM usage observed."
    return {
        "risk_score": int(score),
        "risk_level": level,
        "is_suspicious": bool(score >= 38 or bool(cats)),
        "categories": sorted(cats) or ["none"],
        "transaction_behavior": tx,
        "reasoning": reason,
        "rule_reasons": reasons,
        "tamper": ep_tamper,
    }
