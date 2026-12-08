"""Face reliability flags shown on every face (UI and evidence sheet).

These describe how usable a face crop is for comparison (pose, blur, light, resolution, occlusion). What the
person wears (masks, sunglasses, caps, helmets, hoods, clothing, bags) is described per person by Qwen3-VL in
`appearance/` and stored on the person profile, not here.
"""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)

ALL_FLAGS = ["FULL_COVER", "PARTIAL_FACE", "EXTREME_POSE", "LOW_RES", "MOTION_BLUR", "LOW_LIGHT", "BACKLIT",
             "ENHANCED"]

FLAG_HELP = {
    "FULL_COVER": "Face covered except the eyes (e.g. niqab); not used for search",
    "PARTIAL_FACE": "Face cut by the frame edge or head out of frame",
    "EXTREME_POSE": "Head turned or tilted strongly",
    "LOW_RES": "Low resolution (inter-ocular distance < 25 px)",
    "MOTION_BLUR": "Blurred",
    "LOW_LIGHT": "Dark face",
    "BACKLIT": "Backlit: dark face against a bright background",
    "ENHANCED": "Enhanced image, not original pixels",
    # legacy flags on faces processed before the appearance stage replaced the face accessory checks
    "MASK": "Face mask or lower face covered (legacy)",
    "SUNGLASSES": "Sunglasses (legacy)",
    "CAP_HAT": "Cap or hat (legacy)",
    "HELMET": "Helmet (legacy)",
    "HOOD_SCARF": "Hood, scarf or hijab (legacy)",
}


def basic_flags(raw: dict, pm: dict, obs, cfg) -> list[str]:
    from .quality import sub_scores
    f: list[str] = []
    # Parsed eyes are required for the parsing-based rule: in a backlit silhouette nothing is parsed at all,
    # and "no lips/nose visible" must not be read as "covered".
    reliable = not pm.get("parse_unreliable", False)
    eyes_parsed = reliable and pm.get("eyes_frac", 0.0) > 0.003
    lower_hidden = reliable and pm.get("lower_face_frac", 1.0) < 0.02
    if eyes_parsed and lower_hidden and pm.get("cover_frac", 0.0) > 0.6:
        f.append("FULL_COVER")
    if obs.touches_edge or obs.head_out_of_frame:
        f.append("PARTIAL_FACE")
    if abs(raw["yaw"]) > float(cfg.flags.extreme_yaw) or abs(raw["pitch"]) > float(cfg.flags.extreme_pitch):
        f.append("EXTREME_POSE")
    if raw["iod_px"] < float(cfg.flags.low_res_iod):
        f.append("LOW_RES")
    sub = sub_scores(raw, cfg)
    if sub["sharpness"] < 0.25:
        f.append("MOTION_BLUR")
    if raw["mean_luma"] < 0.2:
        f.append("LOW_LIGHT")
    if raw["mean_luma"] < 0.3 and obs.frame_p95_luma > 0.85:
        f.append("BACKLIT")
    return f


def summarise(flags_lists: list[list[str]]) -> dict[str, float]:
    n = max(1, len(flags_lists))
    out = {}
    for fl in ALL_FLAGS:
        c = sum(1 for f in flags_lists if fl in f)
        if c:
            out[fl] = c / n
    return out


__all__ = ["ALL_FLAGS", "FLAG_HELP", "basic_flags", "summarise", "np"]
