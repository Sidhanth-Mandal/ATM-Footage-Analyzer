"""Per-track appearance profile: Qwen3-VL clothing/accessory audit -> normalised attributes + search text."""

from __future__ import annotations

import re
from typing import Any

import cv2
import numpy as np

from . import vocab as V

_LABEL_ALIASES = {
    "t_shirt": "t-shirt",
    "tshirt": "t-shirt",
    "tee_shirt": "t-shirt",
    "dark_blue": "navy_blue",
    "navy": "navy_blue",
    "sky_blue": "light_blue",
    "grey": "gray",
    "dark_gray": "gray",
    "dark_grey": "gray",
    "light_gray": "gray",
    "charcoal": "black",
    "tan": "beige",
    "khaki": "beige",
    "cream": "beige",
    "off_white": "white",
    "mustard": "yellow",
    "gold": "yellow",
    "golden": "yellow",
    "violet": "purple",
    "burgundy": "maroon",
    "wine": "maroon",
    "sari": "saree",
    "trouser": "trousers",
    "pant": "pants",
    "jean": "jeans",
}


def _list(v: Any) -> list[str]:
    if v is None:
        return []
    if isinstance(v, str):
        v = [x for x in re.split(r"[,;]", v)]
    if not isinstance(v, (list, tuple)):
        return []
    return [str(x).strip().lower().replace(" ", "_") for x in v if x and str(x).strip().lower() not in ("none", "null")]


def _str(v: Any, n: int) -> str | None:
    if isinstance(v, (list, tuple)):
        v = ", ".join(str(x) for x in v if x)
    if not isinstance(v, str):
        return None
    v = v.strip()
    return v[:n] if v and v.lower() not in ("none", "null", "n/a", "unknown") else None


def norm_label(val: Any) -> str | None:
    if not val or not isinstance(val, str):
        return None
    s = val.strip().lower().replace(" ", "_").replace("-", "_")
    if s in ("none", "null", "n/a", "na", "unknown", "", "not_visible", "unclear"):
        return None
    return _LABEL_ALIASES.get(s, s)


_COLOR_WORDS = {
    "black",
    "white",
    "gray",
    "grey",
    "navy",
    "blue",
    "light",
    "dark",
    "red",
    "maroon",
    "green",
    "olive",
    "yellow",
    "orange",
    "brown",
    "beige",
    "pink",
    "purple",
    "colored",
    "coloured",
    "multicolor",
    "khaki",
    "cream",
    "golden",
    "silver",
    "sky",
    "ir_monochrome",
    "monochrome",
}
_COLOR_NAMES = set(V.COLORS) | set(V.PALETTE_LAB) | {"ir_monochrome", "dark", "light"}

# phrases in the free-text summary that name an accessory / carried object / attire item
_TEXT_ITEMS: dict[str, tuple[str, str]] = {
    "backpack": ("accessories", "backpack"),
    "rucksack": ("accessories", "backpack"),
    "sling bag": ("accessories", "sling_bag"),
    "shoulder bag": ("accessories", "sling_bag"),
    "handbag": ("accessories", "handbag"),
    "purse": ("accessories", "wallet_purse"),
    "shopping bag": ("accessories", "shopping_bag"),
    "plastic bag": ("accessories", "shopping_bag"),
    "duffel": ("accessories", "duffel_bag"),
    "cap": ("accessories", "cap"),
    "helmet": ("accessories", "helmet"),
    "beanie": ("accessories", "beanie"),
    "hat": ("accessories", "hat"),
    "hood up": ("accessories", "hood_up"),
    "face mask": ("accessories", "face_mask"),
    "mask": ("accessories", "face_mask"),
    "sunglasses": ("accessories", "sunglasses"),
    "glasses": ("accessories", "eyeglasses"),
    "spectacles": ("accessories", "eyeglasses"),
    "earphones": ("accessories", "earphones_earbuds"),
    "earbuds": ("accessories", "earphones_earbuds"),
    "headphones": ("accessories", "headphones"),
    "necklace": ("accessories", "necklace_chain"),
    "chain": ("accessories", "necklace_chain"),
    "earring": ("accessories", "earrings"),
    "watch": ("accessories", "watch"),
    "bracelet": ("accessories", "bracelet_bangle_kada"),
    "bangle": ("accessories", "bracelet_bangle_kada"),
    "kada": ("accessories", "bracelet_bangle_kada"),
    "belt": ("accessories", "belt"),
    "tie": ("accessories", "tie"),
    "lanyard": ("accessories", "id_card_lanyard"),
    "gloves": ("accessories", "gloves"),
    "phone": ("carried_objects", "smartphone"),
    "cash": ("carried_objects", "cash_notes"),
    "banknote": ("carried_objects", "cash_notes"),
    "atm card": ("carried_objects", "atm_card"),
    "card": ("carried_objects", "atm_card"),
    "keys": ("carried_objects", "keys"),
    "receipt": ("carried_objects", "receipt_paper"),
    "knife": ("carried_objects", "weapon_sharp"),
    "gun": ("carried_objects", "weapon_firearm"),
    "pistol": ("carried_objects", "weapon_firearm"),
    "screwdriver": ("carried_objects", "tools_screwdriver"),
    "kurta": ("indian_attire", "kurta"),
    "saree": ("indian_attire", "saree"),
    "sari": ("indian_attire", "saree"),
    "dupatta": ("indian_attire", "dupatta"),
    "turban": ("indian_attire", "turban_pagri"),
    "pagri": ("indian_attire", "turban_pagri"),
    "shawl": ("indian_attire", "shawl"),
    "salwar": ("indian_attire", "salwar_kameez"),
    "lungi": ("indian_attire", "lungi_dhoti"),
    "dhoti": ("indian_attire", "lungi_dhoti"),
    "gamchha": ("indian_attire", "gamchha"),
}
_NEG = re.compile(r"\b(no|not|without|nor|neither|none)\b")


def items_from_text(text: str) -> dict[str, set[str]]:
    """Accessories named positively in the summary ('carrying a black backpack'; not 'no headwear or eyewear')."""
    out: dict[str, set[str]] = {"accessories": set(), "carried_objects": set(), "indian_attire": set()}
    if not text:
        return out
    for clause in re.split(r"[.;,]| and | while | with no ", text.lower()):
        neg = bool(_NEG.search(clause))
        for phrase, (field, item) in _TEXT_ITEMS.items():
            if re.search(rf"\b{re.escape(phrase)}s?\b", clause) and not neg:
                if phrase == "glasses" and "sunglasses" in clause:
                    continue
                if phrase == "card" and "atm card" in clause:
                    continue
                if phrase == "chain" and ("chain-link" in clause or "keychain" in clause):
                    continue
                out[field].add(item)
    return out


def garment(val: Any) -> str | None:
    """Garment name with colour words removed ('dark blue jeans' -> 'jeans'); None if nothing is left."""
    s = norm_label(val)
    if not s:
        return None
    toks = [t for t in s.split("_") if t and t not in _COLOR_WORDS]
    s = "_".join(toks)
    s = _LABEL_ALIASES.get(s, s).replace("t_shirt", "t-shirt")
    return None if not s or s in _COLOR_NAMES else s


def color(val: Any) -> str | None:
    """Canonical palette colour ('dark brown' -> 'brown', 'dark blue' -> 'navy_blue'); unknown names kept as is."""
    s = norm_label(val)
    if not s:
        return None
    s = _LABEL_ALIASES.get(s, s)
    if s in V.PALETTE_LAB or s in ("multicolor", "ir_monochrome"):
        return s
    for pre in ("dark_", "light_", "bright_", "pale_", "deep_", "faded_"):
        if s.startswith(pre):
            rest = _LABEL_ALIASES.get(s[len(pre) :], s[len(pre) :])
            if rest in V.PALETTE_LAB:
                return rest
    last = s.split("_")[-1]
    return last if last in V.PALETTE_LAB else s


def spectral_mode(images: list[np.ndarray], sat_thresh: float = 14.0, chroma_thresh: float = 10.0) -> str:
    """RGB_VISIBLE or NIR_GRAYSCALE (night infrared) from mean HSV saturation and R/G/B divergence."""
    if not images:
        return "RGB_VISIBLE"
    sats, diffs = [], []
    for im in images:
        small = cv2.resize(im, (160, 90)) if im.shape[1] > 160 else im
        sats.append(float(cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1].mean()))
        b, g, r = cv2.split(small.astype(np.int16))
        diffs.append(float(np.mean(np.abs(r - g) + np.abs(g - b))))
    return "NIR_GRAYSCALE" if np.mean(sats) < sat_thresh and np.mean(diffs) < chroma_thresh else "RGB_VISIBLE"


def clothing_request(images: list, spectral: str, tier: str) -> list[dict]:
    from ..vlm import image_part

    content = [image_part(images[0], 640)]
    if len(images) > 1:
        content.append(image_part(images[1], 512))
    ir = (
        "CRITICAL: this is a night infrared monochrome clip. Set every colour field to 'ir_monochrome'."
        if spectral == "NIR_GRAYSCALE"
        else "Colour fields use one name each: black, white, gray, navy_blue, light_blue, blue, red, maroon, green, "
        "olive, yellow, orange, brown, beige, pink, purple, multicolor."
    )
    multi = (
        " The images show the SAME person at different moments; combine what is visible in either."
        if len(images) > 1
        else ""
    )
    where = {
        "FULL_BODY": "The whole body is visible.",
        "UPPER_BODY_ONLY": "Only the upper body is visible; use null for lower-body fields you cannot see.",
        "HEAD_SHOULDERS_ONLY": "Mostly head and shoulders are visible; use null for fields you cannot see.",
    }.get(tier, "")
    content.append(
        {
            "type": "text",
            "text": (
                f"{where}{multi} First write bolo_summary: one or two factual sentences describing the person (gender, "
                "clothing with colours, footwear, headwear, eyewear, bags, anything held, logos, facial hair). Then fill "
                "the fields so they agree with the summary. Garment type fields hold only the garment name (e.g. 't-shirt', "
                f"'jeans', 'kurta'), never a colour. {ir} accessories, carried_objects and indian_attire list only items "
                "that are clearly visible; use an empty list when there are none."
            ),
        }
    )
    return content


def normalise(vlm: dict | None, spectral: str) -> dict:
    """Structured attributes from the VLM JSON (colours forced to ir_monochrome on night IR clips)."""
    ir = spectral == "NIR_GRAYSCALE"
    a: dict[str, Any] = {
        "upper_type": None,
        "upper_color": None,
        "upper_secondary_color": None,
        "upper_pattern": None,
        "sleeve_length": None,
        "outer_type": None,
        "outer_color": None,
        "lower_type": None,
        "lower_color": None,
        "footwear_type": None,
        "footwear_color": None,
        "accessories": [],
        "carried_objects": [],
        "indian_attire": [],
        "face_concealment": "none",
        "gender": None,
        "age_group": None,
        "identifying_details": None,
        "visible_text": None,
        "summary": None,
    }
    if not vlm:
        return a

    def col(k):
        return "ir_monochrome" if ir else color(vlm.get(k))

    a["upper_type"] = garment(vlm.get("upper_type"))
    a["upper_color"] = col("upper_primary_color")
    sec = col("upper_secondary_color")
    a["upper_secondary_color"] = sec if sec and sec != a["upper_color"] else None
    a["upper_pattern"] = vlm.get("upper_pattern")
    a["sleeve_length"] = None if vlm.get("sleeve_length") == "unknown" else vlm.get("sleeve_length")
    a["outer_type"] = garment(vlm.get("outer_layer_type"))
    if a["outer_type"] == a["upper_type"]:
        a["outer_type"] = None
    a["outer_color"] = col("outer_layer_color") if a["outer_type"] else None
    a["lower_type"] = garment(vlm.get("lower_type"))
    a["lower_color"] = col("lower_color") if (a["lower_type"] or vlm.get("lower_color")) else None
    a["footwear_type"] = garment(vlm.get("footwear_type"))
    a["footwear_color"] = col("footwear_color") if a["footwear_type"] else None
    a["accessories"] = sorted({x for x in _list(vlm.get("accessories")) if x in V.ACCESSORIES})
    a["carried_objects"] = sorted({x for x in _list(vlm.get("carried_objects")) if x in V.CARRIED})
    a["indian_attire"] = sorted({x for x in _list(vlm.get("indian_attire")) if x in V.INDIAN_ATTIRE})
    a["face_concealment"] = vlm.get("face_concealment") if vlm.get("face_concealment") in V.CONCEALMENT else "none"
    g = vlm.get("gender_presentation")
    a["gender"] = g if g in ("male", "female") else None
    ag = vlm.get("age_group")
    a["age_group"] = ag if ag and ag != "unclear" else None
    a["identifying_details"] = _str(vlm.get("identifying_details"), 120)
    a["visible_text"] = _str(vlm.get("visible_text_or_logo"), 80)
    a["summary"] = _str(vlm.get("bolo_summary"), 400)
    if a["upper_pattern"] not in ("solid", "striped", "checkered", "printed", "graphic_logo"):
        a["upper_pattern"] = None
    if a["sleeve_length"] not in ("short", "long", "sleeveless"):
        a["sleeve_length"] = None
    # the summary is written first (the model reasons in it), so items it names positively are added to the lists
    for field, items in items_from_text(a["summary"] or "").items():
        a[field] = sorted(set(a[field]) | items)
    if (
        "backpack" in a["accessories"]
        and "bag_or_package" in a["carried_objects"]
        and not re.search(r"\b(carrying|holding)\b[^.]*\b(bag|package|parcel)\b", (a["summary"] or "").lower())
    ):
        a["carried_objects"].remove("bag_or_package")
    return a


def flags_of(a: dict) -> list[str]:
    """Person-level flags derived from the description (face concealment, weapons, tools)."""
    f = []
    c = a.get("face_concealment") or "none"
    if c in ("helmet", "mask", "cloth_wrap", "hood_cover"):
        f.append(f"FACE_CONCEALMENT_{c.upper()}")
    elif c == "sunglasses_combo":
        f.append("FACE_PARTLY_HIDDEN")
    carried = set(a.get("carried_objects") or [])
    if carried & {"weapon_sharp", "weapon_firearm"}:
        f.append("WEAPON_CUE")
    if "tools_screwdriver" in carried:
        f.append("TOOL_CUE")
    return f


def _h(s: str | None) -> str:
    return (s or "").replace("_", " ")


def summary_line(a: dict) -> str:
    """Short human-readable description built from the attributes (fallback when the VLM summary is empty)."""
    parts = []
    who = " ".join(x for x in [_h(a.get("age_group")), a.get("gender")] if x)
    if who:
        parts.append(who)
    if a.get("upper_type"):
        parts.append(
            " ".join(
                x
                for x in [
                    _h(a.get("upper_color")),
                    _h(a.get("upper_pattern")) if a.get("upper_pattern") not in (None, "solid") else "",
                    _h(a.get("upper_type")),
                ]
                if x
            )
        )
    if a.get("outer_type"):
        parts.append(f"{_h(a.get('outer_color'))} {_h(a['outer_type'])}".strip())
    if a.get("lower_type"):
        parts.append(f"{_h(a.get('lower_color'))} {_h(a['lower_type'])}".strip())
    if a.get("footwear_type"):
        parts.append(f"{_h(a.get('footwear_color'))} {_h(a['footwear_type'])}".strip())
    return ", ".join(p for p in parts if p)


def search_text(a: dict) -> str:
    """Text indexed by BM25 in Milvus: every attribute word plus the VLM summary."""
    words = [
        summary_line(a),
        a.get("summary") or "",
        _h(a.get("upper_type")),
        _h(a.get("upper_color")),
        _h(a.get("upper_secondary_color")),
        _h(a.get("upper_pattern")),
        _h(a.get("outer_type")),
        _h(a.get("outer_color")),
        _h(a.get("lower_type")),
        _h(a.get("lower_color")),
        _h(a.get("footwear_type")),
        _h(a.get("footwear_color")),
        " ".join(_h(x) for x in a.get("accessories") or []),
        " ".join(_h(x) for x in a.get("carried_objects") or []),
        " ".join(_h(x) for x in a.get("indian_attire") or []),
        _h(a.get("face_concealment")) if a.get("face_concealment") not in (None, "none") else "",
        a.get("gender") or "",
        _h(a.get("age_group")),
        a.get("identifying_details") or "",
        a.get("visible_text") or "",
    ]
    return " ".join(w for w in words if w).strip() or "person"
