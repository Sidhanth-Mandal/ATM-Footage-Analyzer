"""Hybrid appearance search: "blue shirt", "woman in red saree with a backpack", "helmet", "man with beard".

Score per person profile (weights renormalised over the parts the query actually uses):
  visual   0.30  SigLIP 2 text->image cosine in Milvus (best of full-body and upper-body vectors)
  colour   0.24  query colour vs the described garment colour (soft CIELAB distance, garment-aware)
  garment  0.16  garment type match (upper / lower / footwear / outer layer)
  items    0.16  accessories, carried objects and Indian attire
  keyword  0.14  Milvus BM25 over the Qwen3-VL description
  person   0.10  gender / age words ("man", "woman", "elderly")
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from . import vocab as V

GENDER_WORDS = V.GENDER_WORDS
AGE_WORDS = {"old": "elderly", "elderly": "elderly", "aged": "elderly", "young": "young_adult", "boy": "child",
             "girl": "child", "child": "child", "kid": "child", "teen": "young_adult", "teenager": "young_adult"}


@dataclass
class Query:
    raw: str
    colour_constraints: list[tuple[list[str], str | None]] = field(default_factory=list)  # (colours, garment kind)
    garments: list[tuple[str, list[str]]] = field(default_factory=list)                   # (query word, canon names)
    items: list[tuple[str, list[str]]] = field(default_factory=list)
    features: list[str] = field(default_factory=list)
    gender: str | None = None
    age: str | None = None
    concealment: bool = False


def _kind(garment_word: str) -> str:
    g = garment_word.replace(" ", "")
    if g in V.LOWER_GARMENTS or g in ("jeans", "pants", "trousers", "shorts", "skirt", "lungi", "dhoti"):
        return "lower"
    if g in ("shoes", "sneakers", "sandals", "slippers"):
        return "footwear"
    return "upper"


def parse(q: str) -> Query:
    """Phrase-level parser. A colour binds to the next garment word ("blue shirt black pants")."""
    text = " " + re.sub(r"[^a-z0-9\- ]+", " ", q.lower()) + " "
    out = Query(raw=q)
    spans: list[tuple[int, str, str, list[str]]] = []      # (pos, type, phrase, mapped)
    taken = [False] * len(text)

    entries = (
        [(p, "garment", m) for p, m in V.GARMENT_ALIASES.items()]
        + [(p, "item", m) for p, m in V.ACCESSORY_ALIASES.items()]
        + [(p, "colour", m) for p, m in V.COLOR_ALIASES.items()]
        + [(p, "feature", m) for p, m in V.FEATURE_ALIASES.items()]
    )
    entries.sort(key=lambda e: -len(e[0]))
    for phrase, typ, mapped in entries:
        for m in re.finditer(rf"(?<![a-z]){re.escape(phrase)}s?(?![a-z])", text):
            if any(taken[m.start():m.end()]):
                continue
            for i in range(m.start(), m.end()):
                taken[i] = True
            spans.append((m.start(), typ, phrase, mapped))
    spans.sort()
    pending: list[list[str]] = []
    for _pos, typ, phrase, mapped in spans:
        if typ == "colour":
            pending.append(mapped)
        elif typ == "garment":
            out.garments.append((phrase, mapped))
            for cols in pending:
                out.colour_constraints.append((cols, _kind(phrase)))
            pending = []
        elif typ == "item":
            out.items.append((phrase, mapped))
            pending = []          # "red backpack": colour of an item, not of a garment (kept for visual/keyword)
        elif typ == "feature":
            out.features.append(phrase)
    for cols in pending:          # "man in blue": colour of whatever the person wears
        out.colour_constraints.append((cols, None))
    for w in re.findall(r"[a-z]+", text):
        if w in GENDER_WORDS and out.gender is None:
            out.gender = GENDER_WORDS[w]
        if w in AGE_WORDS and out.age is None:
            out.age = AGE_WORDS[w]
    out.concealment = bool(re.search(r"\b(masked|covered face|face covered|concealed|hiding (his|her) face)\b", text))
    return out


def colour_sim(targets: list[str], c: str | None) -> float:
    if not targets or not c or c == "ir_monochrome":
        return 0.0
    if c in targets:
        return 1.0
    ref = V.PALETTE_LAB.get(c)
    if not ref:
        return 0.0
    best = 0.0
    for t in targets:
        r2 = V.PALETTE_LAB.get(t)
        if r2:
            de = math.sqrt((ref[0] - r2[0]) ** 2 + 1.96 * ((ref[1] - r2[1]) ** 2 + (ref[2] - r2[2]) ** 2))
            best = max(best, math.exp(-((de / 28.0) ** 2)))
    return best


def _garment_hit(names: list[str], a: dict) -> tuple[float, str | None]:
    slots = {"upper": a.get("upper_type"), "outer": a.get("outer_type"), "lower": a.get("lower_type"),
             "footwear": a.get("footwear_type")}
    attire = set(a.get("indian_attire") or [])
    for slot, val in slots.items():
        if not val:
            continue
        v = val.replace("_", " ").replace("-", " ")
        for n in names:
            n2 = n.replace("_", " ").replace("-", " ")
            if n2 == v or re.search(rf"\b{re.escape(n2)}\b", v) or re.search(rf"\b{re.escape(v)}\b", n2):
                return (1.0 if n == names[0] else 0.8), slot
    for n in names:
        if n in attire or n.replace(" ", "_") in attire:
            return 1.0, "attire"
    return 0.0, None


def structured(q: Query, a: dict) -> dict:
    """Per-part scores (None = the query does not use that part) and human-readable matches."""
    parts: dict[str, float | None] = {"colour": None, "garment": None, "items": None, "person": None}
    why: list[str] = []
    if q.colour_constraints:
        vals = []
        for cols, kind in q.colour_constraints:
            if kind == "lower":
                cands = [("lower", a.get("lower_color"))]
            elif kind == "footwear":
                cands = [("footwear", a.get("footwear_color"))]
            elif kind == "upper":
                cands = [("upper", a.get("upper_color")), ("upper", a.get("upper_secondary_color")),
                         ("outer", a.get("outer_color"))]
            else:
                cands = [(k, a.get(k + "_color")) for k in ("upper", "outer", "lower")]
            best, slot = 0.0, None
            for sl, c in cands:
                sc = colour_sim(cols, c) * (0.85 if sl == "upper" and c == a.get("upper_secondary_color") and
                                            c != a.get("upper_color") else 1.0)
                if sc > best:
                    best, slot = sc, sl
            vals.append(best)
            if best >= 0.6:
                why.append(f"{cols[0].replace('_', ' ')} {slot}")
        parts["colour"] = float(np.mean(vals))
    if q.garments:
        vals = []
        for word, names in q.garments:
            sc, slot = _garment_hit(names, a)
            vals.append(sc)
            if sc:
                why.append(word)
        parts["garment"] = float(np.mean(vals))
    if q.items or q.concealment:
        have = set(a.get("accessories") or []) | set(a.get("carried_objects") or []) | set(a.get("indian_attire")
                                                                                           or [])
        vals = []
        for word, names in q.items:
            hit = any(n in have for n in names)
            vals.append(1.0 if hit else 0.0)
            if hit:
                why.append(word)
        if q.concealment:
            c = a.get("face_concealment") not in (None, "none", "cap_only")
            vals.append(1.0 if c else 0.0)
            if c:
                why.append(f"face concealment ({a.get('face_concealment')})")
        parts["items"] = float(np.mean(vals)) if vals else None
    if q.gender or q.age or q.features:
        vals = []
        if q.gender:
            g = a.get("gender")
            vals.append(1.0 if g == q.gender else (0.4 if g is None else 0.0))
        if q.age:
            ag = a.get("age_group")
            vals.append(1.0 if ag == q.age else (0.5 if ag is None else 0.2))
        if q.features:
            blob = " ".join(str(a.get(k) or "") for k in ("identifying_details", "summary")).lower()
            for f in q.features:
                hit = any(re.search(rf"\b{re.escape(x)}", blob) for x in V.FEATURE_ALIASES.get(f, [f]))
                vals.append(1.0 if hit else 0.0)
                if hit:
                    why.append(f)
        parts["person"] = float(np.mean(vals))
    return {"parts": parts, "why": why}


WEIGHTS = {"visual": 0.30, "colour": 0.24, "garment": 0.16, "items": 0.16, "keyword": 0.14, "person": 0.10}


def combine(parts: dict[str, float | None]) -> float:
    w = {k: v for k, v in WEIGHTS.items() if parts.get(k) is not None}
    tot = sum(w.values()) or 1.0
    return float(sum(WEIGHTS[k] * float(parts[k]) for k in w) / tot)


def visual_norm(sim: float) -> float:
    """SigLIP 2 text-image cosine is small in absolute terms (~0.0-0.25); map it to 0-1."""
    return max(0.0, min(1.0, (sim + 0.02) / 0.20))


def prompt(q: str) -> str:
    return f"a CCTV photo of a person wearing {q}" if q.strip() else "a CCTV photo of a person"
