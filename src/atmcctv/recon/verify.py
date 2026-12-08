"""Stage 5: identity audit of every reconstruction output, labelled PNGs and the provenance contact sheet.

Two independent recognition backbones (AdaFace IR-101, ArcFace ResNet) embed every image.
  * Reconstruction agreement: the fused frontal face (A0) vs the raw multi-frame identity centroid, as a ratio of
    the raw CCTV frames' own leave-one-out agreement with that centroid ("how much of the person survived").
  * Restoration drift: each restored candidate vs A0 on both backbones plus 5-point landmark drift. A restorer
    that changes who the face looks like is rejected or automatically blended back towards A0.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from ..core.embed import l2n

AMBER = (0, 140, 230)  # BGR
RED = (0, 0, 200)
GREEN = (60, 150, 40)
GREY = (90, 90, 90)
VERDICT_COLOUR = {
    "PASS": GREEN,
    "WARN_DRIFT": AMBER,
    "REJECT_DRIFT": RED,
    "NO_FACE_DETECTED": RED,
    "UNVERIFIED": RED,
    "BASELINE": GREY,
}
VERDICT_RANK = {"PASS": 2, "WARN_DRIFT": 1, "REJECT_DRIFT": 0, "NO_FACE_DETECTED": -1}


def detect_lmk(registry, img: np.ndarray) -> tuple[np.ndarray | None, float]:
    """SCRFD on a tightly framed 512 face: pad first (the detector misses faces that fill the whole frame)."""
    pad = img.shape[0] // 2
    big = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    dets = registry.face_det().detect(big)
    if not dets:
        return None, 0.0
    d = max(dets, key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]))
    return np.asarray(d.landmarks, np.float32) - pad, float(d.confidence)


def embed_pair(registry, img: np.ndarray, lmk: np.ndarray) -> dict[str, np.ndarray]:
    from uniface.face_utils import face_alignment

    al, _ = face_alignment(img, lmk.astype(np.float32), image_size=112)
    out = {}
    for name, m in (("adaface", registry.recognizer()), ("arcface", registry.arcface())):
        y = m.session.run(m.output_names[:1], {m.input_name: m.preprocess(al).astype(np.float32)})[0]
        out[name] = l2n(np.asarray(y, np.float32).ravel())
    return out


class Auditor:
    """Caches the baseline (A0) measurements and scores candidates against it."""

    def __init__(
        self, registry, baseline: np.ndarray, centroids: dict[str, np.ndarray], raw_median: dict[str, float], vcfg
    ):
        self.reg, self.cents, self.raw_med, self.v = registry, centroids, raw_median, vcfg
        self.base_lmk, conf = detect_lmk(registry, baseline)
        if self.base_lmk is None:
            # Poor input (few/steep views): still deliver the images, but mark them as unverifiable.
            self.base = {}
            self.baseline = {
                "verdict": "BASELINE",
                "det_conf": 0.0,
                "reconstruction_agreement": 0.0,
                "reconstruction_confidence": "none",
                "detail": "no face found in the fused frontal render; identity audit not possible",
            }
            return
        e = embed_pair(registry, baseline, self.base_lmk)
        self.base = {m: float(e[m] @ centroids[m]) for m in ("adaface", "arcface")}
        agree = min(self.base[m] / max(1e-3, raw_median[m]) for m in self.base)
        conf_lvl = (
            "high" if agree >= float(vcfg.recon_high) else "medium" if agree >= float(vcfg.recon_medium) else "low"
        )
        self.baseline = {
            "verdict": "BASELINE",
            "det_conf": round(conf, 3),
            **{f"{m}_cos": round(v, 4) for m, v in self.base.items()},
            **{f"{m}_vs_raw": round(v / max(1e-3, raw_median[m]), 3) for m, v in self.base.items()},
            "reconstruction_agreement": round(agree, 3),
            "reconstruction_confidence": conf_lvl,
        }

    def score(self, img: np.ndarray) -> dict:
        if self.base_lmk is None:
            return {"verdict": "UNVERIFIED", "detail": "baseline render has no detectable face; no identity audit"}
        lmk, conf = detect_lmk(self.reg, img)
        if lmk is None:
            return {"verdict": "NO_FACE_DETECTED", "detail": "no face found by SCRFD"}
        e = embed_pair(self.reg, img, lmk)
        r: dict = {"det_conf": round(conf, 3)}
        ratios = []
        for m in ("adaface", "arcface"):
            sim = float(e[m] @ self.cents[m])
            ratio = sim / max(1e-3, self.base[m])
            r[f"{m}_cos"] = round(sim, 4)
            r[f"{m}_vs_A0"] = round(ratio, 3)
            r[f"{m}_vs_raw"] = round(sim / max(1e-3, self.raw_med[m]), 3)
            ratios.append(ratio)
        drift = float(np.linalg.norm(lmk - self.base_lmk, axis=1).mean())
        r["lmk_drift_px"] = round(drift, 2)
        r["min_ratio"] = round(min(ratios), 3)
        lo = min(ratios)
        if lo >= float(self.v.pass_ratio) and drift <= float(self.v.pass_lmk_px):
            r["verdict"] = "PASS"
        elif lo >= float(self.v.warn_ratio) and drift <= float(self.v.warn_lmk_px):
            r["verdict"] = "WARN_DRIFT"
        else:
            r["verdict"] = "REJECT_DRIFT"
        return r


# ------------------------------------------------------------------ labelling


def _text(img, text, org, scale, colour=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def label(img: np.ndarray, title: str, footer: str, colour) -> np.ndarray:
    """Burn non-removable bars above and below the image (the face itself is not covered)."""
    w = img.shape[1]
    scale = max(0.38, min(0.8, w / 1000))
    th = int(30 * scale) + 12
    top = np.zeros((th, w, 3), np.uint8)
    top[:] = colour
    _text(top, title, (8, th - 10), scale, thick=max(1, int(2 * scale)))
    bot = np.zeros((th, w, 3), np.uint8)
    bot[:] = (35, 35, 35)
    _text(bot, footer, (8, th - 10), scale * 0.85)
    out = np.concatenate([top, img, bot], 0)
    cv2.rectangle(out, (0, 0), (out.shape[1] - 1, out.shape[0] - 1), colour, 3)
    return out


def png_bytes(img: np.ndarray, meta: dict) -> bytes:
    info = PngInfo()
    for k, v in meta.items():
        info.add_text(k, v if isinstance(v, str) else json.dumps(v))
    info.add_text("RECONSTRUCTED", "true - NOT ORIGINAL PIXELS - NOT FOR MATCHING")
    buf = io.BytesIO()
    Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).save(buf, format="PNG", pnginfo=info)
    return buf.getvalue()


def contact_sheet(wd: Path, man: dict, geom: dict, finals: dict[str, dict], header: str, sub: str) -> np.ndarray:
    """Provenance sheet: keyframes (pose, quality, used/dropped) and every output with its audit."""
    cell = 150
    kfs = man["keyframes"]
    used = set(geom.get("used_keyframes", []))
    cols = 6
    rows = (len(kfs) + cols - 1) // cols
    tiles = []
    for kf in kfs:
        crop = cv2.imread(str(wd / kf["crop_path"]))
        t = np.full((cell + 34, cell, 3), 245, np.uint8)
        if crop is not None:
            h, w = crop.shape[:2]
            s = cell / max(h, w)
            c2 = cv2.resize(crop, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_CUBIC)
            y0, x0 = (cell - c2.shape[0]) // 2, (cell - c2.shape[1]) // 2
            t[y0 : y0 + c2.shape[0], x0 : x0 + c2.shape[1]] = c2
        ok = kf["index"] in used
        _text(t, f"#{kf['index']} y{kf['yaw']:+.0f} p{kf['pitch']:+.0f}", (4, cell + 13), 0.4, (20, 20, 20))
        _text(
            t,
            f"{kf['pts']:.2f}s q{kf['quality_total']:.0f} {'used' if ok else 'dropped'}",
            (4, cell + 28),
            0.38,
            (20, 110, 20) if ok else (20, 20, 180),
        )
        tiles.append(t)
    while len(tiles) < rows * cols:
        tiles.append(np.full((cell + 34, cell, 3), 245, np.uint8))
    grid = np.concatenate([np.concatenate(tiles[r * cols : (r + 1) * cols], 1) for r in range(rows)], 0)

    outs = []
    for name, f in finals.items():
        im = cv2.imread(str(wd / f["clean"]))
        if im is None:
            continue
        im = cv2.resize(im, (cell * 2 - 10, cell * 2 - 10), interpolation=cv2.INTER_AREA)
        t = np.full((cell * 2 + 40, cell * 2, 3), 255, np.uint8)
        t[5 : 5 + im.shape[0], 5 : 5 + im.shape[1]] = im
        a = f.get("audit", {})
        v = a.get("verdict", "-")
        _text(t, f["short"][:40], (6, cell * 2 + 8), 0.42, (20, 20, 20))
        if v == "BASELINE":
            detail = f"vs raw AF {a.get('adaface_vs_raw', '-')} ArcF {a.get('arcface_vs_raw', '-')}"
        else:
            detail = f"{v} vsA0 AF {a.get('adaface_vs_A0', '-')} ArcF {a.get('arcface_vs_A0', '-')}"
        _text(t, detail, (6, cell * 2 + 28), 0.36, VERDICT_COLOUR.get(v, (20, 20, 20)))
        outs.append(t)
    row = np.concatenate(outs, 1) if outs else np.zeros((0, grid.shape[1], 3), np.uint8)
    W = max(grid.shape[1], row.shape[1])

    def padw(a, fill):
        return (
            a if a.shape[1] == W else np.concatenate([a, np.full((a.shape[0], W - a.shape[1], 3), fill, np.uint8)], 1)
        )

    head = np.full((70, W, 3), 255, np.uint8)
    _text(head, header, (8, 24), 0.55, (20, 20, 20))
    _text(head, sub, (8, 46), 0.45, (60, 60, 60))
    _text(
        head,
        "RECONSTRUCTION - investigative visual aid; not an original image; never used for matching",
        (8, 64),
        0.45,
        (0, 0, 190),
    )
    return np.concatenate([head, padw(grid, 245), np.full((10, W, 3), 255, np.uint8), padw(row, 255)], 0)
