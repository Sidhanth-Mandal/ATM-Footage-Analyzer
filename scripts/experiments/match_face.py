"""Match an input face image against the Milvus `faces` / `templates` index and display similar database faces.

Usage:
  .venv\\Scripts\\python.exe scripts\\experiments\\match_face.py path\\to\\face.jpg
  .venv\\Scripts\\python.exe scripts\\experiments\\match_face.py path\\to\\face.jpg --top-k 10 --mode tracks
  .venv\\Scripts\\python.exe scripts\\experiments\\match_face.py path\\to\\face.jpg --mode faces --min-score 0.25
  .venv\\Scripts\\python.exe scripts\\experiments\\match_face.py path\\to\\aligned.png --already-aligned --no-show
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sqlmodel import select

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from atmcctv import paths  # noqa: E402
from atmcctv.core import embed as emb  # noqa: E402
from atmcctv.core.faces import align, crop_with_margin  # noqa: E402
from atmcctv.core.index import FACES, MAX_LIMIT, FaceIndex, band_of, effective_bands  # noqa: E402
from atmcctv.core.registry import get_registry  # noqa: E402
from atmcctv.db.models import Case, Clip, FaceRow, Track  # noqa: E402
from atmcctv.db.session import read_session  # noqa: E402
from atmcctv.settings import get_config  # noqa: E402

BAND_COLORS = {
    "strong": (34, 197, 94),
    "possible": (234, 179, 8),
    "weak": (249, 115, 22),
    None: (148, 163, 184),
}


def _load_font(size: int) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _detect_and_align(
    img: np.ndarray, reg, face_index: int | None, already_aligned: bool
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return (query_crop_bgr, aligned_112_bgr, n_faces_detected)."""
    h, w = img.shape[:2]
    if already_aligned:
        aligned = img if (h == 112 and w == 112) else cv2.resize(img, (112, 112), interpolation=cv2.INTER_AREA)
        return img, aligned, 1

    det = reg.face_det()
    dets = det.detect(img)
    pad = 0
    if not dets:
        pad = max(64, max(h, w) // 2)
        padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        dets = det.detect(padded)
        if dets:
            for d in dets:
                d.bbox = d.bbox - np.array([pad, pad, pad, pad], dtype=d.bbox.dtype)
                d.landmarks = d.landmarks - np.array([pad, pad], dtype=d.landmarks.dtype)

    if not dets:
        if h == 112 and w == 112:
            print("Warning: detector found no face on 112x112 image; treating it as already aligned.", file=sys.stderr)
            return img, img, 1
        raise SystemExit("Error: no face detected in the input image. Try a clearer crop or pass --already-aligned.")

    # Sort largest face first
    dets = sorted(dets, key=lambda d: float((d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1])), reverse=True)
    idx = 0 if face_index is None else face_index
    if idx < 0 or idx >= len(dets):
        raise SystemExit(f"Error: --face-index {idx} out of range (detected {len(dets)} face(s)).")
    chosen = dets[idx]

    # Crop from padded image if bbox extends outside original frame after un-padding
    crop = crop_with_margin(img, chosen.bbox, margin=0.25, square=True)
    if crop.size == 0:
        crop = img
    aligned = align(img, chosen.landmarks)
    return crop, aligned, len(dets)


def _resolve_case_filter(s, case_arg: str | None) -> str | None:
    if not case_arg:
        return None
    c = s.get(Case, case_arg)
    if c:
        return c.id
    c = s.exec(select(Case).where(Case.ref_no == case_arg)).first()
    if c:
        return c.id
    raise SystemExit(f"Error: case '{case_arg}' not found by id or ref_no.")


def _search_tracks(
    idx: FaceIndex, q: np.ndarray, bands: dict, top_k: int, min_score: float | None, case_id_filter: str | None
) -> list[dict]:
    with read_session() as s:
        case_filter = _resolve_case_filter(s, case_id_filter)
        face_rows = s.exec(select(FaceRow).where(FaceRow.embedding.is_not(None))).all()
        f2t = {f.id: f.track_id for f in face_rows}
        raw = idx.search(q, f2t, k_faces=max(2000, top_k * 25))

        results: list[dict] = []
        for tid, r in sorted(raw.items(), key=lambda kv: -kv[1]["score"]):
            score = float(r["score"])
            if min_score is not None and score < min_score:
                continue
            tr = s.get(Track, tid)
            if not tr:
                continue
            clip = s.get(Clip, tr.clip_id)
            if not clip:
                continue
            if case_filter and clip.case_id != case_filter:
                continue
            case = s.get(Case, clip.case_id)
            top_faces = [s.get(FaceRow, fid) for fid in r.get("top_face_ids", [])]
            top_faces = [f for f in top_faces if f is not None]
            if not top_faces:
                top_faces = s.exec(
                    select(FaceRow).where(FaceRow.track_id == tid).order_by(FaceRow.total.desc()).limit(3)
                ).all()
            if not top_faces:
                continue
            primary = top_faces[0]
            results.append(
                {
                    "rank": 0,
                    "score": score,
                    "band": band_of(score, bands) or "below",
                    "template_sim": r.get("template_sim"),
                    "top3_mean": r.get("top3_mean"),
                    "track_id": tid,
                    "track_no": tr.track_no,
                    "case_id": clip.case_id,
                    "case_ref": case.ref_no if case else "",
                    "clip_id": clip.id,
                    "clip_name": clip.orig_name,
                    "face_id": primary.id,
                    "grade": primary.grade,
                    "total": round(float(primary.total), 2),
                    "pts": round(float(primary.pts), 2),
                    "wall_time": primary.wall_time,
                    "crop_path": str(paths.absp(primary.crop_path)) if primary.crop_path else None,
                    "aligned_path": str(paths.absp(primary.aligned_path)) if primary.aligned_path else None,
                    "frame_path": str(paths.absp(primary.frame_path)) if primary.frame_path else None,
                    "top_face_ids": [f.id for f in top_faces],
                }
            )
            if len(results) >= top_k:
                break

        for i, item in enumerate(results, 1):
            item["rank"] = i
        return results


def _search_faces(
    idx: FaceIndex, q: np.ndarray, bands: dict, top_k: int, min_score: float | None, case_id_filter: str | None
) -> list[dict]:
    n_f = idx.faces.ntotal
    if not n_f:
        return []
    limit = min(n_f, MAX_LIMIT) if case_id_filter else min(max(top_k, 1), n_f, MAX_LIMIT)
    hits = idx.c.search(
        FACES,
        data=[q.astype(np.float32).ravel().tolist()],
        anns_field="vector",
        limit=limit,
        search_params={"metric_type": "IP"},
        output_fields=["id", "track_id"],
    )[0]

    with read_session() as s:
        case_filter = _resolve_case_filter(s, case_id_filter)
        results: list[dict] = []
        for h in hits:
            score = float(h["distance"])
            if min_score is not None and score < min_score:
                continue
            fid = int(h["id"])
            f = s.get(FaceRow, fid)
            if not f:
                continue
            tr = s.get(Track, f.track_id)
            clip = s.get(Clip, f.clip_id)
            if not tr or not clip:
                continue
            if case_filter and clip.case_id != case_filter:
                continue
            case = s.get(Case, clip.case_id)
            results.append(
                {
                    "rank": 0,
                    "score": score,
                    "band": band_of(score, bands) or "below",
                    "template_sim": None,
                    "top3_mean": None,
                    "track_id": tr.id,
                    "track_no": tr.track_no,
                    "case_id": clip.case_id,
                    "case_ref": case.ref_no if case else "",
                    "clip_id": clip.id,
                    "clip_name": clip.orig_name,
                    "face_id": f.id,
                    "grade": f.grade,
                    "total": round(float(f.total), 2),
                    "pts": round(float(f.pts), 2),
                    "wall_time": f.wall_time,
                    "crop_path": str(paths.absp(f.crop_path)) if f.crop_path else None,
                    "aligned_path": str(paths.absp(f.aligned_path)) if f.aligned_path else None,
                    "frame_path": str(paths.absp(f.frame_path)) if f.frame_path else None,
                    "top_face_ids": [f.id],
                }
            )
            if len(results) >= top_k:
                break

        for i, item in enumerate(results, 1):
            item["rank"] = i
        return results


def _bgr_to_pil(img_bgr: np.ndarray, size: tuple[int, int]) -> Image.Image:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    pil.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (24, 24, 27))
    ox = (size[0] - pil.width) // 2
    oy = (size[1] - pil.height) // 2
    canvas.paste(pil, (ox, oy))
    return canvas


def _load_thumb(path_str: str | None, size: tuple[int, int]) -> Image.Image:
    if path_str and Path(path_str).exists():
        img = cv2.imread(path_str)
        if img is not None:
            return _bgr_to_pil(img, size)
    return Image.new("RGB", size, (39, 39, 42))


def _truncate(text: str, max_chars: int) -> str:
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."


def _build_montage(
    query_crop: np.ndarray,
    query_aligned: np.ndarray,
    query_label: str,
    matches: list[dict],
    mode: str,
    n_faces_idx: int,
    n_tmpl_idx: int,
    bands: dict,
    out_path: Path,
) -> Path:
    cols = min(5, max(1, len(matches))) if matches else 1
    rows = max(1, (len(matches) + cols - 1) // cols) if matches else 1
    card_w, card_h = 260, 315
    pad = 18
    header_h = 160
    width = max(760, pad + cols * (card_w + pad))
    height = header_h + pad + rows * (card_h + pad)

    canvas = Image.new("RGB", (width, height), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(20)
    f_bold = _load_font(15)
    f_small = _load_font(13)

    # Header: query face + index summary
    draw.rectangle([0, 0, width, header_h], fill=(30, 41, 59))
    q_crop_pil = _bgr_to_pil(query_crop, (116, 116))
    q_align_pil = _bgr_to_pil(query_aligned, (116, 116))
    canvas.paste(q_crop_pil, (pad, 22))
    canvas.paste(q_align_pil, (pad + 126, 22))
    draw.text((pad, 140), "Query Crop", fill=(148, 163, 184), font=f_small)
    draw.text((pad + 126, 140), "Aligned 112x112", fill=(148, 163, 184), font=f_small)

    info_x = pad + 266
    draw.text((info_x, 22), "Face Index Similarity Search", fill=(248, 250, 252), font=f_title)
    draw.text((info_x, 54), f"Query: {_truncate(query_label, 68)}", fill=(203, 213, 225), font=f_small)
    draw.text(
        (info_x, 78),
        f"Mode: {mode}   |   Milvus Index: {n_faces_idx} faces, {n_tmpl_idx} templates   |   Matches: {len(matches)}",
        fill=(148, 163, 184),
        font=f_small,
    )
    draw.text(
        (info_x, 102),
        f"Bands -> strong >= {bands['strong']:.2f}   possible >= {bands['possible']:.2f}   weak >= {bands['weak']:.2f}",
        fill=(148, 163, 184),
        font=f_small,
    )

    if not matches:
        draw.text((pad, header_h + 40), "No matching faces found in the index.", fill=(248, 113, 113), font=f_title)
    else:
        for idx_m, m in enumerate(matches):
            r = idx_m // cols
            c = idx_m % cols
            x = pad + c * (card_w + pad)
            y = header_h + pad + r * (card_h + pad)
            band_key = None if m["band"] == "below" else m["band"]
            color = BAND_COLORS.get(band_key, (148, 163, 184))

            draw.rounded_rectangle([x, y, x + card_w, y + card_h], radius=10, fill=(30, 41, 59), outline=color, width=2)

            # Primary crop thumbnail + small aligned thumbnail
            crop_thumb = _load_thumb(m["crop_path"] or m["aligned_path"], (148, 148))
            align_thumb = _load_thumb(m["aligned_path"] or m["crop_path"], (84, 84))
            canvas.paste(crop_thumb, (x + 12, y + 12))
            canvas.paste(align_thumb, (x + 166, y + 12))
            draw.text((x + 166, y + 102), f"Face #{m['face_id']}", fill=(203, 213, 225), font=f_small)
            draw.text((x + 166, y + 120), f"Grade {m['grade']}", fill=(203, 213, 225), font=f_small)
            draw.text((x + 166, y + 138), f"Q={m['total']:.1f}", fill=(148, 163, 184), font=f_small)

            # Score badge
            badge_y = y + 168
            draw.rounded_rectangle([x + 12, badge_y, x + card_w - 12, badge_y + 28], radius=6, fill=color)
            draw.text(
                (x + 20, badge_y + 5),
                f"#{m['rank']}  sim={m['score']:.3f}  [{m['band'].upper()}]",
                fill=(15, 23, 42),
                font=f_bold,
            )

            # Metadata lines
            ty = badge_y + 38
            draw.text((x + 12, ty), f"Clip: {_truncate(m['clip_name'], 27)}", fill=(241, 245, 249), font=f_small)
            draw.text(
                (x + 12, ty + 20),
                f"Track #{m['track_no']} (id={m['track_id']})   Case: {_truncate(m['case_ref'] or m['case_id'], 12)}",
                fill=(203, 213, 225),
                font=f_small,
            )
            when = m["wall_time"] or f"pts={m['pts']:.1f}s"
            draw.text((x + 12, ty + 40), f"Time: {_truncate(str(when), 26)}", fill=(148, 163, 184), font=f_small)
            if m["template_sim"] is not None or m["top3_mean"] is not None:
                ts = f"{m['template_sim']:.3f}" if m["template_sim"] is not None else "-"
                tm = f"{m['top3_mean']:.3f}" if m["top3_mean"] is not None else "-"
                draw.text((x + 12, ty + 60), f"tmpl={ts}  top3={tm}", fill=(148, 163, 184), font=f_small)
            else:
                draw.text((x + 12, ty + 60), f"matched faces: {m['top_face_ids']}", fill=(148, 163, 184), font=f_small)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def _open_file(path: Path) -> None:
    try:
        if os.name == "nt":
            os.startfile(str(path))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except Exception as exc:  # noqa: BLE001
        print(f"Note: could not open image viewer automatically ({exc}).", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description="Match a face image against the indexed Milvus faces database.")
    ap.add_argument("image", type=Path, help="Path to the input face image (photo, CCTV frame, or crop)")
    ap.add_argument("--top-k", "-k", type=int, default=10, help="Number of similar results to show (default: 10)")
    ap.add_argument(
        "--mode",
        choices=["tracks", "faces"],
        default="tracks",
        help="'tracks' uses FaceIndex.search (templates + top3 faces); 'faces' ranks individual face crops",
    )
    ap.add_argument("--min-score", type=float, default=None, help="Optional minimum cosine similarity filter")
    ap.add_argument("--case-id", default=None, help="Restrict matches to a specific case ID or ref_no")
    ap.add_argument(
        "--face-index",
        type=int,
        default=None,
        help="If the input image has multiple faces, pick the Nth largest (0-based, default: 0)",
    )
    ap.add_argument(
        "--already-aligned", action="store_true", help="Treat the input image as an already-aligned 112x112 face crop"
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output path for the visual comparison PNG (default: data/scratch/face_match_<name>.png)",
    )
    ap.add_argument("--no-show", action="store_true", help="Do not open the saved visual comparison image")
    ap.add_argument("--json", action="store_true", help="Print full match results as JSON")
    args = ap.parse_args()

    img_path = args.image.resolve()
    if not img_path.exists():
        raise SystemExit(f"Error: input image not found: {img_path}")
    img = cv2.imread(str(img_path))
    if img is None:
        raise SystemExit(f"Error: could not decode image: {img_path}")

    cfg = get_config()
    reg = get_registry(cfg)
    query_crop, aligned, n_det = _detect_and_align(img, reg, args.face_index, args.already_aligned)
    q = emb.embed(reg, [aligned], enhanced=[False], searchable=[True])[0]

    idx = FaceIndex()
    n_faces_idx = idx.faces.ntotal
    n_tmpl_idx = idx.templates.ntotal
    bands, calibrated = effective_bands(dict(cfg.search.bands))

    if args.mode == "tracks":
        matches = _search_tracks(idx, q, bands, args.top_k, args.min_score, args.case_id)
    else:
        matches = _search_faces(idx, q, bands, args.top_k, args.min_score, args.case_id)

    out_path = args.out or (paths.root() / "scratch" / f"face_match_{img_path.stem}.png")
    _build_montage(query_crop, aligned, str(img_path), matches, args.mode, n_faces_idx, n_tmpl_idx, bands, out_path)

    if args.json:
        print(
            json.dumps(
                {
                    "query": str(img_path),
                    "faces_detected": n_det,
                    "mode": args.mode,
                    "index": {"faces": n_faces_idx, "templates": n_tmpl_idx},
                    "bands": bands,
                    "calibrated": calibrated,
                    "montage": str(out_path),
                    "matches": matches,
                },
                indent=2,
            )
        )
    else:
        print(f"Query: {img_path} (detected {n_det} face(s))")
        print(f"Index: {n_faces_idx} faces, {n_tmpl_idx} track templates | mode={args.mode}")
        print(
            f"Bands: strong>={bands['strong']:.2f}, possible>={bands['possible']:.2f}, weak>={bands['weak']:.2f} "
            f"({'calibrated' if calibrated else 'defaults'})"
        )
        if not matches:
            print("No similar faces matched your criteria.")
        else:
            print("-" * 100)
            for m in matches:
                when = m["wall_time"] or f"pts={m['pts']:.1f}s"
                print(
                    f"#{m['rank']:>2}  sim={m['score']:.4f} [{m['band']:<8}]  "
                    f"clip={m['clip_name']}  track={m['track_no']} (id={m['track_id']})  "
                    f"face={m['face_id']} (grade={m['grade']}, Q={m['total']:.1f})  time={when}"
                )
                print(f"     crop:    {m['crop_path']}")
                if m["frame_path"]:
                    print(f"     frame:   {m['frame_path']}")
            print("-" * 100)
        print(f"Comparison image saved to: {out_path}")

    if not args.no_show:
        _open_file(out_path)


if __name__ == "__main__":
    main()
