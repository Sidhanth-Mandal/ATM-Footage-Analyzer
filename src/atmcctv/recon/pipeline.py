"""Orchestrates one reconstruction: stage 1 in-process, stages 3 and 4 as isolated GPU subprocesses (separate
venv, CUDA context destroyed on exit so the 8 GB GPU is fully reclaimed), stage 5 in-process.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import verify as V

log = logging.getLogger(__name__)
EXT = Path(__file__).resolve().parent / "ext"


class ReconError(Exception):
    """Expected failure with a user-facing message."""


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _run_ext(
    cfg, script: str, args: list[str], wd: Path, progress: Callable[[float, str], None] | None, lo: float, hi: float
) -> None:
    py = Path(str(cfg.recon.python))
    if not py.exists():
        raise ReconError(f"reconstruction environment not found at {py} (see docs/face_reconstruction.md)")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    env.update(
        {"PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONUNBUFFERED": "1"}
    )
    cmd = [str(py), "-u", str(EXT / script), *args]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    logf = open(wd / f"{Path(script).stem}.log", "w", encoding="utf-8")
    p = subprocess.Popen(
        cmd,
        cwd=str(wd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        creationflags=flags,
    )
    timed_out = threading.Event()

    def _kill():
        timed_out.set()
        p.kill()

    timer = threading.Timer(float(cfg.recon.timeout_s), _kill)
    timer.start()
    err = None
    try:
        for line in p.stdout:
            logf.write(line)
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if "error" in msg:
                err = msg["error"]
            elif "progress" in msg and progress:
                progress(lo + (hi - lo) * float(msg["progress"]), str(msg.get("msg", "")))
        rc = p.wait()
    except BaseException:  # cancellation (or anything else) -> never leave a GPU process behind
        p.kill()
        p.wait()
        raise
    finally:
        timer.cancel()
        logf.close()
    if timed_out.is_set():
        raise ReconError(f"{script} exceeded {cfg.recon.timeout_s}s")
    if rc != 0:
        raise ReconError(f"{script} failed: {err or f'exit code {rc}, see {wd / (Path(script).stem + ".log")}'}")


def run_geom(cfg, wd: Path, progress=None, lo: float = 0.0, hi: float = 1.0) -> dict:
    rc = cfg.recon
    _run_ext(
        cfg,
        "geom.py",
        [
            "--workdir",
            str(wd),
            "--rdf",
            str(rc.realdenseface_dir),
            "--uv_size",
            str(rc.uv_size),
            "--render_size",
            str(rc.render_size),
        ],
        wd,
        progress,
        lo,
        hi,
    )
    return json.loads((wd / "stage3.json").read_text(encoding="utf-8"))


def restore_tasks(cfg) -> list[dict]:
    rc = cfg.recon
    tasks = [
        {
            "name": "B_visual_codeformer",
            "method": "codeformer",
            "input": "stage3/A0_filled_512.png",
            "w": float(rc.visual_codeformer_w),
        }
    ]
    if osdface_ready(cfg):
        tasks.append({"name": "B_visual_osdface", "method": "osdface", "input": "stage3/A0_filled_512.png"})
    return tasks


def _safetensors_complete(p: Path) -> bool:
    """True when the file is as long as its own header says (guards against partial downloads)."""
    try:
        size = p.stat().st_size
        with open(p, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if n <= 0 or n > 100_000_000 or 8 + n > size:
                return False
            hdr = json.loads(f.read(n))
        end = max((v["data_offsets"][1] for k, v in hdr.items() if k != "__metadata__"), default=0)
        return size == 8 + n + end
    except (OSError, ValueError, KeyError):
        return False


def osdface_ready(cfg) -> bool:
    w = Path(str(cfg.recon.weights_dir))
    need = [
        w / "osdface/associate_2.ckpt",
        w / "osdface/embedding_change_weights.pth",
        w / "sd21-base/unet/config.json",
        w / "sd21-base/vae/config.json",
    ]
    return all(p.exists() for p in need) and all(
        _safetensors_complete(p)
        for p in (
            w / "osdface/pytorch_lora_weights.safetensors",
            w / "sd21-base/unet/diffusion_pytorch_model.fp16.safetensors",
            w / "sd21-base/vae/diffusion_pytorch_model.fp16.safetensors",
        )
    )


def run_restore(cfg, wd: Path, progress=None, lo: float = 0.0, hi: float = 1.0) -> dict:
    rc = cfg.recon
    tf = wd / "stage4_tasks.json"
    tf.write_text(json.dumps(restore_tasks(cfg), indent=2), encoding="utf-8")
    _run_ext(
        cfg,
        "restore.py",
        [
            "--workdir",
            str(wd),
            "--tasks",
            str(tf),
            "--codeformer",
            str(rc.codeformer_dir),
            "--osdface",
            str(rc.osdface_dir),
            "--weights",
            str(rc.weights_dir),
        ],
        wd,
        progress,
        lo,
        hi,
    )
    return json.loads((wd / "stage4.json").read_text(encoding="utf-8"))


# name: (short label, banner title, colour, footer, track)
OUTPUTS = {
    "A0_fused": (
        "A0 fused frontal (observed pixels)",
        "RECONSTRUCTED FROM {n} CCTV FRAMES - NOT AN ORIGINAL IMAGE",
        V.AMBER,
        "Track A | hatched grey = never seen by the camera",
        "A",
    ),
    "A1_forensic": (
        "A1 fused + fine detail",
        "RECONSTRUCTED + GFPGAN fine detail - NOT AN ORIGINAL IMAGE",
        V.AMBER,
        "Track A | shape and tone from camera pixels, only fine texture added",
        "A",
    ),
    "B_visual_gfpgan": (
        "B GFPGAN v1.4",
        "AI-RESTORED (GFPGAN v1.4) - VISUAL AID ONLY, NOT EVIDENCE",
        V.RED,
        "Track B | unseen areas mirrored/inpainted, detail synthesised",
        "B",
    ),
    "B_visual_codeformer": (
        "B CodeFormer w={w}",
        "AI-RESTORED (CodeFormer w={w}) - VISUAL AID ONLY, NOT EVIDENCE",
        V.RED,
        "Track B | unseen areas mirrored/inpainted, detail synthesised",
        "B",
    ),
    "B_visual_osdface": (
        "B OSDFace",
        "AI-RESTORED (OSDFace one-step diffusion) - VISUAL AID ONLY, NOT EVIDENCE",
        V.RED,
        "Track B | unseen areas mirrored/inpainted, detail synthesised",
        "B",
    ),
}


def _gfpgan512(session, img: np.ndarray) -> np.ndarray:
    x = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = ((x - 0.5) / 0.5).transpose(2, 0, 1)[None]
    y = session.run(None, {session.get_inputs()[0].name: x.astype(np.float32)})[0][0]
    y = ((np.clip(y, -1, 1) + 1) / 2 * 255).transpose(1, 2, 0).round().astype(np.uint8)
    return cv2.cvtColor(y, cv2.COLOR_RGB2BGR)


def _detail_transfer(base: np.ndarray, restored: np.ndarray, sigma: float) -> np.ndarray:
    """Low frequencies (shape, tone, shading) from the camera-derived image, only high frequencies from the
    restorer."""
    b, r = base.astype(np.float32), restored.astype(np.float32)
    out = cv2.GaussianBlur(b, (0, 0), sigma) + (r - cv2.GaussianBlur(r, (0, 0), sigma))
    return out.clip(0, 255).round().astype(np.uint8)


def _blend(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    return (alpha * a.astype(np.float32) + (1 - alpha) * b.astype(np.float32)).round().astype(np.uint8)


def finalize(cfg, registry, wd: Path, context: dict, progress=None, lo: float = 0.0, hi: float = 1.0) -> dict:
    """Stage 5: build outputs, closed-loop identity audit (auto blend-back on drift), label + hash, manifest,
    contact sheet."""
    rc = cfg.recon
    vc = rc.verify
    man = json.loads((wd / "stage1.json").read_text(encoding="utf-8"))
    geom = json.loads((wd / "stage3.json").read_text(encoding="utf-8"))
    rest = (
        json.loads((wd / "stage4.json").read_text(encoding="utf-8")) if (wd / "stage4.json").exists() else {"tasks": {}}
    )
    s3 = wd / "stage3"
    a0 = cv2.imread(str(s3 / "A0_512.png"))
    a0f = cv2.imread(str(s3 / "A0_filled_512.png"))
    seen = cv2.imread(str(s3 / "observed_mask_512.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    seen = cv2.GaussianBlur(seen, (0, 0), 2.0)[..., None]

    ids = np.load(wd / "stage1" / "identity.npz")
    cents = {"adaface": ids["adaface"], "arcface": ids["arcface"]}
    raw_med = {m: float(man["identity"][m]["raw_median"]) for m in ("adaface", "arcface")}
    if progress:
        progress(lo + 0.05 * (hi - lo), "identity audit (AdaFace + ArcFace)")
    aud = V.Auditor(registry, a0f, cents, raw_med, vc)

    # raw restorations (B candidates): GFPGAN runs here (ONNX), the others came from the recon env
    raw_b: dict[str, tuple[np.ndarray, dict]] = {}
    gf = _gfpgan512(registry.gfpgan(), a0f)
    raw_b["B_visual_gfpgan"] = (gf, {"method": "gfpgan_v1.4_onnx"})
    for name, t in rest.get("tasks", {}).items():
        if t.get("ok") and name in OUTPUTS:
            raw_b[name] = (cv2.imread(str(wd / t["path"])), {"method": t["method"], **t.get("params", {})})

    clean: dict[str, tuple[np.ndarray, dict, dict]] = {"A0_fused": (a0, aud.baseline, {})}
    # A1: camera low frequencies + GFPGAN high frequencies, restored only where the camera saw the face
    a1 = _detail_transfer(a0f, gf, float(rc.forensic_detail_sigma))
    a1 = (a1.astype(np.float32) * seen + a0.astype(np.float32) * (1 - seen)).round().astype(np.uint8)
    a1_aud = aud.score(_detail_transfer(a0f, gf, float(rc.forensic_detail_sigma)))
    clean["A1_forensic"] = (
        a1,
        a1_aud,
        {"method": "detail_transfer", "detail_source": "gfpgan_v1.4_onnx", "sigma_px": float(rc.forensic_detail_sigma)},
    )
    # B: closed loop. Full strength first; on identity drift, blend back towards A0 and re-audit.
    for name, (img, params) in raw_b.items():
        tried = []
        best = None
        for alpha in [float(a) for a in rc.blend_back]:
            cand = img if alpha >= 1.0 else _blend(img, a0f, alpha)
            r = aud.score(cand)
            tried.append({"alpha": alpha, "verdict": r["verdict"], "min_ratio": r.get("min_ratio")})
            key = (V.VERDICT_RANK.get(r["verdict"], -1), alpha)
            if best is None or key > best[0]:
                best = (key, cand, r, alpha)
            if r["verdict"] == "PASS":
                break
        _, cand, r, alpha = best
        r = {**r, "blend_alpha": alpha, "attempts": tried}
        clean[name] = (cand, r, {**params, "blend_alpha": alpha})
        if progress:
            progress(lo + (0.1 + 0.5 * len(clean) / (len(raw_b) + 2)) * (hi - lo), f"audited {name}")

    clean_dir = wd / "clean"
    final_dir = wd / "final"
    clean_dir.mkdir(exist_ok=True)
    final_dir.mkdir(exist_ok=True)
    n_used = len(geom["used_keyframes"])
    src_hashes = {kf["frame_path"]: _sha(wd / kf["frame_path"]) for kf in man["keyframes"]}
    finals: dict[str, dict] = {}
    for name, (img, a, params) in clean.items():
        cv2.imwrite(str(clean_dir / f"{name}.png"), img)
        short, title, colour, footer, track = OUTPUTS[name]
        w = params.get("w", "")
        verdict = a.get("verdict", "-")
        extra = f" | blended {params['blend_alpha']:.2f} with A0" if params.get("blend_alpha", 1.0) < 1.0 else ""
        foot = f"{footer} | audit {verdict}{extra}"
        lab = V.label(img, title.format(n=n_used, w=w), foot, colour)
        meta = {
            "output": name,
            "track": track,
            "params": params,
            "audit": a,
            "source_frames_sha256": src_hashes,
            "context": context,
            "warning": "Reconstruction from multiple CCTV frames. Not an original image. "
            "Investigative visual aid only; never used for matching.",
        }
        p = final_dir / f"{name}.png"
        p.write_bytes(V.png_bytes(lab, meta))
        finals[name] = {
            "short": short.format(w=w),
            "track": track,
            "path": f"final/{name}.png",
            "clean": f"clean/{name}.png",
            "sha256": _sha(p),
            "audit": a,
            "params": params,
        }
    cov = cv2.imread(str(s3 / "coverage_512.png"))
    cov_l = V.label(
        cov,
        "COVERAGE: how well each part of the face was seen",
        "dark blue = never seen, red = seen well in several views",
        V.GREY,
    )
    (final_dir / "coverage.png").write_bytes(V.png_bytes(cov_l, {"output": "coverage"}))
    if progress:
        progress(lo + 0.85 * (hi - lo), "contact sheet")
    header = f"Track {context.get('track_no', '?')} | {context.get('clip', '')} | {n_used} keyframes used"
    sub = (
        f"facial coverage {geom['facial_uv_coverage_ratio']:.0%} | mirror-filled {geom['mirror_filled_ratio']:.0%}"
        f" | inpainted {geom['inpainted_ratio']:.0%} | reconstruction agreement "
        f"{aud.baseline['reconstruction_agreement']:.2f} ({aud.baseline['reconstruction_confidence']})"
    )
    sheet = V.contact_sheet(wd, man, geom, finals, header, sub)
    (final_dir / "contact_sheet.png").write_bytes(V.png_bytes(sheet, {"output": "contact_sheet"}))

    # primary visual output: strongest Track-B result that passes the audit, else the forensic track
    ranked = [n for n, f in finals.items() if f["track"] == "B" and f["audit"].get("verdict") == "PASS"]
    ranked.sort(key=lambda n: (-finals[n]["params"].get("blend_alpha", 1.0), -finals[n]["audit"].get("min_ratio", 0)))
    primary = ranked[0] if ranked else "A1_forensic"
    result = {
        "schema_version": "1.0",
        "outputs": finals,
        "primary": primary,
        "reconstruction": aud.baseline,
        "coverage": {"path": "final/coverage.png", "sha256": _sha(final_dir / "coverage.png")},
        "contact_sheet": {"path": "final/contact_sheet.png", "sha256": _sha(final_dir / "contact_sheet.png")},
        "keyframes": [
            {
                k: kf[k]
                for k in (
                    "index",
                    "pts",
                    "frame_idx",
                    "yaw",
                    "pitch",
                    "roll",
                    "pose_bin",
                    "iod",
                    "fiqa_raw",
                    "quality_total",
                    "grade",
                    "utility",
                    "crop_path",
                    "flags",
                )
            }
            | {
                "used": kf["index"] in geom["used_keyframes"],
                **{k: v for k, v in geom["per_keyframe"][kf["index"]].items() if k != "kf"},
            }
            for kf in man["keyframes"]
        ],
        "pose_bins": man["pose_bins"],
        "faces_detected": man["faces_detected"],
        "faces_scored": man["faces_scored"],
        "geometry": {
            k: geom[k]
            for k in (
                "geometry_engine",
                "camera_fov_y_deg",
                "facial_uv_coverage_ratio",
                "mirror_filled_ratio",
                "inpainted_ratio",
                "peak_vram_mb",
                "elapsed_s",
            )
        },
        "restoration": {k: {kk: vv for kk, vv in v.items() if kk != "trace"} for k, v in rest.get("tasks", {}).items()},
        "identity_baseline": man["identity"],
        "audit_policy": {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in vc.items()},
        "notes": [
            "Visual aid for investigators. Not an original image and never embedded, indexed or searched.",
            "Track A keeps the camera's pixels (fused from several angles onto one face model).",
            "Track B adds AI-generated detail and fills unseen areas; use it only with Track A and the source frames.",
        ],
    }
    (wd / "manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if progress:
        progress(hi, "done")
    return result
