"""Download and cache every model weight in models/ so the app runs offline.

Usage:  python scripts/download_models.py [--skip-gfpgan] [--skip-appearance]

Appearance stage weights: SigLIP 2 (Hugging Face, saved under models/hf/) and Qwen3-VL-4B GGUF + mmproj
(models/vlm/). llama-server itself comes from a llama.cpp CUDA release unpacked to <tools>/llama.cpp/.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from atmcctv.settings import get_config, models_dir  # noqa: E402

GFPGAN_SOURCES = [
    "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/gfpgan_1.4.onnx",
    "https://huggingface.co/HowToSD/GFPGAN-ONNX/resolve/main/GFPGANv1.4.onnx",
]
QWEN_REPO = "Qwen/Qwen3-VL-4B-Instruct-GGUF"
SIGLIP_REPO = "google/siglip2-base-patch16-384"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(urls: list[str], dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  cached {dest.name}")
        return
    for url in urls:
        try:
            print(f"  downloading {url}")
            tmp = dest.with_suffix(dest.suffix + ".part")
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.replace(dest)
            return
        except Exception as e:  # try next source
            print(f"  failed: {e}")
    raise SystemExit(f"could not download {dest.name}")


def appearance(cfg, mdir: Path) -> None:
    from huggingface_hub import hf_hub_download, snapshot_download

    sig = mdir / str((cfg.get("appearance") or {}).get("siglip", "hf/siglip2-base-patch16-384"))
    if not (sig / "model.safetensors").exists():
        print(f"SigLIP 2 -> {sig}")
        snapshot_download(SIGLIP_REPO, local_dir=str(sig))
    else:
        print(f"  cached {sig.name}")
    v = cfg.get("vlm") or {}
    for rel in (
        v.get("model", "vlm/Qwen3VL-4B-Instruct-Q4_K_M.gguf"),
        v.get("mmproj", "vlm/mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf"),
    ):
        dest = mdir / rel
        if dest.exists():
            print(f"  cached {dest.name}")
            continue
        print(f"Qwen3-VL {dest.name} -> {dest.parent}")
        hf_hub_download(QWEN_REPO, Path(rel).name, local_dir=str(dest.parent))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-gfpgan", action="store_true")
    ap.add_argument("--skip-appearance", action="store_true")
    args = ap.parse_args()

    cfg = get_config()
    mdir = models_dir(cfg)
    mdir.mkdir(parents=True, exist_ok=True)
    os.environ["UNIFACE_CACHE_DIR"] = str(mdir / "uniface")

    import torch  # noqa: F401  (load CUDA DLLs before onnxruntime)
    from uniface.constants import AdaFaceWeights, EDifFIQAWeights, HeadPoseWeights, ParsingWeights, SCRFDWeights
    from uniface.model_store import verify_model_weights

    print("UniFace weights ->", mdir / "uniface")
    for w in (
        SCRFDWeights.SCRFD_10G_KPS,
        AdaFaceWeights.IR_101,
        EDifFIQAWeights.M,
        HeadPoseWeights.RESNET18,
        ParsingWeights.RESNET18,
    ):
        p = verify_model_weights(w)
        print(f"  {w.value}: {p}")

    print("Ultralytics weights ->", mdir)
    from ultralytics.utils.downloads import attempt_download_asset

    dest = mdir / cfg.models.person_pose
    if not dest.exists():
        attempt_download_asset(str(dest))
    print(f"  {cfg.models.person_pose}: {dest.exists()}")

    if not args.skip_gfpgan:
        print("GFPGAN v1.4 ONNX ->", mdir)
        fetch(GFPGAN_SOURCES, mdir / cfg.models.gfpgan)

    if not args.skip_appearance:
        appearance(cfg, mdir)

    print("RapidOCR models (downloaded by the package on first use)")
    try:
        from rapidocr import RapidOCR

        RapidOCR()
        print("  RapidOCR ready")
    except Exception as e:
        print(f"  RapidOCR init failed: {e}")

    print("\nModel files:")
    for p in sorted(mdir.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(mdir)}  {p.stat().st_size / 1e6:.1f} MB  {sha256(p)[:16]}")


if __name__ == "__main__":
    main()
