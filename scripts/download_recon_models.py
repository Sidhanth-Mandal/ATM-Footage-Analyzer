"""Download the third-party weights used by multi-view face reconstruction.

Everything goes under C:/ATMCCTV (override with ATMCCTV_ROOT). Safe to re-run: existing files are skipped.

    python scripts/download_recon_models.py            # everything
    python scripts/download_recon_models.py realdenseface codeformer
"""

from __future__ import annotations

import os
import shutil
import sys
import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(os.environ.get("ATMCCTV_ROOT", "C:/ATMCCTV"))
REPOS = ROOT / "repos"
MODELS = ROOT / "models" / "recon"
PROJECT = Path(__file__).resolve().parents[1]


def realdenseface() -> None:
    dst = REPOS / "RealDenseFace"
    snapshot_download("LinzhouLi/RealDenseFace", local_dir=dst, allow_patterns=["weights/*", "checksums.sha256"])
    flame_dst = dst / "weights" / "flame" / "flame2023.pkl"
    if not flame_dst.exists():
        src = PROJECT / "FLAME2023" / "flame2023.pkl"
        if not src.exists():
            raise FileNotFoundError(f"FLAME model not found at {src}; download flame2023.pkl from flame.is.tue.mpg.de")
        flame_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, flame_dst)


def instantrestore() -> None:
    hf_hub_download("hwdz15508/InstantRestore", "final_model_ckpt.pt", local_dir=MODELS / "instantrestore")
    snapshot_download(
        "stabilityai/sd-turbo",
        local_dir=MODELS / "sd-turbo",
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "tokenizer/*",
            "text_encoder/config.json",
            "text_encoder/model.fp16.safetensors",
            "unet/config.json",
            "unet/diffusion_pytorch_model.fp16.safetensors",
            "vae/config.json",
            "vae/diffusion_pytorch_model.fp16.safetensors",
        ],
    )
    snapshot_download(
        "stabilityai/sd-vae-ft-mse",
        local_dir=MODELS / "sd-vae-ft-mse",
        allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"],
    )


def osdface() -> None:
    snapshot_download(
        "alecccdd/OSDFace",
        local_dir=MODELS / "osdface",
        allow_patterns=["associate_2.ckpt", "embedding_change_weights.pth", "pytorch_lora_weights.safetensors"],
    )
    # Stability removed the official SD 2.1 base repo; this is a byte-identical community mirror.
    snapshot_download(
        "sd2-community/stable-diffusion-2-1-base",
        local_dir=MODELS / "sd21-base",
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "unet/config.json",
            "unet/diffusion_pytorch_model.fp16.safetensors",
            "vae/config.json",
            "vae/diffusion_pytorch_model.fp16.safetensors",
        ],
    )


def codeformer() -> None:
    p = MODELS / "codeformer" / "codeformer.pth"
    if p.exists():
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    url = "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth"
    tmp = p.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(p)


ALL = {"realdenseface": realdenseface, "instantrestore": instantrestore, "osdface": osdface, "codeformer": codeformer}

if __name__ == "__main__":
    names = sys.argv[1:] or list(ALL)
    for n in names:
        print(f"== {n}", flush=True)
        ALL[n]()
    print("done")
