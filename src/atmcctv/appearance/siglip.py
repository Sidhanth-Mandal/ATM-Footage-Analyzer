"""SigLIP 2 image/text encoder (768-d, L2-normalised) for appearance search.

Images are encoded on the GPU in FP16 by the worker; query texts are encoded by the API on the CPU (the text
tower alone is small, and keeps the API off the GPU the worker and llama-server share).
"""

from __future__ import annotations

import threading

import cv2
import numpy as np

from ..settings import get_config, models_dir

_lock = threading.Lock()


def model_path():
    name = str((get_config().get("appearance") or {}).get("siglip", "hf/siglip2-base-patch16-384"))
    return models_dir() / name


class SigLIP:
    def __init__(self, device: str = "cuda", fp16: bool = True):
        import torch

        self.torch = torch
        self.device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        self.dtype = torch.float16 if (fp16 and self.device != "cpu") else torch.float32
        from transformers import AutoModel, AutoProcessor

        p = str(model_path())
        self.proc = AutoProcessor.from_pretrained(p, local_files_only=True)
        self.model = AutoModel.from_pretrained(p, local_files_only=True, dtype=self.dtype).to(self.device).eval()

    @staticmethod
    def _unit(f) -> np.ndarray:
        if not hasattr(f, "norm"):
            f = getattr(f, "pooler_output", None) if hasattr(f, "pooler_output") else f[0]
        f = f / f.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return f.float().cpu().numpy()

    def encode_images(self, bgr: list[np.ndarray], batch: int = 32) -> np.ndarray:
        from PIL import Image

        out = []
        with self.torch.inference_mode():
            for i in range(0, len(bgr), batch):
                pils = [Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for im in bgr[i : i + batch]]
                x = self.proc(images=pils, return_tensors="pt").to(self.device)
                x["pixel_values"] = x["pixel_values"].to(self.dtype)
                out.append(self._unit(self.model.get_image_features(**x)))
        return np.concatenate(out) if out else np.zeros((0, 768), np.float32)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        with self.torch.inference_mode():
            x = self.proc(text=texts, padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(
                self.device
            )
            return self._unit(self.model.get_text_features(**x))


_text_model: SigLIP | None = None


def text_encoder() -> SigLIP:
    """CPU SigLIP for query texts (loaded once per process)."""
    global _text_model
    with _lock:
        if _text_model is None:
            _text_model = SigLIP(device="cpu", fp16=False)
        return _text_model


def mean_unit(v: np.ndarray) -> np.ndarray:
    m = v.mean(axis=0)
    return (m / max(float(np.linalg.norm(m)), 1e-8)).astype(np.float32)
