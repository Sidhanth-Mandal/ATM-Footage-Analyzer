"""Fast Tier-A Visual Vector Encoder (SigLIP 2) + Qwen3-VL High-Recall DNA Fusion."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

from .config import ATMCCTV_MODELS, PipelineConfig
from .tracking import PersonTracklet


class SigLIP2Profiler:
    """Fast GPU FP16 SigLIP 2 image/text vector encoder for Qdrant visual clothing search."""

    def __init__(self, device: str = "cuda", use_fp16: bool = True, prefer_so400m: bool = False):
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.dtype = torch.float16 if (use_fp16 and self.device == "cuda") else torch.float32
        self.prefer_so400m = prefer_so400m
        self._model = None
        self._proc = None

    def _load(self):
        if self._model is not None:
            return
        base_dir = ATMCCTV_MODELS / "hf" / "siglip2-base-patch16-384"
        so_dir = ATMCCTV_MODELS / "hf" / "siglip2-so400m-patch16-384"
        mpath = str(so_dir if (self.prefer_so400m and so_dir.exists()) else base_dir)
        self._proc = AutoProcessor.from_pretrained(mpath, local_files_only=True)
        self._model = AutoModel.from_pretrained(mpath, local_files_only=True, torch_dtype=self.dtype).to(self.device).eval()

    @staticmethod
    def _to_unit_tensor(feat) -> torch.Tensor:
        if not isinstance(feat, torch.Tensor):
            feat = getattr(feat, "pooler_output", None) if hasattr(feat, "pooler_output") else feat[0]
        return feat / feat.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    @torch.inference_mode()
    def encode_images(self, bgr_images: list[np.ndarray]) -> np.ndarray:
        self._load()
        pils = [Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for im in bgr_images]
        inputs = self._proc(images=pils, return_tensors="pt").to(self.device)
        if "pixel_values" in inputs and inputs["pixel_values"].dtype != self.dtype:
            inputs["pixel_values"] = inputs["pixel_values"].to(dtype=self.dtype)
        feats = self._to_unit_tensor(self._model.get_image_features(**inputs))
        return feats.float().cpu().numpy()

    @torch.inference_mode()
    def encode_texts(self, texts: list[str]) -> np.ndarray:
        self._load()
        inputs = self._proc(text=texts, padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(self.device)
        feats = self._to_unit_tensor(self._model.get_text_features(**inputs))
        return feats.float().cpu().numpy()


def _norm_label(val: Optional[str]) -> Optional[str]:
    if not val:
        return None
    s = val.strip().lower().replace(" ", "_").replace("-", "_")
    if s in ("none", "null", "n/a", "unknown", ""):
        return None
    aliases = {
        "t_shirt": "t-shirt",
        "tshirt": "t-shirt",
        "dark_blue": "navy_blue",
        "navy": "navy_blue",
        "sky_blue": "light_blue",
        "grey": "gray",
        "dark_gray": "gray",
        "charcoal": "black",
        "tan": "beige",
        "khaki": "beige",
        "mustard": "yellow",
        "gold": "yellow",
    }
    return aliases.get(s, s)


def analyze_tracklet_clothing(
    tracklet: PersonTracklet,
    siglip: SigLIP2Profiler,
    parser=None,  # Kept optional for backwards call compatibility (unused)
    reid=None,    # Kept optional for backwards call compatibility (unused)
    cfg: Optional[PipelineConfig] = None,
) -> dict:
    """Extract SigLIP 2 image vectors for vector search and stage skeleton DNA for Tier-B Qwen3-VL."""
    full_crops: list[np.ndarray] = []
    upper_crops: list[np.ndarray] = []

    for kf in tracklet.keyframes:
        if not kf.crop_path or not Path(kf.crop_path).exists():
            continue
        full_bgr = cv2.imread(kf.crop_path)
        if full_bgr is not None and full_bgr.size > 0:
            full_crops.append(full_bgr)
        if kf.upper_crop_path and Path(kf.upper_crop_path).exists():
            up_bgr = cv2.imread(kf.upper_crop_path)
            if up_bgr is not None and up_bgr.size > 0:
                upper_crops.append(up_bgr)

    if full_crops:
        fb_embs = siglip.encode_images(full_crops)
        vec_siglip_full = np.mean(fb_embs, axis=0)
        vec_siglip_full = (vec_siglip_full / max(float(np.linalg.norm(vec_siglip_full)), 1e-8)).astype(np.float32)
    else:
        vec_siglip_full = np.zeros(768, dtype=np.float32)

    if upper_crops:
        uz_embs = siglip.encode_images(upper_crops)
        vec_siglip_upper = np.mean(uz_embs, axis=0)
        vec_siglip_upper = (vec_siglip_upper / max(float(np.linalg.norm(vec_siglip_upper)), 1e-8)).astype(np.float32)
    else:
        vec_siglip_upper = vec_siglip_full.copy()

    ir_default = "ir_monochrome" if tracklet.spectral_mode == "NIR_GRAYSCALE" else "unknown"
    dna = {
        "track_id": tracklet.track_id,
        "episode_id": tracklet.episode_id,
        "video_path": tracklet.video_path,
        "video_name": tracklet.video_name,
        "start_sec": tracklet.start_sec,
        "end_sec": tracklet.end_sec,
        "visibility_tier": tracklet.visibility_tier,
        "spectral_mode": tracklet.spectral_mode,
        "head_body_ratio": tracklet.head_body_ratio,
        "kinematic_flags": list(tracklet.kinematic_flags),
        "keyframes": [
            {
                "frame_idx": kf.frame_idx,
                "pts_sec": kf.pts_sec,
                "sharpness": kf.sharpness,
                "crop_path": kf.crop_path,
                "upper_crop_path": kf.upper_crop_path,
            }
            for kf in tracklet.keyframes
        ],
        "upper_wear": {
            "primary_type": "unknown",
            "primary_color": ir_default,
            "secondary_color": None,
            "pattern": "unknown",
            "sleeve_length": "unknown",
            "outer_layer": None,
            "visible_text": None,
        },
        "lower_wear": {
            "type": "unknown",
            "primary_color": ir_default,
        },
        "footwear": None,
        "accessories": [],
        "carried_objects": [],
        "indian_attire_tags": [],
        "face_concealment": "none",
        "identifying_details": None,
        "suspicion_flags": list(tracklet.kinematic_flags),
        "summary_text": f"Person track ({tracklet.visibility_tier}, awaiting Qwen3-VL audit)",
    }

    vectors = {
        "siglip2_full": vec_siglip_full,
        "siglip2_upper": vec_siglip_upper,
    }
    return {"dna": dna, "vectors": vectors}


def merge_vlm_into_dna(dna: dict, vlm_out: Optional[dict]) -> dict:
    """Populate DNA directly from High-Recall Qwen3-VL Forensic JSON output."""
    if not vlm_out:
        return dna

    dna["vlm_profile"] = vlm_out
    is_ir = dna.get("spectral_mode") == "NIR_GRAYSCALE"
    uw = dna["upper_wear"]
    lw = dna["lower_wear"]

    v_utype = _norm_label(vlm_out.get("upper_type"))
    if v_utype:
        uw["primary_type"] = v_utype
    if not is_ir:
        v_uc = _norm_label(vlm_out.get("upper_primary_color"))
        v_us = _norm_label(vlm_out.get("upper_secondary_color"))
        if v_uc:
            uw["primary_color"] = v_uc
        if v_us and v_us != v_uc:
            uw["secondary_color"] = v_us
    if vlm_out.get("upper_pattern"):
        uw["pattern"] = vlm_out["upper_pattern"]
    if vlm_out.get("sleeve_length"):
        uw["sleeve_length"] = vlm_out["sleeve_length"]
    uw["visible_text"] = vlm_out.get("visible_text_or_logo")

    v_otype = _norm_label(vlm_out.get("outer_layer_type"))
    v_ocol = _norm_label(vlm_out.get("outer_layer_color"))
    if v_otype:
        uw["outer_layer"] = {"type": v_otype, "primary_color": "ir_monochrome" if is_ir else v_ocol}
    else:
        uw["outer_layer"] = None

    v_ltype = _norm_label(vlm_out.get("lower_type"))
    v_lcol = _norm_label(vlm_out.get("lower_color"))
    if v_ltype:
        lw["type"] = v_ltype
    if not is_ir and v_lcol:
        lw["primary_color"] = v_lcol

    v_ftype = _norm_label(vlm_out.get("footwear_type"))
    v_fcol = _norm_label(vlm_out.get("footwear_color"))
    if v_ftype or v_fcol:
        dna["footwear"] = {"type": v_ftype or "shoes", "primary_color": "ir_monochrome" if is_ir else v_fcol}

    accs = [a for a in (vlm_out.get("accessories") or []) if a and a != "none"]
    dna["accessories"] = sorted(set(accs))

    carried = [c for c in (vlm_out.get("carried_objects") or []) if c and c != "none"]
    dna["carried_objects"] = sorted(set(carried))

    ind = [t for t in (vlm_out.get("indian_attire") or []) if t and t != "none"]
    dna["indian_attire_tags"] = sorted(set(ind))

    conceal = vlm_out.get("face_concealment") or "none"
    dna["face_concealment"] = conceal
    dna["identifying_details"] = vlm_out.get("identifying_details")

    # Derive track suspicion flags from VLM concealment / weapons / tools + kinematic flags
    s_flags = list(dna.get("kinematic_flags") or [])
    if conceal in ("helmet", "mask", "face_mask", "cloth_wrap", "hood_cover"):
        tag = f"FACE_CONCEALMENT_{conceal.upper()}"
        if tag not in s_flags:
            s_flags.append(tag)
    if any(c in ("weapon_sharp", "weapon_firearm", "tools_screwdriver") for c in carried):
        if "SUSPICIOUS_OBJECT_OR_WEAPON" not in s_flags:
            s_flags.append("SUSPICIOUS_OBJECT_OR_WEAPON")
    dna["suspicion_flags"] = sorted(set(s_flags))

    base_sum = (vlm_out.get("bolo_summary") or "").strip()
    extras: list[str] = []
    if dna["accessories"]:
        missing_accs = [a for a in dna["accessories"] if a.replace("_", " ") not in base_sum.lower()]
        if missing_accs:
            extras.append(f"Accessories: {', '.join(missing_accs)}")
    if dna["carried_objects"]:
        missing_car = [c for c in dna["carried_objects"] if c.replace("_", " ") not in base_sum.lower()]
        if missing_car:
            extras.append(f"Holding/Carrying: {', '.join(missing_car)}")
    if uw.get("visible_text"):
        extras.append(f"Text/Logo: {uw['visible_text']}")
    if dna.get("identifying_details"):
        extras.append(f"ID cues: {dna['identifying_details']}")
    dna["summary_text"] = " | ".join([p for p in [base_sum, *extras] if p]) or "Unknown attire"
    return dna
