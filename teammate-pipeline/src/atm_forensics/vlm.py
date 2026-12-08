"""Tier-B Forensic VLM Profiler using parallel llama.cpp (Qwen3-VL-4B/8B GGUF) for High-Recall Clothing, Accessories & Suspicious Behavior Audit."""
from __future__ import annotations

import base64
import concurrent.futures
import gc
import json
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import httpx
import torch

from .config import ATMCCTV_LLAMA_SERVER, ATMCCTV_MODELS


CLOTHING_SYSTEM_PROMPT = (
    "You are an expert forensic CCTV analyst for Indian Police investigations. "
    "Examine person crops from ATM security cameras carefully for high recall WITHOUT guessing unseen items. "
    "Report every garment, footwear, headwear/eyewear, jewelry (necklace_chain, earrings, watch, bracelet_bangle_kada, ring), "
    "bag, held object (cash_notes, atm_card, smartphone, keys), Indian attire, printed clothing logos/text, and facial hair/tattoos "
    "that you can ACTUALLY SEE on the person. Do NOT confuse bare blurred hands with gloves, metal door handles or folded paper "
    "with weapons/tools, beards/shadows with face masks, or ATM wall posters with shirt text. Respond strictly in clear English."
)

SUSPICION_SYSTEM_PROMPT = (
    "You are a forensic ATM security & financial fraud analyst. Review chronological full-frame CCTV snapshots "
    "and kinematic telemetry for one active episode. Distinguish routine solo ATM withdrawals (normal, score 0-24) "
    "from suspicious fraud or security incidents: helmet/mask/cloth face concealment, shoulder surfing / PIN peeking, "
    "multiple occupants crowding/coercion, skimming or foreign device attachment on card slot/keypad, camera tampering, "
    "prolonged loitering/casing, multi-card mule cash-outs, physical aggression, weapons, or ATM vandalism. "
    "Do not invent unseen events; base risk strictly on visual cues plus telemetry and write reasoning strictly in English."
)

CLOTHING_JSON_SCHEMA = {
    "name": "forensic_clothing_accessories_audit",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "upper_type": {"type": "string"},
            "upper_primary_color": {"type": "string"},
            "upper_secondary_color": {"type": ["string", "null"]},
            "upper_pattern": {
                "type": "string",
                "enum": ["solid", "striped", "checkered", "printed", "graphic_logo"],
            },
            "sleeve_length": {"type": "string", "enum": ["short", "long", "sleeveless", "unknown"]},
            "outer_layer_type": {"type": ["string", "null"]},
            "outer_layer_color": {"type": ["string", "null"]},
            "lower_type": {"type": "string"},
            "lower_color": {"type": ["string", "null"]},
            "footwear_type": {"type": ["string", "null"]},
            "footwear_color": {"type": ["string", "null"]},
            "accessories": {
                "type": "array",
                "maxItems": 10,
                "items": {
                    "type": "string",
                    "enum": [
                        "cap",
                        "helmet",
                        "hood_up",
                        "beanie",
                        "hat",
                        "face_mask",
                        "scarf_face_cover",
                        "eyeglasses",
                        "sunglasses",
                        "earphones_earbuds",
                        "headphones",
                        "necklace_chain",
                        "earrings",
                        "watch",
                        "bracelet_bangle_kada",
                        "ring",
                        "backpack",
                        "sling_bag",
                        "handbag",
                        "shopping_bag",
                        "duffel_bag",
                        "wallet_purse",
                        "belt",
                        "tie",
                        "id_card_lanyard",
                        "gloves",
                    ],
                },
            },
            "carried_objects": {
                "type": "array",
                "maxItems": 5,
                "items": {
                    "type": "string",
                    "enum": [
                        "cash_notes",
                        "atm_card",
                        "smartphone",
                        "keys",
                        "receipt_paper",
                        "tools_screwdriver",
                        "weapon_sharp",
                        "weapon_firearm",
                        "helmet_carried",
                        "footwear_held",
                        "bag_or_package",
                    ],
                },
            },
            "indian_attire": {
                "type": "array",
                "maxItems": 2,
                "items": {
                    "type": "string",
                    "enum": [
                        "kurta",
                        "nehru_jacket",
                        "saree",
                        "salwar_kameez",
                        "dupatta",
                        "gamchha",
                        "turban_pagri",
                        "shawl",
                        "lungi_dhoti",
                    ],
                },
            },
            "face_concealment": {
                "type": "string",
                "enum": ["none", "cap_only", "mask", "helmet", "cloth_wrap", "hood_cover", "sunglasses_combo"],
            },
            "identifying_details": {"type": ["string", "null"], "maxLength": 80},
            "visible_text_or_logo": {"type": ["string", "null"], "maxLength": 60},
            "bolo_summary": {"type": "string", "maxLength": 220},
        },
        "required": [
            "upper_type",
            "upper_primary_color",
            "upper_secondary_color",
            "upper_pattern",
            "sleeve_length",
            "outer_layer_type",
            "outer_layer_color",
            "lower_type",
            "lower_color",
            "footwear_type",
            "footwear_color",
            "accessories",
            "carried_objects",
            "indian_attire",
            "face_concealment",
            "identifying_details",
            "visible_text_or_logo",
            "bolo_summary",
        ],
        "additionalProperties": False,
    },
}

SUSPICION_AUDIT_JSON_SCHEMA = {
    "name": "atm_episode_suspicion_audit",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "is_suspicious": {"type": "boolean"},
            "suspicion_score": {"type": "integer", "minimum": 0, "maximum": 100},
            "risk_level": {
                "type": "string",
                "enum": ["normal", "low", "medium", "high", "critical"],
            },
            "suspicion_categories": {
                "type": "array",
                "maxItems": 4,
                "items": {
                    "type": "string",
                    "enum": [
                        "none",
                        "face_concealment",
                        "shoulder_surfing",
                        "coercion_or_crowding",
                        "card_skimming_or_tampering",
                        "camera_obstruction",
                        "abnormal_dwell_or_loitering",
                        "multi_card_or_mule_cashout",
                        "weapon_or_aggression",
                        "atm_vandalism_or_prying",
                    ],
                },
            },
            "transaction_behavior": {
                "type": "string",
                "enum": [
                    "normal_withdrawal",
                    "failed_or_abandoned",
                    "multiple_attempts",
                    "non_transaction_loitering",
                    "tampering_or_maintenance",
                    "unclear",
                ],
            },
            "reasoning": {"type": "string", "maxLength": 240},
        },
        "required": [
            "is_suspicious",
            "suspicion_score",
            "risk_level",
            "suspicion_categories",
            "transaction_behavior",
            "reasoning",
        ],
        "additionalProperties": False,
    },
}


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _encode_resized_jpeg(img_path: Path, max_side: int = 512) -> str:
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        raise ValueError(f"Could not read image: {img_path}")
    h, w = bgr.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        bgr = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError(f"Failed JPEG encode: {img_path}")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def release_torch_vram(*objs):
    """Explicitly release Tier-A PyTorch models before launching Tier-B llama-server."""
    for obj in objs:
        if obj is not None:
            for attr in ("_model", "_atr_model", "_fash_model"):
                if hasattr(obj, attr):
                    setattr(obj, attr, None)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Qwen3VLServer:
    """Context-managed parallel llama-server.exe running Qwen3-VL-4B or 8B GGUF."""

    def __init__(
        self,
        variant: str = "4b",
        parallel_slots: int = 2,
        max_image_tokens: int = 640,
        ctx_size: int = 8192,
    ):
        self.variant = variant.lower()
        self.parallel_slots = max(1, int(parallel_slots))
        self.max_image_tokens = max_image_tokens
        self.ctx_size = ctx_size
        self.port = _find_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._proc: Optional[subprocess.Popen] = None
        self._tls = threading.local()
        self._clients_lock = threading.Lock()
        self._clients: list[httpx.Client] = []

    def _get_client(self) -> httpx.Client:
        c = getattr(self._tls, "client", None)
        if c is None:
            c = httpx.Client(timeout=90.0, trust_env=False)
            self._tls.client = c
            with self._clients_lock:
                self._clients.append(c)
        return c

    def _model_paths(self) -> tuple[Path, Path]:
        vdir = ATMCCTV_MODELS / "vlm"
        if self.variant == "8b":
            return (
                vdir / "Qwen3VL-8B-Instruct-Q4_K_M.gguf",
                vdir / "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf",
            )
        return (
            vdir / "Qwen3VL-4B-Instruct-Q4_K_M.gguf",
            vdir / "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf",
        )

    def start(self, startup_timeout: float = 60.0):
        if self._proc is not None:
            return
        model_path, mmproj_path = self._model_paths()
        if not ATMCCTV_LLAMA_SERVER.exists():
            raise FileNotFoundError(f"llama-server.exe not found at {ATMCCTV_LLAMA_SERVER}")
        if not model_path.exists() or not mmproj_path.exists():
            raise FileNotFoundError(f"Missing Qwen3-VL GGUF/mmproj: {model_path}, {mmproj_path}")

        cmd = [
            str(ATMCCTV_LLAMA_SERVER),
            "-m", str(model_path),
            "--mmproj", str(mmproj_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-c", str(self.ctx_size),
            "-np", str(self.parallel_slots),
            "-ngl", "99",
            "-fa", "on",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "-b", "2048",
            "-ub", "512",
            "--cont-batching",
            "--image-max-tokens", str(self.max_image_tokens),
            "--reasoning", "off",
            "--no-ui",
        ]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        client = self._get_client()
        deadline = time.perf_counter() + startup_timeout
        while time.perf_counter() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(f"llama-server exited prematurely with code {self._proc.returncode}")
            try:
                r = client.get(f"{self.base_url}/health")
                if r.status_code == 200 and r.json().get("status") == "ok":
                    return
            except Exception:
                pass
            time.sleep(0.35)
        self.stop()
        raise TimeoutError("Timed out waiting for llama-server /health")

    def stop(self):
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None
        with self._clients_lock:
            for c in self._clients:
                try:
                    c.close()
                except Exception:
                    pass
            self._clients.clear()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()

    def _chat_json(self, system_prompt: str, user_content: list[dict], schema: dict, max_tokens: int = 340) -> Optional[dict]:
        payload = {
            "model": f"qwen3-vl-{self.variant}",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": schema,
            },
            "temperature": 0.05,
            "repeat_penalty": 1.12,
            "max_tokens": max_tokens,
        }
        client = self._get_client()
        resp = client.post(f"{self.base_url}/v1/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        raw = data["choices"][0]["message"]["content"]
        return json.loads(raw)

    def profile_crop(
        self,
        crop_path: Path,
        spectral_mode: str = "RGB_VISIBLE",
        visibility_tier: str = "FULL_BODY",
        second_crop_path: Optional[Path] = None,
    ) -> Optional[dict]:
        """High-recall clothing, accessories, held-object, and identifying-detail extraction."""
        b64_1 = _encode_resized_jpeg(Path(crop_path), max_side=512)
        content: list[dict] = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_1}"}}]
        if second_crop_path and Path(second_crop_path).exists() and str(second_crop_path) != str(crop_path):
            b64_2 = _encode_resized_jpeg(Path(second_crop_path), max_side=448)
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_2}"}})

        ir_rule = (
            "CRITICAL: Night infrared monochrome clip (NIR_GRAYSCALE). Set all color fields to 'ir_monochrome'."
            if spectral_mode == "NIR_GRAYSCALE"
            else "Use accurate color names (black, white, gray, navy_blue, light_blue, blue, red, maroon, green, olive, yellow, orange, brown, beige, pink, purple)."
        )
        content.append(
            {
                "type": "text",
                "text": (
                    f"Track visibility={visibility_tier}. {ir_rule} "
                    "Inspect closely for high recall: list ALL visible clothing layers, footwear, head/face items "
                    "(cap, helmet, hood, mask, scarf, sunglasses, glasses, earbuds), jewelry (necklace_chain, earrings, "
                    "watch, bracelet_bangle_kada, ring), bags, belts, lanyards, gloves, carried_objects (cash, card, phone, tools, weapons), "
                    "logos/text, Indian attire, and facial hair/distinctive markings. Keep bolo_summary detailed and factual."
                ),
            }
        )
        return self._chat_json(CLOTHING_SYSTEM_PROMPT, content, CLOTHING_JSON_SCHEMA, max_tokens=360)

    def audit_episode_suspicion(
        self,
        snapshot_paths: list[str],
        episode_id: str,
        duration_sec: float,
        spectral_mode: str,
        telemetry_summary: str,
    ) -> Optional[dict]:
        """Multi-frame behavioral & suspicious-transaction audit for one active episode."""
        content: list[dict] = []
        used_snaps = [Path(p) for p in snapshot_paths if p and Path(p).exists()][:4]
        if not used_snaps:
            return None
        for sp in used_snaps:
            b64 = _encode_resized_jpeg(sp, max_side=512)
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

        content.append(
            {
                "type": "text",
                "text": (
                    f"Episode {episode_id} | duration={duration_sec:.1f}s | mode={spectral_mode}. "
                    f"Kinematic & track telemetry: {telemetry_summary}. "
                    "Examine the chronological frames carefully for any suspicious ATM transaction or behavior "
                    "(helmet/mask/face wrap concealment, shoulder surfing/PIN peeking, multi-person coercion, "
                    "skimming/tampering at card slot or camera, prolonged non-transaction loitering, weapons/tools). "
                    "Return strict JSON."
                ),
            }
        )
        return self._chat_json(SUSPICION_SYSTEM_PROMPT, content, SUSPICION_AUDIT_JSON_SCHEMA, max_tokens=260)

    def profile_tracks_parallel(
        self,
        tasks: list[dict[str, Any]],
        on_done: Optional[Callable[[int, Optional[dict], Optional[Exception]], None]] = None,
    ) -> list[Optional[dict]]:
        """Execute track clothing/accessory profiling across parallel llama-server slots."""
        if not tasks:
            return []
        results: list[Optional[dict]] = [None] * len(tasks)

        def _run_one(idx: int, item: dict[str, Any]):
            try:
                res = self.profile_crop(
                    crop_path=item["crop_path"],
                    spectral_mode=item.get("spectral_mode", "RGB_VISIBLE"),
                    visibility_tier=item.get("visibility_tier", "FULL_BODY"),
                    second_crop_path=item.get("second_crop_path"),
                )
                return idx, res, None
            except Exception as exc:
                return idx, None, exc

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.parallel_slots) as ex:
            futs = [ex.submit(_run_one, i, t) for i, t in enumerate(tasks)]
            for fut in concurrent.futures.as_completed(futs):
                idx, res, err = fut.result()
                results[idx] = res
                if on_done is not None:
                    on_done(idx, res, err)
        return results

    def audit_episodes_parallel(
        self,
        tasks: list[dict[str, Any]],
        on_done: Optional[Callable[[int, Optional[dict], Optional[Exception]], None]] = None,
    ) -> list[Optional[dict]]:
        """Execute multi-frame episode suspicion audits across parallel llama-server slots."""
        if not tasks:
            return []
        results: list[Optional[dict]] = [None] * len(tasks)

        def _run_one(idx: int, item: dict[str, Any]):
            try:
                res = self.audit_episode_suspicion(
                    snapshot_paths=item["snapshot_paths"],
                    episode_id=item["episode_id"],
                    duration_sec=item["duration_sec"],
                    spectral_mode=item.get("spectral_mode", "RGB_VISIBLE"),
                    telemetry_summary=item.get("telemetry_summary", ""),
                )
                return idx, res, None
            except Exception as exc:
                return idx, None, exc

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.parallel_slots) as ex:
            futs = [ex.submit(_run_one, i, t) for i, t in enumerate(tasks)]
            for fut in concurrent.futures.as_completed(futs):
                idx, res, err = fut.result()
                results[idx] = res
                if on_done is not None:
                    on_done(idx, res, err)
        return results
