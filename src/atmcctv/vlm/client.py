"""Qwen3-VL served by llama.cpp.

`VLM` owns a `llama-server` child process (started on first use, stopped on `close()` or interpreter
exit) and talks to its OpenAI-compatible endpoint. It runs `parallel` continuous-batching slots with flash
attention and a q8_0 KV cache; `chat_json` constrains replies to a JSON schema (grammar-sampled), so no
reply has to be repaired. GPU memory: the 4B Q4_K_M model with 2 slots takes ~4 GB, so callers release the
other GPU models first (`ModelRegistry.release_all`).

Qwen3-VL grounding returns boxes on a 0-1000 grid relative to the image; `ask_json` callers convert
them with `box_from_1000`.
"""

from __future__ import annotations

import atexit
import base64
import json
import logging
import re
import socket
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import httpx
import numpy as np

from ..settings import data_dir, get_config, models_dir, tools_dir

log = logging.getLogger(__name__)


class VLMError(RuntimeError):
    pass


@dataclass
class VLMConfig:
    model: str = "vlm/Qwen3VL-4B-Instruct-Q4_K_M.gguf"
    mmproj: str = "vlm/mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf"
    port: int = 0  # 0 = pick a free port
    ctx: int = 8192  # total KV context, shared by the slots
    parallel: int = 2  # llama-server slots (concurrent requests)
    image_max_tokens: int = 640
    batch: int = 2048
    ubatch: int = 512
    kv_type: str = "q8_0"
    startup_timeout_s: float = 180.0
    request_timeout_s: float = 180.0


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _encode(img: np.ndarray, max_side: int) -> str:
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise VLMError("image encode failed")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def image_part(img: np.ndarray | str | Path, max_side: int = 512) -> dict:
    if not isinstance(img, np.ndarray):
        arr = cv2.imread(str(img))
        if arr is None:
            raise VLMError(f"cannot read image {img}")
        img = arr
    return {"type": "image_url", "image_url": {"url": _encode(img, max_side)}}


def parse_json(text: str):
    """Extract the first JSON object/array from a model reply (tolerates ```json fences and prose)."""
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    body = m.group(1) if m else text
    for opener, closer in (("[", "]"), ("{", "}")):
        i, j = body.find(opener), body.rfind(closer)
        if i >= 0 and j > i:
            try:
                return json.loads(body[i : j + 1])
            except json.JSONDecodeError:
                continue
    raise VLMError(f"no JSON in reply: {text[:200]!r}")


def schema_hint(schema: dict) -> str:
    """Compact, key-ordered description of a json_schema for the system prompt."""
    s = schema.get("schema", schema)
    props = s.get("properties", {})
    lines = ["Reply with ONE JSON object with exactly these keys, in this order:"]
    for k in s.get("required", list(props)):
        p = props.get(k, {})
        t = p.get("type")
        nullable = isinstance(t, list) and "null" in t
        t0 = [x for x in t if x != "null"][0] if isinstance(t, list) else t
        if "enum" in p:
            d = "one of: " + ", ".join(map(str, p["enum"]))
        elif t0 == "array":
            it = p.get("items", {})
            d = "list (may be empty) of: " + ", ".join(map(str, it["enum"])) if "enum" in it else "list of strings"
            if p.get("maxItems"):
                d += f" (at most {p['maxItems']})"
        elif t0 == "integer":
            d = f"integer {p.get('minimum', '')}-{p.get('maximum', '')}".strip()
        elif t0 == "boolean":
            d = "true or false"
        else:
            d = "string" + (f" (max {p['maxLength']} characters)" if p.get("maxLength") else "")
        lines.append(f'- "{k}": {d}{" or null" if nullable else ""}')
    return "\n".join(lines)


def box_from_1000(b, w: int = 1, h: int = 1) -> list[float]:
    """Qwen3-VL [x0, y0, x1, y1] on a 0-1000 grid -> pixels (or normalised when w = h = 1)."""
    x0, y0, x1, y1 = [float(v) / 1000.0 for v in b[:4]]
    return [min(x0, x1) * w, min(y0, y1) * h, max(x0, x1) * w, max(y0, y1) * h]


class VLM:
    def __init__(self, cfg: VLMConfig | None = None):
        c = get_config().get("vlm") or {}
        self.cfg = cfg or VLMConfig(**{k: v for k, v in c.items() if k in VLMConfig.__dataclass_fields__})
        self._proc: subprocess.Popen | None = None
        self._ready = False
        self._lock = threading.Lock()
        self._tls = threading.local()
        self.port = int(self.cfg.port) or _free_port()
        self.url = f"http://127.0.0.1:{self.port}"

    # ------------------------------------------------------------------ process
    def _server_exe(self) -> Path:
        exe = tools_dir() / "llama.cpp" / "llama-server.exe"
        if not exe.exists():
            exe = tools_dir() / "llama.cpp" / "llama-server"
        if not exe.exists():
            raise VLMError(f"llama-server not found under {tools_dir() / 'llama.cpp'}")
        return exe

    def _http(self) -> httpx.Client:
        c = getattr(self._tls, "client", None)
        if c is None:
            c = httpx.Client(timeout=self.cfg.request_timeout_s, trust_env=False)
            self._tls.client = c
        return c

    def healthy(self) -> bool:
        try:
            r = self._http().get(self.url + "/health", timeout=2)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self, verify: bool = False) -> None:
        if self._ready and self.running and (not verify or self.healthy()):
            return
        with self._lock:
            if self.running and self.healthy():
                self._ready = True
                return
            if self.running:
                log.warning("llama-server process alive but unhealthy; restarting")
                self.close()
            md = models_dir()
            c = self.cfg
            args = [
                str(self._server_exe()),
                "-m",
                str(md / c.model),
                "--mmproj",
                str(md / c.mmproj),
                "-ngl",
                "99",
                "-c",
                str(c.ctx),
                "-np",
                str(c.parallel),
                "-fa",
                "on",
                "-ctk",
                c.kv_type,
                "-ctv",
                c.kv_type,
                "-b",
                str(c.batch),
                "-ub",
                str(c.ubatch),
                "--cont-batching",
                "--reasoning",
                "off",
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                "--image-max-tokens",
                str(c.image_max_tokens),
                "--no-webui",
            ]
            log.info("starting llama-server: %s (%d slots, ctx %d)", c.model, c.parallel, c.ctx)
            with open(data_dir() / "llama-server.log", "ab") as logf:
                self._proc = subprocess.Popen(
                    args,
                    stdout=logf,
                    stderr=logf,
                    stdin=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            t0 = time.time()
            while time.time() - t0 < c.startup_timeout_s:
                if self._proc.poll() is not None:
                    raise VLMError(f"llama-server exited with code {self._proc.returncode} (see data/llama-server.log)")
                if self.healthy():
                    log.info("llama-server ready in %.1fs", time.time() - t0)
                    self._ready = True
                    return
                time.sleep(0.3)
            self.close()
            raise VLMError("llama-server did not become healthy in time")

    def close(self) -> None:
        self._ready = False
        p, self._proc = self._proc, None
        if p and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()

    # ------------------------------------------------------------------ requests
    def _post(self, payload: dict) -> str:
        for attempt in range(2):
            try:
                r = self._http().post(self.url + "/v1/chat/completions", json=payload)
            except httpx.HTTPError as e:
                self._ready = False
                if attempt == 0:
                    log.warning("llama-server request error (%s); verifying/restarting", e)
                    self.start(verify=True)
                    continue
                raise VLMError(f"llama-server request failed: {e}") from e
            if r.status_code == 503 and attempt == 0:
                self._ready = False
                log.warning("llama-server HTTP 503; verifying/restarting")
                self.start(verify=True)
                continue
            if r.status_code != 200:
                if r.status_code >= 500:
                    self._ready = False
                raise VLMError(f"llama-server HTTP {r.status_code}: {r.text[:300]}")
            return r.json()["choices"][0]["message"]["content"]
        raise VLMError("llama-server request failed after retry")

    def ask(
        self,
        prompt: str,
        images: list[np.ndarray] | None = None,
        max_tokens: int = 512,
        max_side: int = 1024,
        system: str | None = None,
    ) -> str:
        self.start()
        content = [image_part(im, max_side) for im in (images or [])]
        content.append({"type": "text", "text": prompt})
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
        return self._post({"messages": msgs, "temperature": 0, "max_tokens": max_tokens})

    def ask_json(self, prompt: str, images: list[np.ndarray] | None = None, **kw):
        return parse_json(self.ask(prompt, images, **kw))

    def chat_json(
        self,
        system: str,
        content: list[dict],
        schema: dict,
        max_tokens: int = 400,
        temperature: float = 0.05,
        strict: bool | None = None,
    ) -> dict:
        """One request whose reply is a JSON object following `schema`.

        strict=True constrains sampling to the exact schema (json_schema response format). llama.cpp evaluates
        that grammar on the CPU for every token of every slot, which halves decode throughput, so by default
        (`vlm.strict_schema: false`) the schema is described in the system prompt (prefix-cached per slot), the
        reply is only constrained to valid JSON, and callers validate the fields.
        """
        self.start()
        if strict is None:
            strict = bool((get_config().get("vlm") or {}).get("strict_schema", False))
        fmt = {"type": "json_schema", "json_schema": schema} if strict else {"type": "json_object"}
        sys_text = system if strict else system + "\n\n" + schema_hint(schema)
        raw = self._post(
            {
                "messages": [{"role": "system", "content": sys_text}, {"role": "user", "content": content}],
                "response_format": fmt,
                "temperature": temperature,
                "repeat_penalty": 1.1,
                "max_tokens": max_tokens,
            }
        )
        try:
            out = json.loads(raw)
        except json.JSONDecodeError:
            out = parse_json(raw)
        if not isinstance(out, dict):
            raise VLMError(f"expected a JSON object, got {type(out).__name__}")
        return out

    def map_parallel(
        self, fn: Callable[[Any], Any], items: list, on_done: Callable[[int, Any, Exception | None], None] | None = None
    ) -> list:
        """Run fn(item) for every item across the server slots; returns results in order (None on error)."""
        if not items:
            return []
        self.start(verify=True)
        out: list = [None] * len(items)

        def one(i: int):
            try:
                return i, fn(items[i]), None
            except Exception as e:  # noqa: BLE001
                return i, None, e

        with ThreadPoolExecutor(max_workers=max(1, int(self.cfg.parallel))) as ex:
            for i, res, err in ex.map(one, range(len(items))):
                out[i] = res
                if err is not None:
                    log.warning("VLM request %d failed: %s", i, err)
                if on_done:
                    on_done(i, res, err)
        return out


_vlm: VLM | None = None


def get_vlm() -> VLM:
    global _vlm
    if _vlm is None:
        _vlm = VLM()
        atexit.register(_vlm.close)
    return _vlm


def stop_vlm() -> bool:
    """Stop the shared llama-server if it runs (frees its VRAM for the other GPU jobs)."""
    if _vlm is not None and _vlm.running:
        _vlm.close()
        return True
    return False
