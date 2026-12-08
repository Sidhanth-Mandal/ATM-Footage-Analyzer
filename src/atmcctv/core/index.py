"""Vector storage in Milvus (Milvus Lite gRPC server, local data directory).

Collections
  faces       id = face.id   track_id, vector(512, AdaFace)                         inner product
  templates   id = track.id  vector(512, quality-weighted AdaFace template)       inner product
  appearance  id = track.id  case_id, clip_id, full(768) + upper(768) SigLIP 2 image embeddings (cosine),
                             text (Qwen3-VL description) with a BM25 sparse vector for keyword search

The worker is the only writer; the API only reads. Milvus Lite allows one process per data directory, so
both processes talk to one `milvus-lite server` (started by start.bat, or on demand by `ensure_server`).
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

DIM = 512
APP_DIM = 768
MAX_LIMIT = 16384
DEFAULT_BANDS = {"strong": 0.45, "possible": 0.35, "weak": 0.25}  # uncalibrated defaults (AdaFace cosine)
FACES, TEMPLATES, APPEARANCE = "faces", "templates", "appearance"
_lock = threading.RLock()


def _vcfg():
    from ..settings import get_config

    return get_config().get("vectors", {}) or {}


def milvus_uri() -> str:
    return os.environ.get("ATMCCTV_MILVUS_URI") or str(_vcfg().get("uri", "http://127.0.0.1:19530"))


def milvus_data_dir() -> Path:
    from ..settings import data_dir

    d = Path(str(_vcfg().get("data_dir", "milvus")))
    return d if d.is_absolute() else data_dir() / d


def _try_client(uri: str):
    from pymilvus import MilvusClient

    c = MilvusClient(uri=uri, timeout=3)
    c.list_collections()
    return c


def ensure_server(wait_s: float = 45.0):
    """Connect to the Milvus Lite server, starting it (detached) when it is not running."""
    uri = milvus_uri()
    try:
        return _try_client(uri)
    except Exception:
        pass
    if not uri.startswith("http://127.0.0.1") and not uri.startswith("http://localhost"):
        raise RuntimeError(f"Milvus server at {uri} is not reachable")
    port = uri.rsplit(":", 1)[-1].strip("/")
    ddir = milvus_data_dir()
    ddir.mkdir(parents=True, exist_ok=True)
    exe = Path(sys.executable).with_name("milvus-lite.exe" if os.name == "nt" else "milvus-lite")
    cmd = (
        [str(exe), "server", "--data-dir", str(ddir), "--port", port]
        if exe.exists()
        else [
            sys.executable,
            "-c",
            "from milvus_lite.cmdline import main; main()",
            "server",
            "--data-dir",
            str(ddir),
            "--port",
            port,
        ]
    )
    log.info("starting Milvus Lite server: %s", " ".join(cmd))
    # hidden background process on Windows (no console window); it outlives the caller on purpose
    flags = (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW) if os.name == "nt" else 0
    with open(ddir.parent / "milvus.log", "ab") as lf:
        subprocess.Popen(cmd, stdout=lf, stderr=lf, stdin=subprocess.DEVNULL, creationflags=flags, close_fds=True)
    t0 = time.monotonic()
    last: Exception | None = None
    while time.monotonic() - t0 < wait_s:
        try:
            return _try_client(uri)
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(0.5)
    raise RuntimeError(f"Milvus Lite server did not start on {uri}: {last}")


_client = None


def _clear_client() -> None:
    global _client
    with _lock:
        _client = None


def client():
    global _client
    with _lock:
        if _client is not None:
            try:
                _client.list_collections()
                return _client
            except Exception:
                log.warning("Milvus client disconnected; reconnecting")
                _client = None
        c = ensure_server()
        _ensure_collections(c)
        _client = c
        return c


client.cache_clear = _clear_client  # type: ignore[attr-defined]


def _ensure_collections(c) -> None:
    from pymilvus import DataType, Function, FunctionType

    names = set(c.list_collections())
    for name in (FACES, TEMPLATES):
        if name in names:
            continue
        s = c.create_schema(auto_id=False, enable_dynamic_field=False)
        s.add_field("id", DataType.INT64, is_primary=True)
        s.add_field("track_id", DataType.INT64)
        s.add_field("vector", DataType.FLOAT_VECTOR, dim=DIM)
        ip = c.prepare_index_params()
        ip.add_index("vector", index_type="FLAT", metric_type="IP")
        c.create_collection(name, schema=s, index_params=ip)
    if APPEARANCE not in names:
        s = c.create_schema(auto_id=False, enable_dynamic_field=False)
        s.add_field("id", DataType.INT64, is_primary=True)
        s.add_field("case_id", DataType.VARCHAR, max_length=64)
        s.add_field("clip_id", DataType.VARCHAR, max_length=64)
        s.add_field("full", DataType.FLOAT_VECTOR, dim=APP_DIM)
        s.add_field("upper", DataType.FLOAT_VECTOR, dim=APP_DIM)
        s.add_field("text", DataType.VARCHAR, max_length=8192, enable_analyzer=True)
        s.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
        s.add_function(
            Function(
                name="text_bm25",
                function_type=FunctionType.BM25,
                input_field_names=["text"],
                output_field_names=["sparse"],
            )
        )
        ip = c.prepare_index_params()
        ip.add_index("full", index_type="FLAT", metric_type="COSINE")
        ip.add_index("upper", index_type="FLAT", metric_type="COSINE")
        ip.add_index("sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
        ip.add_index("case_id", index_type="INVERTED")
        c.create_collection(APPEARANCE, schema=s, index_params=ip)
    for name in (FACES, TEMPLATES, APPEARANCE):
        # Persisted Milvus Lite collections start in state 'released' after a server restart.
        c.load_collection(name)


def _count(c, name: str) -> int:
    r = c.query(name, filter="id >= 0", output_fields=["count(*)"])
    return int(r[0]["count(*)"]) if r else 0


def _vec(v, dim: int) -> list[float]:
    a = np.asarray(v, np.float32).ravel()
    if a.shape[0] != dim:
        raise ValueError(f"expected a {dim}-d vector, got {a.shape[0]}")
    return a.tolist()


class _Count:
    def __init__(self, name: str):
        self.name = name

    @property
    def ntotal(self) -> int:
        return _count(client(), self.name)


class FaceIndex:
    """AdaFace vectors in Milvus: per-face vectors keyed by face.id and track templates keyed by track.id."""

    def __init__(self, _legacy_dir: Path | None = None):
        client()
        self.faces = _Count(FACES)
        self.templates = _Count(TEMPLATES)

    @property
    def c(self):
        return client()

    def rebuild(
        self,
        face_vecs: dict[int, np.ndarray],
        tmpl_vecs: dict[int, np.ndarray],
        face_to_track: dict[int, int] | None = None,
    ) -> None:
        with _lock:
            for name in (FACES, TEMPLATES):
                self.c.delete(name, filter="id >= 0")
            self.add(face_vecs, tmpl_vecs, face_to_track)

    def consistent(self, n_faces: int, n_templates: int) -> bool:
        return self.faces.ntotal == n_faces and self.templates.ntotal == n_templates

    def add(
        self,
        face_vecs: dict[int, np.ndarray],
        tmpl_vecs: dict[int, np.ndarray],
        face_to_track: dict[int, int] | None = None,
    ) -> None:
        f2t = face_to_track or {}
        with _lock:
            if face_vecs:
                rows = [
                    {"id": int(k), "track_id": int(f2t.get(int(k), -1)), "vector": _vec(v, DIM)}
                    for k, v in face_vecs.items()
                ]
                for i in range(0, len(rows), 1000):
                    self.c.upsert(FACES, rows[i : i + 1000])
            if tmpl_vecs:
                self.c.upsert(
                    TEMPLATES,
                    [{"id": int(k), "track_id": int(k), "vector": _vec(v, DIM)} for k, v in tmpl_vecs.items()],
                )

    def remove(self, face_ids: list[int], track_ids: list[int]) -> None:
        with _lock:
            if face_ids:
                self.c.delete(FACES, ids=[int(i) for i in face_ids])
            if track_ids:
                self.c.delete(TEMPLATES, ids=[int(i) for i in track_ids])

    def search(self, q: np.ndarray, face_to_track: dict[int, int], k_faces: int = 2000) -> dict[int, dict]:
        """Return {track_id: {score, template_sim, top3_mean, top_face_ids}} for every indexed track."""
        qv = _vec(q, DIM)
        out: dict[int, dict] = {}
        n_t = self.templates.ntotal
        if n_t:
            r = self.c.search(
                TEMPLATES,
                data=[qv],
                anns_field="vector",
                limit=min(n_t, MAX_LIMIT),
                search_params={"metric_type": "IP"},
                output_fields=["id"],
            )
            for h in r[0]:
                out.setdefault(int(h["id"]), {})["template_sim"] = float(h["distance"])
        n_f = self.faces.ntotal
        if n_f:
            r = self.c.search(
                FACES,
                data=[qv],
                anns_field="vector",
                limit=min(k_faces, n_f, MAX_LIMIT),
                search_params={"metric_type": "IP"},
                output_fields=["id"],
            )
            per: dict[int, list[tuple[float, int]]] = {}
            for h in r[0]:
                fid = int(h["id"])
                tid = face_to_track.get(fid)
                if tid is None:
                    continue
                per.setdefault(tid, []).append((float(h["distance"]), fid))
            for tid, lst in per.items():
                lst.sort(reverse=True)
                top = lst[:3]
                o = out.setdefault(tid, {})
                o["top3_mean"] = float(np.mean([s for s, _ in top]))
                o["top_face_ids"] = [f for _, f in top]
        for tid, o in out.items():
            o["score"] = max(o.get("template_sim", -1.0), o.get("top3_mean", -1.0))
            o.setdefault("top_face_ids", [])
        return out


class AppearanceIndex:
    """SigLIP 2 body embeddings + BM25 over the Qwen3-VL description, one row per person track."""

    def __init__(self):
        client()

    @property
    def c(self):
        return client()

    @property
    def ntotal(self) -> int:
        return _count(self.c, APPEARANCE)

    def upsert(self, rows: list[dict]) -> None:
        """rows: {id(track.id), case_id, clip_id, full, upper, text}."""
        if not rows:
            return
        data = [
            {
                "id": int(r["id"]),
                "case_id": str(r["case_id"]),
                "clip_id": str(r["clip_id"]),
                "full": _vec(r["full"], APP_DIM),
                "upper": _vec(r["upper"], APP_DIM),
                "text": (r.get("text") or "person")[:8000],
            }
            for r in rows
        ]
        with _lock:
            self.c.upsert(APPEARANCE, data)

    def remove(self, track_ids: list[int]) -> None:
        if track_ids:
            with _lock:
                self.c.delete(APPEARANCE, ids=[int(i) for i in track_ids])

    def remove_clip(self, clip_id: str) -> None:
        with _lock:
            self.c.delete(APPEARANCE, filter=f'clip_id == "{_esc(clip_id)}"')

    @staticmethod
    def _filter(case_ids: list[str] | None) -> str:
        if case_ids is None:
            return ""
        if not case_ids:
            return 'case_id == "__none__"'
        return "case_id in [" + ", ".join(f'"{_esc(c)}"' for c in case_ids) + "]"

    def dense(self, qv: np.ndarray, field: str, limit: int, case_ids: list[str] | None = None) -> dict[int, float]:
        n = self.ntotal
        if not n:
            return {}
        r = self.c.search(
            APPEARANCE,
            data=[_vec(qv, APP_DIM)],
            anns_field=field,
            limit=min(limit, n, MAX_LIMIT),
            filter=self._filter(case_ids),
            search_params={"metric_type": "COSINE"},
            output_fields=["id"],
        )
        return {int(h["id"]): float(h["distance"]) for h in r[0]}

    def keyword(self, text: str, limit: int, case_ids: list[str] | None = None) -> dict[int, float]:
        n = self.ntotal
        if not n or not text.strip():
            return {}
        r = self.c.search(
            APPEARANCE,
            data=[text],
            anns_field="sparse",
            limit=min(limit, n, MAX_LIMIT),
            filter=self._filter(case_ids),
            search_params={"metric_type": "BM25"},
            output_fields=["id"],
        )
        return {int(h["id"]): abs(float(h["distance"])) for h in r[0]}


def _esc(s: str) -> str:
    return str(s).replace("\\", "\\\\").replace('"', '\\"')


def band_of(score: float, bands: dict) -> str | None:
    b = {k: (v if v is not None else DEFAULT_BANDS[k]) for k, v in (bands or {}).items()} or DEFAULT_BANDS
    for name in ("strong", "possible", "weak"):
        if score >= float(b.get(name, DEFAULT_BANDS[name])):
            return name
    return None


def effective_bands(bands: dict | None) -> tuple[dict, bool]:
    """Return (bands, calibrated?)."""
    bands = bands or {}
    calibrated = all(bands.get(k) is not None for k in ("strong", "possible", "weak"))
    return {k: float(bands.get(k) if bands.get(k) is not None else DEFAULT_BANDS[k]) for k in DEFAULT_BANDS}, calibrated
