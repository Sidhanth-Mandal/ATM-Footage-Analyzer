"""Forensic Storage, Risk Fusion & Hybrid Search: SQLite (WAL + FTS5) + Qdrant Local + Visual Dashboard."""
from __future__ import annotations

import json
import math
import re
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from .config import (
    ACCESSORY_QUERY_ALIASES,
    BOLO_COLOR_PALETTE_LAB,
    COLOR_QUERY_ALIASES,
    GARMENT_QUERY_ALIASES,
    QDRANT_PATH,
    REPORTS_DIR,
    SQLITE_PATH,
)
from .episodes import EpisodeMiningResult, TamperEvent


COLLECTION_NAME = "atm_person_tracks"


def _point_uuid(track_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, track_id))


def fuse_episode_suspicion(
    ep,
    telemetry,
    tracks_dna: list[dict],
    tamper_events: list[TamperEvent],
    vlm_audit: Optional[dict] = None,
) -> dict:
    """
    Fuse deterministic Pass-1/2 kinematics & tamper detections with Qwen3-VL multi-frame audit
    into a calibrated risk score (0-100), risk level, categories, and evidence summary.
    Requires multi-frame corroboration before escalating single-crop object/proximity heuristics.
    """
    cats: set[str] = set()
    kin_flags: list[str] = list(getattr(telemetry, "kinematic_flags", []) or [])
    rule_score = 0
    reasons: list[str] = []

    vlm_score = int(vlm_audit.get("suspicion_score") or 0) if vlm_audit else 0
    tx_behavior = (vlm_audit.get("transaction_behavior") or "unclear") if vlm_audit else "unclear"
    vlm_reason = (vlm_audit.get("reasoning") or "").strip() if vlm_audit else ""
    vlm_cats = {c for c in (vlm_audit.get("suspicion_categories") or []) if c and c != "none"} if vlm_audit else set()

    # 1. Camera tamper overlap / video-level tamper (always high confidence)
    ep_tampers = [t for t in tamper_events if not (t.end_sec < ep.start_sec or t.start_sec > ep.end_sec)]
    if ep_tampers:
        cats.add("camera_obstruction")
        rule_score = max(rule_score, 85)
        reasons.append(f"Camera tampering ({ep_tampers[0].reason} {ep_tampers[0].start_sec:.1f}-{ep_tampers[0].end_sec:.1f}s)")

    # 2. Multi-person crowding & shoulder-surfing proximity (require >=7s or VLM corroboration for high risk)
    close_sec = float(getattr(telemetry, "close_proximity_duration_sec", 0.0) or 0.0)
    multi_sec = float(getattr(telemetry, "multi_person_duration_sec", 0.0) or 0.0)
    if "SHOULDER_SURFING_PROXIMITY" in kin_flags:
        if close_sec >= 7.0 or vlm_score >= 40 or ("shoulder_surfing" in vlm_cats or "coercion_or_crowding" in vlm_cats):
            cats.add("shoulder_surfing")
            rule_score = max(rule_score, 74)
            reasons.append(f"Sustained close bystander proximity ({close_sec:.1f}s, dist={telemetry.min_pair_dist_ratio:.2f}H)")
        else:
            rule_score = max(rule_score, 28)
            reasons.append(f"Brief close crossing ({close_sec:.1f}s)")
    elif "MULTI_PERSON_CROWDING" in kin_flags:
        if multi_sec >= 7.0 or vlm_score >= 40:
            cats.add("coercion_or_crowding")
            rule_score = max(rule_score, 58)
            reasons.append(f"Multiple occupants ({telemetry.max_simultaneous_people}) for {multi_sec:.1f}s")
        else:
            rule_score = max(rule_score, 24)

    # 3. Prolonged dwell time (moderate alert if VLM sees normal_withdrawal, higher otherwise)
    if "CRITICAL_EXTENDED_DWELL" in kin_flags:
        cats.add("abnormal_dwell_or_loitering")
        rule_score = max(rule_score, 46 if tx_behavior == "normal_withdrawal" and vlm_score < 20 else 65)
        reasons.append(f"Extended dwell ({telemetry.max_dwell_sec:.0f}s)")
    elif "EXTENDED_DWELL_TIME" in kin_flags:
        cats.add("abnormal_dwell_or_loitering")
        rule_score = max(rule_score, 35 if tx_behavior == "normal_withdrawal" and vlm_score < 20 else 48)
        reasons.append(f"Long dwell ({telemetry.max_dwell_sec:.0f}s)")

    # 4. Track-level VLM cues (corroborate severe weapon/tool/mask alerts against full-scene audit)
    for d in tracks_dna:
        conceal = d.get("face_concealment") or "none"
        if conceal in ("helmet", "mask", "cloth_wrap", "hood_cover"):
            if vlm_score >= 35 or "face_concealment" in vlm_cats or conceal in ("helmet", "cloth_wrap", "hood_cover"):
                cats.add("face_concealment")
                rule_score = max(rule_score, 68 if conceal in ("helmet", "cloth_wrap", "hood_cover") else 52)
                reasons.append(f"Identity concealment ({conceal}) on {d['track_id']}")
        carried = d.get("carried_objects") or []
        if any(c in ("weapon_sharp", "weapon_firearm") for c in carried):
            if vlm_score >= 35 or "weapon_or_aggression" in vlm_cats:
                cats.add("weapon_or_aggression")
                rule_score = max(rule_score, 90)
                reasons.append(f"Confirmed weapon cue on {d['track_id']}")
            else:
                rule_score = max(rule_score, 32)
                reasons.append(f"Unconfirmed handheld-object review cue on {d['track_id']}")
        elif "tools_screwdriver" in carried:
            if vlm_score >= 35 or "card_skimming_or_tampering" in vlm_cats:
                cats.add("card_skimming_or_tampering")
                rule_score = max(rule_score, 76)
                reasons.append(f"Confirmed tool/tampering cue on {d['track_id']}")
            else:
                rule_score = max(rule_score, 28)

    cats.update(vlm_cats)
    final_score = max(rule_score, vlm_score)
    if rule_score >= 45 and vlm_score >= 45:
        final_score = min(100, final_score + 8)

    if final_score >= 80:
        risk_level = "critical"
    elif final_score >= 60:
        risk_level = "high"
    elif final_score >= 38:
        risk_level = "medium"
    elif final_score >= 20:
        risk_level = "low"
    else:
        risk_level = "normal"

    is_suspicious = bool(final_score >= 38 or bool(cats))
    cat_list = sorted(cats) if cats else ["none"]
    combined_reason = " | ".join([r for r in [vlm_reason, "; ".join(reasons)] if r]) or "Routine ATM usage observed."

    return {
        "episode_id": ep.episode_id,
        "video_path": ep.video_path,
        "video_name": ep.video_name,
        "start_sec": ep.start_sec,
        "end_sec": ep.end_sec,
        "duration_sec": ep.duration_sec,
        "spectral_mode": ep.spectral_mode,
        "risk_score": int(final_score),
        "risk_level": risk_level,
        "is_suspicious": is_suspicious,
        "transaction_behavior": tx_behavior,
        "categories": cat_list,
        "kinematic_flags": kin_flags,
        "tamper_events": [vars(t) for t in ep_tampers],
        "reasoning": combined_reason,
        "snapshots": list(getattr(telemetry, "scene_snapshot_paths", []) or []),
        "telemetry": {
            "max_simultaneous_people": getattr(telemetry, "max_simultaneous_people", 1),
            "multi_person_duration_sec": getattr(telemetry, "multi_person_duration_sec", 0.0),
            "close_proximity_duration_sec": getattr(telemetry, "close_proximity_duration_sec", 0.0),
            "min_pair_dist_ratio": getattr(telemetry, "min_pair_dist_ratio", 9.99),
            "max_dwell_sec": getattr(telemetry, "max_dwell_sec", 0.0),
        },
        "vlm_raw": vlm_audit,
    }


class ForensicStore:
    """Unified SQLite (WAL + FTS5) + Qdrant Local storage & hybrid forensic search."""

    def __init__(self, sqlite_path: Path = SQLITE_PATH, qdrant_path: Path = QDRANT_PATH):
        self.sqlite_path = Path(sqlite_path)
        self.qdrant_path = Path(qdrant_path)
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self.qdrant_path.mkdir(parents=True, exist_ok=True)

        self.conn = sqlite3.connect(str(self.sqlite_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self._init_sqlite()

        self.qdrant = QdrantClient(path=str(self.qdrant_path))
        self._init_qdrant()

    def _init_sqlite(self):
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS videos (
                video_path TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                size_bytes INTEGER,
                is_supported INTEGER,
                unsupported_reason TEXT,
                container_format TEXT,
                codec TEXT,
                width INTEGER,
                height INTEGER,
                duration_sec REAL,
                r_fps REAL,
                avg_fps REAL,
                is_vfr_anomalous INTEGER,
                spectral_mode TEXT,
                burned_in_clock_sample TEXT,
                indexed_at TEXT
            );

            CREATE TABLE IF NOT EXISTS episodes (
                episode_id TEXT PRIMARY KEY,
                video_path TEXT NOT NULL,
                video_name TEXT NOT NULL,
                start_sec REAL NOT NULL,
                end_sec REAL NOT NULL,
                duration_sec REAL NOT NULL,
                max_people INTEGER,
                person_frames INTEGER,
                avg_conf REAL,
                spectral_mode TEXT,
                FOREIGN KEY(video_path) REFERENCES videos(video_path)
            );

            CREATE TABLE IF NOT EXISTS episode_suspicion (
                episode_id TEXT PRIMARY KEY,
                video_path TEXT NOT NULL,
                video_name TEXT NOT NULL,
                start_sec REAL NOT NULL,
                end_sec REAL NOT NULL,
                duration_sec REAL NOT NULL,
                spectral_mode TEXT,
                risk_score INTEGER NOT NULL,
                risk_level TEXT NOT NULL,
                is_suspicious INTEGER NOT NULL,
                transaction_behavior TEXT,
                categories_json TEXT,
                kinematic_flags_json TEXT,
                tamper_json TEXT,
                reasoning TEXT,
                snapshots_json TEXT,
                telemetry_json TEXT
            );

            CREATE TABLE IF NOT EXISTS tracks (
                track_id TEXT PRIMARY KEY,
                episode_id TEXT NOT NULL,
                video_path TEXT NOT NULL,
                video_name TEXT NOT NULL,
                start_sec REAL NOT NULL,
                end_sec REAL NOT NULL,
                visibility_tier TEXT,
                spectral_mode TEXT,
                upper_type TEXT,
                upper_color TEXT,
                upper_secondary_color TEXT,
                upper_pattern TEXT,
                sleeve_length TEXT,
                lower_type TEXT,
                lower_color TEXT,
                accessories_json TEXT,
                indian_attire_json TEXT,
                summary_text TEXT,
                best_crop_path TEXT,
                dna_json TEXT NOT NULL
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS tracks_fts USING fts5(
                track_id UNINDEXED,
                video_name,
                upper_type,
                upper_color,
                upper_secondary_color,
                upper_pattern,
                lower_type,
                lower_color,
                accessories_text,
                summary_text
            );
            """
        )
        self.conn.commit()

    def _init_qdrant(self):
        cols = [c.name for c in self.qdrant.get_collections().collections]
        if COLLECTION_NAME not in cols:
            self.qdrant.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config={
                    "siglip2_full": qm.VectorParams(size=768, distance=qm.Distance.COSINE),
                    "siglip2_upper": qm.VectorParams(size=768, distance=qm.Distance.COSINE),
                },
            )

    def save_video_and_episodes(self, mining: EpisodeMiningResult):
        p = mining.probe
        now = datetime.now().isoformat(timespec="seconds")
        self.conn.execute(
            "INSERT OR REPLACE INTO videos VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                p.path, p.filename, p.sha256, p.size_bytes, int(p.is_supported),
                p.unsupported_reason, p.container_format, p.codec, p.width, p.height,
                p.duration_sec, p.r_fps, p.avg_fps, int(p.is_vfr_anomalous),
                p.spectral_mode, p.burned_in_clock_sample, now,
            ),
        )
        self.conn.execute("DELETE FROM episodes WHERE video_path = ?", (p.path,))
        for ep in mining.episodes:
            self.conn.execute(
                "INSERT OR REPLACE INTO episodes VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    ep.episode_id, ep.video_path, ep.video_name, ep.start_sec, ep.end_sec,
                    ep.duration_sec, ep.max_people, ep.person_frames, ep.avg_conf, ep.spectral_mode,
                ),
            )
        self.conn.commit()

    def save_episode_suspicion(self, susp: dict):
        self.conn.execute(
            "INSERT OR REPLACE INTO episode_suspicion VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                susp["episode_id"],
                susp["video_path"],
                susp["video_name"],
                susp["start_sec"],
                susp["end_sec"],
                susp["duration_sec"],
                susp["spectral_mode"],
                susp["risk_score"],
                susp["risk_level"],
                int(bool(susp["is_suspicious"])),
                susp.get("transaction_behavior"),
                json.dumps(susp.get("categories") or []),
                json.dumps(susp.get("kinematic_flags") or []),
                json.dumps(susp.get("tamper_events") or []),
                susp.get("reasoning") or "",
                json.dumps(susp.get("snapshots") or []),
                json.dumps(susp.get("telemetry") or {}),
            ),
        )
        self.conn.commit()

    def save_track_dna(self, dna: dict, vectors: dict[str, Optional[np.ndarray]]):
        tid = dna["track_id"]
        uw = dna["upper_wear"]
        lw = dna["lower_wear"]
        acc_list = dna.get("accessories", [])
        carried_list = dna.get("carried_objects", [])
        ind_list = dna.get("indian_attire_tags", [])
        best_crop = dna["keyframes"][0]["crop_path"] if dna.get("keyframes") else None

        fts_tags = " ".join(
            acc_list
            + carried_list
            + ind_list
            + [
                dna.get("face_concealment") or "",
                dna.get("identifying_details") or "",
                uw.get("visible_text") or "",
            ]
        ).strip()

        self.conn.execute(
            "INSERT OR REPLACE INTO tracks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                tid, dna["episode_id"], dna["video_path"], dna["video_name"],
                dna["start_sec"], dna["end_sec"], dna["visibility_tier"], dna["spectral_mode"],
                uw.get("primary_type"), uw.get("primary_color"), uw.get("secondary_color"),
                uw.get("pattern"), uw.get("sleeve_length"),
                lw.get("type"), lw.get("primary_color"),
                json.dumps(acc_list), json.dumps(ind_list), dna["summary_text"],
                best_crop, json.dumps(dna),
            ),
        )
        self.conn.execute("DELETE FROM tracks_fts WHERE track_id = ?", (tid,))
        self.conn.execute(
            "INSERT INTO tracks_fts VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                tid, dna["video_name"],
                uw.get("primary_type") or "", uw.get("primary_color") or "",
                uw.get("secondary_color") or "", uw.get("pattern") or "",
                lw.get("type") or "", lw.get("primary_color") or "",
                fts_tags, dna["summary_text"],
            ),
        )
        self.conn.commit()

        vec_dict = {}
        if vectors.get("siglip2_full") is not None:
            vec_dict["siglip2_full"] = vectors["siglip2_full"].tolist()
        if vectors.get("siglip2_upper") is not None:
            vec_dict["siglip2_upper"] = vectors["siglip2_upper"].tolist()

        payload = {
            "track_id": tid,
            "episode_id": dna["episode_id"],
            "video_name": dna["video_name"],
            "video_path": dna["video_path"],
            "start_sec": dna["start_sec"],
            "end_sec": dna["end_sec"],
            "visibility_tier": dna["visibility_tier"],
            "spectral_mode": dna["spectral_mode"],
            "upper_type": uw.get("primary_type"),
            "upper_color": uw.get("primary_color"),
            "upper_secondary_color": uw.get("secondary_color"),
            "upper_pattern": uw.get("pattern"),
            "lower_type": lw.get("type"),
            "lower_color": lw.get("primary_color"),
            "accessories": acc_list,
            "carried_objects": carried_list,
            "indian_attire_tags": ind_list,
            "face_concealment": dna.get("face_concealment"),
            "summary_text": dna["summary_text"],
            "best_crop_path": best_crop,
        }
        self.qdrant.upsert(
            collection_name=COLLECTION_NAME,
            points=[qm.PointStruct(id=_point_uuid(tid), vector=vec_dict, payload=payload)],
        )

    def close(self):
        self.conn.close()
        self.qdrant.close()


# ---------------------------------------------------------------------------
# Natural-Language Query Parsing & Hybrid Ranking
# ---------------------------------------------------------------------------

def parse_clothing_query(query: str) -> dict:
    """Extract structured colors, garment types, and accessories/carried items from natural language."""
    q = query.lower().strip()
    colors: list[str] = []
    for phrase, mapped in sorted(COLOR_QUERY_ALIASES.items(), key=lambda x: -len(x[0])):
        if re.search(rf"\b{re.escape(phrase)}\b", q):
            for c in mapped:
                if c not in colors:
                    colors.append(c)
            q = re.sub(rf"\b{re.escape(phrase)}\b", " ", q)

    garments: list[str] = []
    for phrase, mapped in sorted(GARMENT_QUERY_ALIASES.items(), key=lambda x: -len(x[0])):
        if re.search(rf"\b{re.escape(phrase)}\b", q):
            for g in mapped:
                if g not in garments:
                    garments.append(g)

    accessories: list[str] = []
    for phrase, mapped in sorted(ACCESSORY_QUERY_ALIASES.items(), key=lambda x: -len(x[0])):
        if re.search(rf"\b{re.escape(phrase)}\b", q):
            for a in mapped:
                if a not in accessories:
                    accessories.append(a)

    return {
        "raw": query,
        "colors": colors,
        "garments": garments,
        "accessories": accessories,
    }


def _color_soft_score(target_colors: list[str], track_color: Optional[str]) -> float:
    if not target_colors or not track_color or track_color == "ir_monochrome":
        return 0.0
    if track_color in target_colors:
        return 1.0
    ref = BOLO_COLOR_PALETTE_LAB.get(track_color)
    if not ref:
        return 0.0
    best = 0.0
    for tc in target_colors:
        t_ref = BOLO_COLOR_PALETTE_LAB.get(tc)
        if not t_ref:
            continue
        de = math.sqrt((ref[0] - t_ref[0]) ** 2 + 1.96 * ((ref[1] - t_ref[1]) ** 2 + (ref[2] - t_ref[2]) ** 2))
        best = max(best, math.exp(-((de / 28.0) ** 2)))
    return float(best)


def search_clothing(
    store: ForensicStore,
    query: str,
    siglip,
    top_k: int = 20,
    color_filter: Optional[str] = None,
    garment_filter: Optional[str] = None,
    accessory_filter: Optional[str] = None,
    suspicious_only: bool = False,
) -> list[dict]:
    """
    Hybrid search combining Qdrant SigLIP 2 visual similarity + Qwen3-VL structured
    clothing/accessory/carried-object matching + FTS5/text keyword matching.
    """
    parsed = parse_clothing_query(query)
    if color_filter:
        for c in COLOR_QUERY_ALIASES.get(color_filter.lower(), [color_filter.lower()]):
            if c not in parsed["colors"]:
                parsed["colors"].append(c)
    if garment_filter:
        for g in GARMENT_QUERY_ALIASES.get(garment_filter.lower(), [garment_filter.lower()]):
            if g not in parsed["garments"]:
                parsed["garments"].append(g)
    if accessory_filter:
        for a in ACCESSORY_QUERY_ALIASES.get(accessory_filter.lower(), [accessory_filter.lower()]):
            if a not in parsed["accessories"]:
                parsed["accessories"].append(a)

    prompt = f"a CCTV image of a person wearing {query}" if query.strip() else "a person in an ATM"
    q_vec = siglip.encode_texts([prompt])[0].tolist()

    res_full = store.qdrant.query_points(
        collection_name=COLLECTION_NAME, query=q_vec, using="siglip2_full", limit=max(top_k * 3, 50), with_payload=True
    ).points
    res_upper = store.qdrant.query_points(
        collection_name=COLLECTION_NAME, query=q_vec, using="siglip2_upper", limit=max(top_k * 3, 50), with_payload=True
    ).points

    sim_map: dict[str, dict] = {}
    for pt in res_full:
        tid = pt.payload["track_id"]
        sim_map[tid] = {"full_sim": float(pt.score), "upper_sim": 0.0}
    for pt in res_upper:
        tid = pt.payload["track_id"]
        sim_map.setdefault(tid, {"full_sim": 0.0, "upper_sim": 0.0})
        sim_map[tid]["upper_sim"] = float(pt.score)

    ep_susp_map: dict[str, dict] = {}
    for srow in store.conn.execute("SELECT * FROM episode_suspicion").fetchall():
        ep_susp_map[srow["episode_id"]] = {
            "risk_score": srow["risk_score"],
            "risk_level": srow["risk_level"],
            "is_suspicious": bool(srow["is_suspicious"]),
            "categories": json.loads(srow["categories_json"] or "[]"),
            "reasoning": srow["reasoning"] or "",
        }

    rows = store.conn.execute("SELECT * FROM tracks").fetchall()
    scored_results: list[dict] = []

    for row in rows:
        tid = row["track_id"]
        ep_id = row["episode_id"]
        dna = json.loads(row["dna_json"])
        ep_risk = ep_susp_map.get(ep_id, {"risk_score": 0, "risk_level": "normal", "is_suspicious": False, "categories": []})
        if suspicious_only and not ep_risk["is_suspicious"] and not (dna.get("suspicion_flags") or []):
            continue

        uw = dna["upper_wear"]
        lw = dna["lower_wear"]
        accs = set(dna.get("accessories", []) + dna.get("carried_objects", []) + dna.get("indian_attire_tags", []))

        s_fb = sim_map.get(tid, {}).get("full_sim", 0.0)
        s_uz = sim_map.get(tid, {}).get("upper_sim", 0.0)
        if parsed["garments"] and any(g in ("t-shirt", "shirt", "jacket", "hoodie", "sweater", "kurta") for g in parsed["garments"]):
            vlm_sim = 0.65 * s_uz + 0.35 * s_fb
        else:
            vlm_sim = 0.50 * s_fb + 0.50 * s_uz

        color_score = 0.0
        if parsed["colors"]:
            is_lower_q = any(g in ("pants", "jeans", "shorts", "skirt") for g in parsed["garments"])
            if is_lower_q:
                color_score = _color_soft_score(parsed["colors"], lw.get("primary_color"))
            else:
                s_u = _color_soft_score(parsed["colors"], uw.get("primary_color"))
                s_sec = 0.85 * _color_soft_score(parsed["colors"], uw.get("secondary_color"))
                s_out = _color_soft_score(parsed["colors"], (uw.get("outer_layer") or {}).get("primary_color"))
                color_score = max(s_u, s_sec, s_out)

        garment_score = 0.0
        if parsed["garments"]:
            u_type = (uw.get("primary_type") or "").lower()
            o_type = ((uw.get("outer_layer") or {}).get("type") or "").lower()
            l_type = (lw.get("type") or "").lower()
            f_type = ((dna.get("footwear") or {}).get("type") or "").lower()
            if any(g in (u_type, o_type, l_type, f_type) for g in parsed["garments"]):
                garment_score = 1.0

        acc_score = 0.0
        if parsed["accessories"]:
            matched_acc = sum(1 for a in parsed["accessories"] if a in accs)
            if matched_acc > 0:
                acc_score = matched_acc / len(parsed["accessories"])

        q_tokens = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) >= 3]
        blob = " ".join(
            [
                str(dna.get("summary_text") or ""),
                str(uw.get("visible_text") or ""),
                str(dna.get("identifying_details") or ""),
                str(dna.get("face_concealment") or ""),
                " ".join(accs),
            ]
        ).lower()
        kw_hits = sum(1 for tok in q_tokens if tok in blob)
        kw_score = (kw_hits / len(q_tokens)) if q_tokens else 0.0

        vlm_norm = max(0.0, min(1.0, (vlm_sim - 0.05) / 0.25))
        weights = {
            "vlm": 0.30,
            "color": 0.26 if parsed["colors"] else 0.0,
            "garment": 0.18 if parsed["garments"] else 0.0,
            "acc": 0.16 if parsed["accessories"] else 0.0,
            "kw": 0.16 if q_tokens else 0.0,
        }
        w_sum = sum(weights.values()) or 1.0
        composite = (
            weights["vlm"] * vlm_norm
            + weights["color"] * color_score
            + weights["garment"] * garment_score
            + weights["acc"] * acc_score
            + weights["kw"] * kw_score
        ) / w_sum

        scored_results.append(
            {
                "track_id": tid,
                "video_name": dna["video_name"],
                "video_path": dna["video_path"],
                "episode_id": ep_id,
                "start_sec": dna["start_sec"],
                "end_sec": dna["end_sec"],
                "visibility_tier": dna["visibility_tier"],
                "spectral_mode": dna["spectral_mode"],
                "score": round(composite, 4),
                "siglip_sim": round(vlm_sim, 4),
                "color_score": round(color_score, 3),
                "garment_score": round(garment_score, 3),
                "acc_score": round(acc_score, 3),
                "upper_wear": uw,
                "lower_wear": lw,
                "footwear": dna.get("footwear"),
                "accessories": dna.get("accessories", []),
                "carried_objects": dna.get("carried_objects", []),
                "indian_attire_tags": dna.get("indian_attire_tags", []),
                "face_concealment": dna.get("face_concealment", "none"),
                "identifying_details": dna.get("identifying_details"),
                "risk_score": ep_risk.get("risk_score", 0),
                "risk_level": ep_risk.get("risk_level", "normal"),
                "suspicion_flags": sorted(set((dna.get("suspicion_flags") or []) + ep_risk.get("categories", []))),
                "summary_text": dna["summary_text"],
                "keyframes": dna.get("keyframes", []),
            }
        )

    scored_results.sort(key=lambda x: x["score"], reverse=True)
    return scored_results[:top_k]


# ---------------------------------------------------------------------------
# Visual HTML Dashboard Generator
# ---------------------------------------------------------------------------

def _fmt_ts(sec: float) -> str:
    m, s = divmod(max(0, int(round(sec))), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def generate_html_report(
    results: list[dict],
    title: str,
    out_path: Path = REPORTS_DIR / "report.html",
    query: Optional[str] = None,
    suspicious_episodes: Optional[list[dict]] = None,
) -> Path:
    """Create a self-contained HTML forensic dashboard with Suspicious Alerts + High-Recall Track Cards."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    susp_html = ""
    if suspicious_episodes:
        flagged = [e for e in suspicious_episodes if e.get("is_suspicious") or e.get("risk_score", 0) >= 35]
        flagged.sort(key=lambda x: x.get("risk_score", 0), reverse=True)
        if flagged:
            scards = []
            for se in flagged:
                lvl = se.get("risk_level", "medium").upper()
                lvl_cls = lvl.lower()
                cats = "".join(f'<span class="badge warn">{c}</span>' for c in (se.get("categories") or []) if c != "none")
                kins = "".join(f'<span class="badge kin">{k}</span>' for k in (se.get("kinematic_flags") or []))
                snaps = []
                for sp in (se.get("snapshots") or [])[:4]:
                    if sp and Path(sp).exists():
                        rel = Path(sp).resolve().as_uri()
                        snaps.append(f'<div class="thumb"><img src="{rel}" alt="scene"/></div>')
                tel = se.get("telemetry") or {}
                scards.append(
                    f"""
                    <div class="card susp {lvl_cls}">
                      <div class="card-head">
                        <div>
                          <span class="risk-pill {lvl_cls}">{lvl} · {se.get('risk_score', 0)}/100</span>
                          <span class="vid">{se['video_name']}</span>
                          <span class="ts">{_fmt_ts(se['start_sec'])} - {_fmt_ts(se['end_sec'])} ({se['duration_sec']:.1f}s)</span>
                        </div>
                        <div class="meta">
                          <span class="pill">{se['episode_id']}</span>
                          <span class="pill">Tx: {se.get('transaction_behavior', 'unclear')}</span>
                          <span class="pill">MaxPpl: {tel.get('max_simultaneous_people', 1)}</span>
                        </div>
                      </div>
                      <div class="summary">{se.get('reasoning', '')}</div>
                      <div class="badges">{cats}{kins}</div>
                      <div class="thumbs">{''.join(snaps)}</div>
                    </div>
                    """
                )
            susp_html = f'<h2 class="sec-title">Suspicious Behaviour &amp; Transaction Alerts ({len(flagged)})</h2>{"".join(scards)}'

    cards_html = []
    for rank, r in enumerate(results, 1):
        uw = r.get("upper_wear", {})
        lw = r.get("lower_wear", {})
        accs = r.get("accessories", [])
        carried = r.get("carried_objects", [])
        imgs = []
        for kf in r.get("keyframes", [])[:4]:
            cp = kf.get("crop_path")
            if cp and Path(cp).exists():
                rel = Path(cp).resolve().as_uri()
                imgs.append(
                    f'<div class="thumb"><img src="{rel}" alt="kf"/><div class="cap">{kf["pts_sec"]:.1f}s</div></div>'
                )
        badges = "".join(f'<span class="badge acc">{a}</span>' for a in accs)
        car_badges = "".join(f'<span class="badge car">{c}</span>' for c in carried)
        ind = "".join(f'<span class="badge ind">{t}</span>' for t in r.get("indian_attire_tags", []))
        if not (badges or car_badges or ind):
            badges = '<span class="badge none">no accessories detected</span>'
        conceal = r.get("face_concealment", "none")
        conceal_pill = f'<span class="pill warn-pill">conceal: {conceal}</span>' if conceal and conceal != "none" else ""
        r_lvl = r.get("risk_level", "normal")
        risk_pill = f'<span class="risk-pill {r_lvl}">risk {r.get("risk_score", 0)}</span>' if r.get("risk_score", 0) >= 38 else ""
        score_line = f"Score: <b>{r['score']:.3f}</b> (SigLIP {r.get('siglip_sim', 0):.3f} | Color {r.get('color_score', 0):.2f} | Garment {r.get('garment_score', 0):.2f} | Acc {r.get('acc_score', 0):.2f})" if "score" in r else ""
        cards_html.append(
            f"""
            <div class="card">
              <div class="card-head">
                <div>
                  <span class="rank">#{rank}</span>
                  {risk_pill}
                  <span class="vid">{r['video_name']}</span>
                  <span class="ts">{_fmt_ts(r['start_sec'])} - {_fmt_ts(r['end_sec'])} ({r['start_sec']:.1f}s .. {r['end_sec']:.1f}s)</span>
                </div>
                <div class="meta">
                  {conceal_pill}
                  <span class="pill">{r['track_id']}</span>
                  <span class="pill">{r['visibility_tier']}</span>
                  <span class="pill">{r['spectral_mode']}</span>
                </div>
              </div>
              {f'<div class="score">{score_line}</div>' if score_line else ''}
              <div class="summary">{r['summary_text']}</div>
              <div class="details">
                <span><b>Upper:</b> {uw.get('primary_color')} {uw.get('primary_type')} ({uw.get('pattern')}, {uw.get('sleeve_length')} sleeve)</span>
                <span><b>Lower:</b> {lw.get('primary_color')} {lw.get('type')}</span>
                {f"<span><b>Text/Logo:</b> {uw['visible_text']}</span>" if uw.get('visible_text') else ''}
                {f"<span><b>ID Details:</b> {r['identifying_details']}</span>" if r.get('identifying_details') else ''}
              </div>
              <div class="badges">{badges}{car_badges}{ind}</div>
              <div class="thumbs">{''.join(imgs)}</div>
            </div>
            """
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{title}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 24px; }}
  h1 {{ margin: 0 0 6px; font-size: 22px; color: #38bdf8; }}
  .sec-title {{ margin: 18px 0 10px; font-size: 17px; color: #f87171; }}
  .sub {{ color: #94a3b8; margin-bottom: 20px; font-size: 14px; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px 16px; margin-bottom: 14px; }}
  .card.susp.critical {{ border-color: #ef4444; background: #2a161b; }}
  .card.susp.high {{ border-color: #f97316; background: #291c15; }}
  .card.susp.medium {{ border-color: #eab308; background: #262214; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }}
  .rank {{ background: #0284c7; color: #fff; font-weight: 700; padding: 2px 8px; border-radius: 6px; margin-right: 8px; }}
  .risk-pill {{ font-weight: 700; font-size: 11px; padding: 2px 8px; border-radius: 6px; margin-right: 6px; color: #fff; text-transform: uppercase; }}
  .risk-pill.critical {{ background: #dc2626; }}
  .risk-pill.high {{ background: #ea580c; }}
  .risk-pill.medium {{ background: #ca8a04; }}
  .risk-pill.low {{ background: #475569; }}
  .vid {{ font-weight: 700; font-size: 15px; color: #f8fafc; }}
  .ts {{ color: #4ade80; font-weight: 600; margin-left: 10px; }}
  .pill {{ background: #334155; color: #cbd5e1; padding: 2px 8px; border-radius: 999px; font-size: 12px; margin-left: 4px; }}
  .warn-pill {{ background: #991b1b; color: #fecaca; }}
  .score {{ margin-top: 8px; font-size: 13px; color: #fbbf24; }}
  .summary {{ margin-top: 8px; font-size: 14px; color: #f1f5f9; }}
  .details {{ margin-top: 6px; font-size: 13px; color: #cbd5e1; display: flex; gap: 20px; flex-wrap: wrap; }}
  .badges {{ margin-top: 8px; display: flex; gap: 6px; flex-wrap: wrap; }}
  .badge {{ padding: 2px 8px; border-radius: 6px; font-size: 12px; }}
  .badge.acc {{ background: #7c3aed; color: #fff; }}
  .badge.car {{ background: #0d9488; color: #fff; }}
  .badge.ind {{ background: #d97706; color: #fff; }}
  .badge.warn {{ background: #b91c1c; color: #fff; }}
  .badge.kin {{ background: #0369a1; color: #fff; }}
  .badge.none {{ background: #334155; color: #94a3b8; }}
  .thumbs {{ margin-top: 10px; display: flex; gap: 10px; flex-wrap: wrap; }}
  .thumb {{ background: #0f172a; padding: 4px; border-radius: 6px; text-align: center; }}
  .thumb img {{ height: 150px; border-radius: 4px; display: block; }}
  .cap {{ font-size: 11px; color: #94a3b8; margin-top: 3px; }}
</style>
</head>
<body>
  <h1>{title}</h1>
  <div class="sub">{f'Query: <b>{query}</b> · ' if query else ''}Tracks: {len(results)} · Generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>
  {susp_html}
  <h2 class="sec-title" style="color:#38bdf8;">Person Tracks &amp; Clothing/Accessories ({len(cards_html)})</h2>
  {''.join(cards_html) if cards_html else '<p>No matching tracks found.</p>'}
</body>
</html>"""
    out_path.write_text(html, encoding="utf-8")
    return out_path
