# ATM CCTV Forensic Episode Extraction, High-Recall Clothing/Accessories & Suspicion Analytics (v5)

Clean `uv`-managed v5 pipeline implementing:
1. **Stage 0–1 (Ingestion & Batched Pass-1 Episode Extraction)**: SHA-256 custody hash, `.dav` (`DHAV`) magic-byte guard, PTS-based decoding (immune to anomalous `100/1` fps headers), `RapidOCR` burned-in DVR clock sample, `RGB_VISIBLE` vs `NIR_GRAYSCALE` detection, fast gradient tamper check, and micro-batched `YOLO26l-Pose` (`FP16`) episode mining with ZNCC wall-poster rejection (`42.5x–66.1x` real-time on RTX 4060).
2. **Stage 2–3 (Coarse-Seeked Pass-2 Pose Tracking & SigLIP 2 Vectors)**: Keyframe seeking across `>8s` idle gaps, `BoT-SORT` + `YOLO26l-Pose` 17-keypoint kinematics (crowding, shoulder-surfing proximity, extended dwell), Top-5 sharp keyframe crops, 4 chronological scene snapshots per episode, and `SigLIP 2` (`768-d`) visual embeddings.
3. **Stage 4–5 (Parallel Qwen3-VL Audit, Risk Fusion & Hybrid Search)**: Parallel `llama-server.exe` (`Qwen3-VL-4B`/`8B`, `-np 2`) extracting high-recall clothing, 26 accessories, 11 carried objects, logos, and multi-frame episode suspicion/transaction audits, persisted in **SQLite (WAL + FTS5)** + **Qdrant Local** with visual HTML dashboards.

See [PIPELINE_ARCHITECTURE.md](PIPELINE_ARCHITECTURE.md) for the full stage-by-stage technical specification, models used, investigator benefits, and implemented vs. unimplemented feature inventory (including face extraction status).

## Commands

```powershell
# 1. Extract only people-present clip timestamps (saves to SQLite + optional JSON)
uv run atm-forensics extract-episodes "<video_or_dir>" --json-out data\episodes.json

# 2. Full Two-Tier v5 pipeline (Pass-1 + Seeked Pose Pass-2 + SigLIP2 + Parallel Qwen3-VL Clothing & Suspicion)
uv run atm-forensics index "<video_or_dir>" --vlm 4b --parallel-slots 2 --report-path reports\v5_indexed.html

# 3. Search by clothing, accessories, carried objects, or logos (supports --suspicious-only)
uv run atm-forensics search "blue tshirt" --top-k 10 --report-path reports\v5_search_blue_tshirt.html

# 4. Review flagged suspicious episodes, saved episodes, or indexed tracks
uv run atm-forensics list-suspicious --min-score 35 --report-path reports\v5_suspicious_alerts.html
uv run atm-forensics list-episodes
uv run atm-forensics list-tracks
```
