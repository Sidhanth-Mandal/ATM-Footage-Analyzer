# ATM CCTV Forensic Analytics Pipeline — Architecture & Feature Specification (v5)

> **Version:** v5 (`yolo26_pose` + Coarse Seek + `SigLIP 2` Vectors + Parallel `Qwen3-VL` Clothing/Accessories & Multi-Frame Suspicion Audit)
> **Hardware Target:** Single Consumer/Workstation GPU (`NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB VRAM`) managed via `uv` (`Python 3.12`)

---

## 1. End-to-End Pipeline Architecture Overview

The pipeline converts raw, multi-format ATM CCTV exports (hours of largely empty vestibule footage) into searchable forensic person profiles (high-recall clothing, footwear, jewelry, bags, carried objects, logos, and visible identifiers) and ranked **Suspicious Behaviour & Transaction Risk Alerts**, stored locally in **SQLite (WAL + FTS5)** + **Qdrant Local** and rendered as **self-contained HTML dashboards** and Rich CLI tables.

To fit comfortably inside **8 GB VRAM** without model thrashing, indexing runs in a **Two-Tier VRAM Execution Lifecycle**:
- **Tier-A (Detection, Tracking, Pose Kinematics & Visual Vectors):** `YOLO26l-Pose` (`FP16`) + `BoT-SORT` + `SigLIP 2` run sequentially across input videos, writing lightweight cropped images, scene snapshots, and embeddings, then explicitly release PyTorch CUDA memory (`release_torch_vram`).
- **Tier-B (Parallel Semantic & Behavioral Reasoning):** Local `llama.cpp` (`llama-server.exe`) loads `Qwen3-VL-4B` (or optional `8B`) across `-np 2` continuous-batching slots to perform both **High-Recall Clothing/Accessory Extraction** (per track) and **Multi-Frame Episode Suspicion Auditing** (per episode).

```mermaid
flowchart TD
    V["Input ATM Video Files (.mp4, .avi, .mkv, .mov, .wmv, .flv, .mpg)"] --> S0["Stage 0: Ingestion & Validation (ingest.py)"]
    S0 -->|"DHAV / Corrupt"| ERR["Reject & Report Export Instructions"]
    S0 -->|"ffprobe + SHA-256 + RapidOCR Clock + HSV/RGB Spectral Mode"| S1["Stage 1 / Pass-1: Motion-Gated Episode Mining (episodes.py)"]
    S1 -->|"320x180 EMA Motion + Gradient Tamper + YOLO26l-Pose Batch=8 FP16 + ZNCC Poster Filter"| EP["Active People Episodes + Tamper Events"]
    EP -->|"Coarse Keyframe Seek Across >8s Idle Gaps"| S2["Stage 2 / Pass-2: Tracking & Pose Kinematics (tracking.py)"]
    S2 -->|"YOLO26l-Pose FP16 + BoT-SORT + Pose Kinematics + Scene Snapshots"| TRK["PersonTracklets (Top-5 Crops) + EpisodeBehaviorTelemetry (4 Scene Snapshots)"]
    TRK --> S3["Stage 3 Tier-A: Visual Vectorization (clothing.py)"]
    S3 -->|"SigLIP 2 FP16 Embeddings (768-d Full & Upper)"| REL["Release Tier-A VRAM (release_torch_vram)"]
    REL --> S4["Stage 4 Tier-B: Parallel Qwen3-VL via llama-server -np 2 (vlm.py)"]
    S4 -->|"4A: 2-Crop Track Profiling"| CLO["High-Recall Clothing, Jewelry, Bags, Carried Items & ID Cues"]
    S4 -->|"4B: 4-Frame Episode Audit"| SUSP["Multi-Frame Suspicious Behavior & Transaction Audit"]
    CLO --> S5["Stage 5: Risk Fusion & Hybrid Storage (storage.py)"]
    SUSP --> S5
    S5 --> DB["SQLite (WAL + FTS5) + Qdrant Local (Cosine Multi-Vector)"]
    DB --> OUT["Outputs: CLI Search / List Commands + Visual HTML Dashboards"]
```

---

## 2. Stage-by-Stage Pipeline Breakdown

### Stage 0: Forensic Ingestion, Chain-of-Custody & Format Validation ([`ingest.py`](file:///c:/Data/hackathons/rajasthan-police-hackathon-26/project/src/atm_forensics/ingest.py))

| Aspect | Specification |
| :--- | :--- |
| **Models / Tools Used** | Native Python `hashlib` (SHA-256), `ffprobe` (`FFmpeg`), `PyAV` (`av` 19.x), **RapidOCR** (`rapidocr-onnxruntime`), OpenCV HSV/BGR math |
| **What Happens** | 1. Computes a full **SHA-256 hash** (`4 MB` streaming chunks) and file size.<br>2. Reads the first 16 magic bytes to intercept proprietary **`DHAV` (`.dav`)** DVR wrappers.<br>3. Runs `ffprobe` to extract container format, codec (`h264`, `hevc`, `mpeg4`), resolution, `duration_sec`, `r_frame_rate`, and `avg_frame_rate`. Flags anomalous VFR metadata headers (e.g., `100/1` fps headers found in CCTV exports).<br>4. Decodes up to 3 sample frames and classifies **`RGB_VISIBLE`** vs **`NIR_GRAYSCALE`** (Night Infrared) using HSV saturation (`< 14.0`) and R/G/B channel divergence (`< 10.0`).<br>5. Crops top-left and top-right OSD bands (`14%` frame height) and runs **RapidOCR** with regex date/time matching (`DATE_RE`, `TIME_RE`) to record `burned_in_clock_sample`. |
| **Why It Exists** | Police CCTV exports frequently arrive with proprietary DVR containers, corrupted `100 fps` headers that break naive frame-index timing, or night-vision IR clips where color models would otherwise guess false colors. |
| **Benefit to Investigators** | Establishes cryptographic **chain-of-custody** (SHA-256), prevents timestamp drift by anchoring everything to true **Presentation Timestamps (`frame.pts * time_base`)**, captures the DVR's on-screen clock string, and suppresses fake color tags on monochrome night footage. |

---

### Stage 1 (Pass-1): Motion-Gated Episode Mining & Camera Tampering ([`episodes.py`](file:///c:/Data/hackathons/rajasthan-police-hackathon-26/project/src/atm_forensics/episodes.py))

| Aspect | Specification |
| :--- | :--- |
| **Models / Tools Used** | `PyAV` (`stream.thread_type = "AUTO"`, safe because Pass-1 reads sequentially to EOF without `break`), `320x180` Exponential Moving Average (`EMA`) background model + pixel difference gradient tamper check, **`YOLO26l-Pose`** (`C:\ATMCCTV\models\yolo26l-pose.pt`, `quantize="fp16"`, `batch_yolo_size=8`) — optional fallback backends `yolo26` (`yolo26l.pt`) or `rfdetr` (`models/roboflow/rf-detr-medium.pth`) |
| **What Happens** | 1. Samples frames by true PTS at `2.0 fps`.<br>2. Evaluates motion against `bg_ema` (`motion_diff_thresh=12.0`, `motion_area_ratio_thresh=0.004`) plus a periodic **heartbeat check** every `4.0s` (catches completely motionless people already inside).<br>3. Runs fast CPU tamper heuristics (`_edge_energy` horizontal/vertical intensity jumps + `5x5` spatial cell variance check) to flag sustained `>= 2.5s` `edge_density_collapse` or `uniform_occlusion` (e.g., camera sprayed, taped, or covered).<br>4. Batches up to **8 triggered frames** onto GPU in FP16 via `YOLO26l-Pose` (`detect_persons_batch`).<br>5. **Wall-Poster / Static Ghost Filter:** Inside each detected person bbox, measures background diff and illumination-invariant Zero-Normalized Cross-Correlation (**ZNCC**). Rejects detections that are structurally identical to the static background (`zncc >= 0.77` and low motion/shift), such as human faces/bodies printed on ATM marketing posters.<br>6. Merges verified detections within `episode_merge_gap_sec = 5.0s` and pads each clip by `±3.0s` into `PersonEpisode` timestamp windows (`E001`, `E002`, ...). |
| **Why It Exists** | ATM footage is idle 70–95% of the time and often has bank advertisement posters featuring people on the wall behind customers. Running heavy models on empty frames wastes GPU time, while naive detectors trigger hundreds of false clips on posters. |
| **Benefit to Investigators** | Compresses 16+ hours of empty footage down to exact active human timestamps at **`42.5x–66.1x` real-time** (`72.5s` for ~61 min of diverse video), while automatically flagging **camera tampering / lens obstruction windows**. |

---

### Stage 2 (Pass-2): Coarse-Seeked Tracking, Pose Kinematics & Scene Snapshots ([`tracking.py`](file:///c:/Data/hackathons/rajasthan-police-hackathon-26/project/src/atm_forensics/tracking.py))

| Aspect | Specification |
| :--- | :--- |
| **Models / Tools Used** | `PyAV` coarse keyframe seek (`container.seek`, default single-threaded decode to avoid Windows HEVC early-break deadlock), **`YOLO26l-Pose`** (`quantize="fp16"` single-pass boxes + 17 COCO keypoints), **`BoTSORTTracker`** (`roboflow/trackers`, `enable_cmc=False`, `lost_track_buffer=max(int(fps*15), 35)`, `track_activation_threshold=0.35`, `high_conf_det_threshold=0.38`) — optional CPU `RTMPose-m` fallback only when not using `yolo26_pose` |
| **What Happens** | 1. **Coarse Keyframe Seek:** Opens each video once and issues `container.seek(..., backward=True)` whenever the gap before the next active episode exceeds `8.0s`, jumping over hundreds of idle seconds in `4–49 ms`.<br>2. **Unified Tracking + Pose:** Inside each episode at `2.5 fps`, extracts person boxes + 17 COCO keypoints simultaneously and tracks individuals with `BoT-SORT` (`enable_cmc=False` because ATM cameras are static). Filters short `< 3` frame / `< 1.2s` blips and residual static posters.<br>3. **Visibility Tiering & Top-5 Keyframes:** Uses shoulder/hip/knee/ankle keypoints to classify each crop as `FULL_BODY`, `UPPER_BODY_ONLY`, or `HEAD_SHOULDERS_ONLY`, computes `shoulder-to-hip` `upper_bbox`, scores crops via `log(area) * log(sharpness) * conf * (1 - 0.65 * overlap)`, and saves up to **5 temporally spaced (`>= 1.0s`) keyframe crops**.<br>4. **Kinematic Suspicion Telemetry & Scene Snapshots:** Computes track & episode behavior telemetry (`max_simultaneous_people`, `multi_person_duration_sec`, `close_proximity_duration_sec` ignoring `IoU > 0.40` self-overlap, `min_pair_dist_ratio`, `max_dwell_sec`, `FREQUENT_HAND_NEAR_HEAD`, `EXTENDED_DWELL_TIME`, `CRITICAL_EXTENDED_DWELL`, `MULTI_PERSON_CROWDING`, `SHOULDER_SURFING_PROXIMITY`) and saves up to **4 evenly spaced full-frame scene snapshots** (`<= 768px` max side) per episode. |
| **Why It Exists** | Re-decoding empty segments wastes time; bent-over ATM customers fracture into dozens of duplicate IDs under short tracker buffers; and per-frame tracking telemetry supplies objective time/distance proof that single images lack (exact duration of bystander crowding or prolonged dwell). |
| **Benefit to Investigators** | Preserves unbroken track timelines per suspect, surfaces the sharpest unobstructed full-body & upper-body frames for visual verification, and measures quantifiable **shoulder-surfing proximity** and **dwell duration**. |

---

### Stage 3 (Tier-A): Visual Embedding Vectorization ([`clothing.py`](file:///c:/Data/hackathons/rajasthan-police-hackathon-26/project/src/atm_forensics/clothing.py))

| Aspect | Specification |
| :--- | :--- |
| **Models Used** | **`SigLIP 2`** (`C:\ATMCCTV\models\hf\siglip2-base-patch16-384`, GPU `FP16`, `768-d` normalized image & text vectors) |
| **Removed in v5** | `segformer_b2_clothes`, `segformer-b3-fashion`, `osnet_ain_x1_0_msmt17` (`OSNet`), `MiniBatchKMeans` CIELAB clustering, and 35-prompt `SigLIP 2` zero-shot attribute matrix scoring were **explicitly removed** to eliminate VRAM bloat, heuristic segmentation errors, and latency. |
| **What Happens** | Encodes each track's saved full-body and upper-zone crops into L2-normalized `768-d` embeddings (`siglip2_full` and `siglip2_upper`), initializes the skeleton track DNA dictionary, then invokes `release_torch_vram` so Tier-B has the full 8 GB GPU cleanly. |
| **Why It Exists** | Pure keyword databases fail when an investigator searches with paraphrased visual descriptions (e.g., `"olive striped polo"` vs `"green and white collared shirt"`). Dense visual-semantic embeddings capture open-ended appearance similarity at `< 50 ms` query latency. |
| **Benefit to Investigators** | Powers hybrid visual-text retrieval in Qdrant alongside exact structured metadata matching, without paying the latency/error cost of older semantic-segmentation parsers. |

---

### Stage 4 (Tier-B): Parallel `Qwen3-VL` Clothing/Accessories & Episode Suspicion Audit ([`vlm.py`](file:///c:/Data/hackathons/rajasthan-police-hackathon-26/project/src/atm_forensics/vlm.py))

| Aspect | Specification |
| :--- | :--- |
| **Models / Engine Used** | Local **`llama.cpp`** (`C:\ATMCCTV\tools\llama.cpp\llama-server.exe`) running **`Qwen3VL-4B-Instruct-Q4_K_M.gguf`** + `mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf` (optional `--vlm 8b` for `Qwen3VL-8B`), configured with `-np 2` parallel slots, `-c 8192`, `-ngl 99`, `-fa on`, `-ctk q8_0 -ctv q8_0`, `-b 2048 -ub 512`, `--cont-batching`, `--image-max-tokens 640`, `--reasoning off`, prompt prefix caching, and thread-local `httpx` clients. |
| **4A: Track Clothing & High-Recall Accessories Audit** | Processes up to **2 complementary keyframes** per track (`kf1` + last keyframe to cover both front and rear/side angles) across 2 parallel slots under strict JSON schema (`CLOTHING_JSON_SCHEMA`):<br>• **Clothing & Pattern:** `upper_type`, `upper_primary_color`, `upper_secondary_color`, `upper_pattern`, `sleeve_length`, `outer_layer_type/color`, `lower_type/color`, `footwear_type/color`, `indian_attire` (`kurta`, `nehru_jacket`, `saree`, `salwar_kameez`, `dupatta`, `gamchha`, `turban_pagri`, `shawl`, `lungi_dhoti`). *(Prompts force `'ir_monochrome'` on `NIR_GRAYSCALE` clips.)*<br>• **26 High-Recall Accessories:** `cap`, `helmet`, `hood_up`, `beanie`, `hat`, `face_mask`, `scarf_face_cover`, `eyeglasses`, `sunglasses`, `earphones_earbuds`, `headphones`, `necklace_chain`, `earrings`, `watch`, `bracelet_bangle_kada`, `ring`, bags (`backpack`, `sling_bag`, `handbag`, `shopping_bag`, `duffel_bag`, `wallet_purse`), `belt`, `tie`, `id_card_lanyard`, `gloves`.<br>• **11 Carried Objects:** `cash_notes`, `atm_card`, `smartphone`, `keys`, `receipt_paper`, `tools_screwdriver`, `weapon_sharp`, `weapon_firearm`, `helmet_carried`, `footwear_held`, `bag_or_package`.<br>• **Investigative Cues:** `face_concealment`, `identifying_details` (beard, mustache, hairline, cheek/arm tattoos), `visible_text_or_logo`, and `bolo_summary`. |
| **4B: Multi-Frame Episode Suspicion & Transaction Audit** | Sends up to **4 chronological full-frame episode snapshots** + Layer-1/2 kinematic/tamper telemetry & track summaries across 2 parallel slots under strict JSON schema (`SUSPICION_AUDIT_JSON_SCHEMA`) returning: `is_suspicious`, `suspicion_score` (`0–100`), `risk_level`, `suspicion_categories` (`face_concealment`, `shoulder_surfing`, `coercion_or_crowding`, `card_skimming_or_tampering`, `camera_obstruction`, `abnormal_dwell_or_loitering`, `multi_card_or_mule_cashout`, `weapon_or_aggression`, `atm_vandalism_or_prying`, `none`), `transaction_behavior` (`normal_withdrawal`, `failed_or_abandoned`, `multiple_attempts`, `non_transaction_loitering`, `tampering_or_maintenance`, `unclear`), and concise English `reasoning`. |
| **Why It Exists** | Small specialized classifiers fail on subtle investigative cues (logos like `"BALENCIAGA PARIS"`, wrist threads/bracelets, tattoos, cheek markings, neck chains, held cash/cards) and lack contextual scene judgment (distinguishing an innocent metal door handle from a screwdriver, or distinguishing 3 crowded suspects peeking at a PIN from a routine withdrawal). |
| **Benefit to Investigators** | Delivers natural-language forensic descriptions + structured filters at high recall while parallelizing VLM decoding across `-np 2` slots. |

---

### Stage 5: Corroborated Risk Fusion, Hybrid DB, Search & Dashboards ([`storage.py`](file:///c:/Data/hackathons/rajasthan-police-hackathon-26/project/src/atm_forensics/storage.py), [`cli.py`](file:///c:/Data/hackathons/rajasthan-police-hackathon-26/project/src/atm_forensics/cli.py))

| Aspect | Specification |
| :--- | :--- |
| **Storage Stack** | **SQLite** (WAL mode + FTS5 full-text index `tracks_fts`) + **Qdrant Local** (`atm_person_tracks` multi-vector cosine index) |
| **Risk Fusion (`fuse_episode_suspicion`)** | Combines deterministic telemetry + tamper detections + single-crop VLM cues + full-scene VLM audit:<br>• **Camera Tamper:** escalates immediately (`85`, `critical`).<br>• **Sustained Bystander Proximity (`>= 7.0s` or VLM-confirmed):** escalates to `74+` (`high`/`critical`); brief `< 7s` doorway crossings without VLM corroboration stay capped at `low (28)` to prevent false alarms.<br>• **Uncorroborated Single-Crop Weapon/Tool Cues:** capped at `low` review notes (`28–32`) unless corroborated by the full-scene Episode Audit (`76–90`).<br>• **Extended Dwell:** scores `medium (35–46)` if routine withdrawal, or `high/critical (65+)` if paired with anomalous/crowding behavior. |
| **Hybrid Search (`search_clothing`)** | Combines weighted Qdrant `SigLIP 2` cosine similarity (`0.30`), BOLO CIELAB soft color distance (`0.26`), garment match (`0.18`), accessory/carried-object match (`0.16`), and keyword match across `summary_text`, `visible_text`, `identifying_details`, `face_concealment`, and tags (`0.16`), plus optional `--suspicious-only` filter. |
| **Outputs** | • Rich CLI commands: `extract-episodes`, `index`, `search`, `list-suspicious`, `list-episodes`, `list-tracks`.<br>• Self-contained visual HTML dashboards with color-coded `CRITICAL`/`HIGH`/`MEDIUM` Suspicion Alert panels, 4-frame scene strips, clothing/accessory/carried-item badges, and keyframe thumbnails. |

---

## 3. Honest Feature Inventory: What IS Implemented vs. What Is NOT Done Yet

### Currently Implemented & Verified (v5)
- Multi-format video validation (`.mp4`, `.avi`, `.mkv`, `.mov`, `.wmv`, `.flv`, `.mpg`), SHA-256 chain-of-custody hashing, `.dav` (`DHAV`) rejection with conversion commands, `100/1` VFR header handling via `frame.pts * time_base`.
- Automatic `RGB_VISIBLE` vs `NIR_GRAYSCALE` detection (guarding color guesses on monochrome clips).
- Burned-in DVR timestamp OCR (`RapidOCR` sample stored in SQLite `videos.burned_in_clock_sample`).
- Pass-1 batched `YOLO26l-Pose` (`FP16`) + ZNCC wall-poster filtering + CPU camera tamper detection.
- Pass-2 coarse-seeked tracking (`BoT-SORT` + `YOLO26l-Pose`), Top-5 sharpest keyframe crops, 4 full-scene snapshots per episode, and pose/proximity/dwell kinematics.
- High-recall `Qwen3-VL` (`-np 2` parallel) clothing, Indian attire, footwear, 26 accessory classes, 11 carried object classes, logos/text, `face_concealment` flags, and visual identifying cues (`beard`, `tattoo`, etc.).
- Multi-frame `Qwen3-VL` + kinematic/tamper **Suspicious Behaviour & Transaction Audit** (`list-suspicious` CLI + HTML alert cards).
- Hybrid **SQLite WAL/FTS5 + Qdrant Local (`SigLIP 2`)** natural-language search (`search`) and self-contained HTML reports.

### NOT Implemented Yet (Out of Scope / Future Additions)
- **Face Extraction, Face Quality Scoring & Cross-ATM Face Recognition: NOT DONE.**
  - Although pre-installed ONNX weights exist under `C:\ATMCCTV\models\uniface\` (`scrfd_10g.onnx`, `adaface_ir_101.onnx`, `arcface_resnet.onnx`, `ediffiqa_l.onnx`, `headpose_resnet50.onnx`, `fairface.onnx`, `gfpgan_1.4.onnx`), the current v5 pipeline **does not** run dedicated face detection, aligned face crop extraction, face pose/blur scoring (`eDifFIQA`/`HeadPose`), face restoration (`GFPGAN`), or vector face-to-face suspect matching across cameras (`AdaFace`/`ArcFace`).
  - Face information in v5 is currently **descriptive only**: `Qwen3-VL` flags `face_concealment` (`helmet`, `mask`, `cloth_wrap`, `hood_cover`, `cap_only`) and text `identifying_details` (e.g., `"beard, mustache, tattoo on left cheek"`), alongside whole-body / upper-body crops.
- **Bank Statement / ATM Journal Transaction Window Linking: NOT DONE.**
  - There is currently no CLI/API accepting a bank transaction CSV/timestamp (`± window`) to automatically pinpoint the specific cardholder track using calibrated DVR clock offset (only raw `burned_in_clock_sample` OCR extraction exists today).
- **Dedicated Skimmer Hardware / Fascia Overlay Diffing: NOT DONE AS A SEPARATE MODEL.**
  - Card-skimmer / fake keypad detection is evaluated visually by `Qwen3-VL` during the 4-frame episode audit (`card_skimming_or_tampering`) rather than a pixel-template reference comparator against a clean fascia image.
- **Nighttime IR (`NIR_GRAYSCALE`) Dataset Benchmarking: NOT YET TESTED END-TO-END.**
  - The spectral mode classifier and `'ir_monochrome'` prompt guards are implemented in `ingest.py`, `clothing.py`, and `vlm.py`, but v5 has been benchmarked on 4 daytime/indoor RGB videos (`RJBA`, `Indus`, `D6`, `T1BY`); night-vision IR clips in `PS04_demo_data` have not yet been run through v5.
- **Cross-Camera Appearance Re-ID Without Clothing (`OSNet`) & Full Web/RBAC Server: NOT INCLUDED.**
  - `OSNet` was removed to optimize speed/VRAM; there is no multi-user RBAC web portal, Tauri desktop UI, or immutable multi-user investigator audit-trail database yet (reports are static HTML + Rich CLI).

---

## 4. Current v5 File Inventory & Verified Benchmark Summary

### Active Pipeline Source & Config Files
- [`pyproject.toml`](file:///c:/Data/hackathons/rajasthan-police-hackathon-26/project/pyproject.toml) — `uv` environment & dependencies (`CUDA` PyTorch, `ultralytics`, `trackers`, `transformers`, `qdrant-client`, `av`, `rapidocr-onnxruntime`, `httpx`, `typer`, `rich`)
- [`src/atm_forensics/config.py`](file:///c:/Data/hackathons/rajasthan-police-hackathon-26/project/src/atm_forensics/config.py) — Thresholds (`PipelineConfig`), BOLO CIELAB palette, color/garment/accessory query aliases
- [`src/atm_forensics/ingest.py`](file:///c:/Data/hackathons/rajasthan-police-hackathon-26/project/src/atm_forensics/ingest.py) — SHA-256, `DHAV` guard, `ffprobe`, spectral mode, `RapidOCR` clock
- [`src/atm_forensics/episodes.py`](file:///c:/Data/hackathons/rajasthan-police-hackathon-26/project/src/atm_forensics/episodes.py) — Pass-1 batched `YOLO26l-Pose` (`FP16`), ZNCC poster filter, tamper check
- [`src/atm_forensics/tracking.py`](file:///c:/Data/hackathons/rajasthan-police-hackathon-26/project/src/atm_forensics/tracking.py) — Coarse seek, `BoT-SORT`, `YOLO26l-Pose` keypoints, kinematics, snapshots & keyframes
- [`src/atm_forensics/clothing.py`](file:///c:/Data/hackathons/rajasthan-police-hackathon-26/project/src/atm_forensics/clothing.py) — `SigLIP 2` (`768-d`) embedding encoder & VLM DNA fusion
- [`src/atm_forensics/vlm.py`](file:///c:/Data/hackathons/rajasthan-police-hackathon-26/project/src/atm_forensics/vlm.py) — Parallel `llama-server.exe` (`Qwen3-VL-4B`/`8B`, `-np 2`) clothing + suspicion audits
- [`src/atm_forensics/storage.py`](file:///c:/Data/hackathons/rajasthan-police-hackathon-26/project/src/atm_forensics/storage.py) — Risk score fusion, SQLite WAL/FTS5 + Qdrant Local, hybrid search & HTML dashboard generator
- [`src/atm_forensics/cli.py`](file:///c:/Data/hackathons/rajasthan-police-hackathon-26/project/src/atm_forensics/cli.py) — CLI (`extract-episodes`, `index`, `search`, `list-suspicious`, `list-episodes`, `list-tracks`)

### Measured v5 Benchmark (`4` Diverse Videos, ~61 min footage, `Qwen3-VL-4B`, `-np 2`)
- **Total Pipeline Runtime:** **`505.09s`** (~8.4 min end-to-end for 61 min of video, including 30 multi-frame Suspicion Audits)
- **Pass-1 Speedup:** `42.5x RT` (`RJBA` AVI), `66.07x RT` (`Indus` HEVC), `54.9x RT` (`D6` 1080p HEVC), `48.74x RT` (`T1BY` MPEG-4) — **`72.51s` total**
- **Indexed Outputs:** `57` tracks + `30` audited episodes -> `4` calibrated alerts (`1` `CRITICAL 95`, `2` `HIGH 74`, `1` `MEDIUM 46`; `0` false `HIGH`/`CRITICAL` alerts)
- **Generated v5 Dashboards:** [`v5_calibrated_indexed.html`](file:///c:/Data/hackathons/rajasthan-police-hackathon-26/project/reports/v5_calibrated_indexed.html) | [`v5_suspicious_alerts.html`](file:///c:/Data/hackathons/rajasthan-police-hackathon-26/project/reports/v5_suspicious_alerts.html) | [`v5_search_watch.html`](file:///c:/Data/hackathons/rajasthan-police-hackathon-26/project/reports/v5_search_watch.html) | [`v5_search_backpack.html`](file:///c:/Data/hackathons/rajasthan-police-hackathon-26/project/reports/v5_search_backpack.html) | [`v5_search_yellow.html`](file:///c:/Data/hackathons/rajasthan-police-hackathon-26/project/reports/v5_search_yellow.html) | [`v5_search_necklace.html`](file:///c:/Data/hackathons/rajasthan-police-hackathon-26/project/reports/v5_search_necklace.html) | [`v5_search_helmet.html`](file:///c:/Data/hackathons/rajasthan-police-hackathon-26/project/reports/v5_search_helmet.html)
