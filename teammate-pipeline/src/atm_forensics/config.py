"""Central configuration, paths, palettes, and vocabularies for ATM CCTV forensics."""
from pathlib import Path
from dataclasses import dataclass, field


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEMO_DATA_ROOT = PROJECT_ROOT / "PS04_demo_data"
RAW_VIDEOS_ROOT = DEMO_DATA_ROOT / "raw_videos"

# Pre-installed models directory
ATMCCTV_ROOT = Path(r"C:\ATMCCTV")
ATMCCTV_MODELS = ATMCCTV_ROOT / "models"
ATMCCTV_LLAMA_SERVER = ATMCCTV_ROOT / "tools" / "llama.cpp" / "llama-server.exe"

# Local downloaded / cached models directory (for additional models like RF-DETR, SegFormer-B3-Fashion, etc.)
LOCAL_MODELS_DIR = PROJECT_ROOT / "models"

# Output & database directories
DATA_DIR = PROJECT_ROOT / "data"
SQLITE_PATH = DATA_DIR / "forensics.db"
QDRANT_PATH = DATA_DIR / "qdrant"
CROPS_DIR = DATA_DIR / "crops"
REPORTS_DIR = PROJECT_ROOT / "reports"


@dataclass
class PipelineConfig:
    # Episode mining (Pass 1)
    pass1_sample_fps: float = 2.0          # Sample rate for Pass-1 episode detection
    motion_diff_thresh: float = 12.0       # Pixel diff threshold (0-255) for motion mask
    motion_area_ratio_thresh: float = 0.004 # Min fraction of pixels moving to trigger motion
    heartbeat_interval_sec: float = 4.0    # Also check detector periodically for stationary subjects
    episode_merge_gap_sec: float = 5.0     # Merge detections separated by <= gap
    episode_pad_sec: float = 3.0           # Pad episode start/end
    min_episode_hits: int = 2              # Require >= 2 person-detection hits to form an episode
    poster_motion_thresh: float = 2.8      # Min mean diff vs median bg inside person bbox
    poster_zncc_thresh: float = 0.77       # ZNCC above this against bg/first-frame + low shift = static poster
    person_conf_thresh: float = 0.42
    detector_backend: str = "yolo26_pose"  # "yolo26_pose" (boxes+17 keypoints FP16), "yolo26", or "rfdetr"
    batch_yolo_size: int = 8               # Micro-batch size for Pass-1 GPU trigger verification

    # Pass 2: Tracking, Pose Kinematics & Keyframes
    pass2_sample_fps: float = 2.5          # Sample rate inside active episodes
    pass2_seek_gap_sec: float = 8.0        # Coarse-seek across empty gaps > N sec instead of decoding dead video
    min_box_width: int = 28
    min_box_height: int = 56
    min_track_frames: int = 3              # Drop 1-2 frame ID-switch/reflection blips
    min_track_duration_sec: float = 1.2    # Drop < 1.2s transient detections
    top_k_keyframes: int = 5

    # Suspicious Behavior & Transaction Kinematics
    dwell_warn_sec: float = 150.0          # Prolonged single-track ATM dwell threshold
    dwell_critical_sec: float = 240.0
    shoulder_surf_dist_ratio: float = 1.15 # Pairwise center distance / median height for proximity flag
    crowding_min_sec: float = 3.0          # Min duration with >=2 close people to flag crowding/shoulder surfing

    # Tier-B VLM (Qwen3-VL via llama-server)
    vlm_parallel_slots: int = 2            # Concurrent llama-server -np slots (verified safe on 8GB RTX 4060)

    # Spectral detection (RGB vs Night IR)
    ir_sat_thresh: float = 14.0
    ir_chroma_diff_thresh: float = 10.0

    # Device
    device: str = "cuda"
    use_fp16: bool = True


# Standardized 14-color Police BOLO Palette calibrated to compressed indoor CCTV CIELAB (L*, a*, b*)
# Chroma (a*, b*) is scaled to realistic H.264/HEVC CCTV saturation (~55% of studio sRGB)
BOLO_COLOR_PALETTE_LAB: dict[str, tuple[float, float, float]] = {
    "black":      (12.0,  0.0,   0.0),
    "white":      (82.0,  0.0,   0.0),
    "gray":       (50.0,  0.5,  -1.5),
    "navy_blue":  (20.0,  2.0, -15.0),
    "light_blue": (66.0, -4.5, -13.0),
    "blue":       (42.0,  2.0, -24.0),
    "red":        (46.0, 36.0,  24.0),
    "maroon":     (24.0, 22.0,  10.0),
    "green":      (46.0,-24.0,  18.0),
    "olive":      (42.0, -9.0,  16.0),
    "yellow":     (76.0, -3.0,  32.0),
    "orange":     (58.0, 26.0,  34.0),
    "brown":      (34.0, 10.0,  16.0),
    "pink":       (70.0, 22.0,  -2.0),
    "purple":     (34.0, 20.0, -18.0),
}

# Color aliases for natural-language query parsing -> canonical palette names
COLOR_QUERY_ALIASES: dict[str, list[str]] = {
    "blue": ["blue", "navy_blue", "light_blue"],
    "dark blue": ["navy_blue", "blue"],
    "navy": ["navy_blue", "blue"],
    "navy blue": ["navy_blue", "blue"],
    "light blue": ["light_blue", "blue"],
    "sky blue": ["light_blue"],
    "black": ["black"],
    "white": ["white"],
    "gray": ["gray"],
    "grey": ["gray"],
    "red": ["red", "maroon"],
    "maroon": ["maroon", "red"],
    "burgundy": ["maroon"],
    "green": ["green", "olive"],
    "olive": ["olive", "green"],
    "yellow": ["yellow"],
    "orange": ["orange"],
    "brown": ["brown"],
    "khaki": ["brown", "olive"],
    "beige": ["brown", "white", "gray"],
    "pink": ["pink"],
    "purple": ["purple"],
    "violet": ["purple"],
}

# Garment aliases for query parsing -> canonical clothing types
GARMENT_QUERY_ALIASES: dict[str, list[str]] = {
    "tshirt": ["t-shirt", "top, t-shirt, sweatshirt", "polo_shirt", "tank_top", "upper_clothes"],
    "t-shirt": ["t-shirt", "top, t-shirt, sweatshirt", "polo_shirt", "tank_top", "upper_clothes"],
    "tee": ["t-shirt", "top, t-shirt, sweatshirt", "polo_shirt"],
    "polo": ["polo_shirt", "t-shirt", "shirt"],
    "shirt": ["shirt", "shirt, blouse", "polo_shirt", "t-shirt", "upper_clothes"],
    "kurta": ["kurta", "shirt", "upper_clothes"],
    "jacket": ["jacket", "coat", "cardigan"],
    "hoodie": ["hoodie", "jacket", "sweater", "top, t-shirt, sweatshirt"],
    "sweater": ["sweater", "cardigan"],
    "coat": ["coat", "jacket"],
    "jeans": ["pants", "jeans"],
    "pants": ["pants"],
    "trousers": ["pants"],
    "shorts": ["shorts"],
    "skirt": ["skirt"],
    "dress": ["dress"],
    "saree": ["saree", "dress"],
    "shoes": ["shoe", "sneakers", "sandals"],
    "sneakers": ["shoe", "sneakers"],
    "sandals": ["shoe", "sandals"],
}

ACCESSORY_QUERY_ALIASES: dict[str, list[str]] = {
    "backpack": ["backpack", "bag"],
    "bag": ["bag", "backpack", "sling_bag", "handbag", "shopping_bag", "duffel_bag", "bag_or_package"],
    "handbag": ["handbag", "sling_bag", "bag", "wallet_purse"],
    "sling": ["sling_bag", "handbag", "bag"],
    "cap": ["cap", "hat", "beanie"],
    "hat": ["hat", "cap", "beanie"],
    "helmet": ["helmet", "helmet_carried"],
    "mask": ["face_mask", "scarf_face_cover", "mask"],
    "glasses": ["eyeglasses", "sunglasses", "glasses"],
    "eyeglasses": ["eyeglasses", "glasses"],
    "sunglasses": ["sunglasses", "eyeglasses"],
    "scarf": ["scarf_face_cover", "scarf", "dupatta", "gamchha", "shawl"],
    "dupatta": ["dupatta", "scarf", "shawl"],
    "turban": ["turban_pagri", "turban", "pagri"],
    "pagri": ["turban_pagri", "pagri", "turban"],
    "watch": ["watch"],
    "necklace": ["necklace_chain", "necklace", "chain"],
    "chain": ["necklace_chain", "chain", "necklace"],
    "bracelet": ["bracelet_bangle_kada", "bracelet", "bangle", "kada"],
    "kada": ["bracelet_bangle_kada", "kada", "bracelet"],
    "bangle": ["bracelet_bangle_kada", "bangle"],
    "ring": ["ring"],
    "earring": ["earrings", "earring"],
    "earrings": ["earrings", "earring"],
    "earbuds": ["earphones_earbuds", "headphones", "earbuds", "earphones"],
    "earphones": ["earphones_earbuds", "headphones", "earphones"],
    "headphones": ["headphones", "earphones_earbuds"],
    "belt": ["belt"],
    "gloves": ["gloves"],
    "lanyard": ["id_card_lanyard", "lanyard", "badge_pin"],
    "hood": ["hood_up", "hood", "hoodie"],
    "cash": ["cash_notes", "cash"],
    "phone": ["smartphone", "phone"],
    "smartphone": ["smartphone", "phone"],
    "card": ["atm_card", "id_card_lanyard", "card"],
    "wallet": ["wallet_purse", "wallet"],
    "tool": ["tools_screwdriver", "tool", "screwdriver"],
    "weapon": ["weapon_sharp", "weapon_firearm", "weapon", "knife"],
    "knife": ["weapon_sharp", "knife"],
    "beard": ["beard"],
}
