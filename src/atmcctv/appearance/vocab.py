"""Prompts, JSON schemas and query vocabularies for Qwen3-VL person profiling and episode audits.

Adapted from the teammate v5 pipeline (high-recall clothing, 26 accessories, 11 carried objects, Indian attire,
episode suspicion audit).
"""

from __future__ import annotations

ACCESSORIES = [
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
]
CARRIED = [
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
]
INDIAN_ATTIRE = [
    "kurta",
    "nehru_jacket",
    "saree",
    "salwar_kameez",
    "dupatta",
    "gamchha",
    "turban_pagri",
    "shawl",
    "lungi_dhoti",
]
CONCEALMENT = ["none", "cap_only", "mask", "helmet", "cloth_wrap", "hood_cover", "sunglasses_combo"]
COLORS = [
    "black",
    "white",
    "gray",
    "navy_blue",
    "light_blue",
    "blue",
    "red",
    "maroon",
    "green",
    "olive",
    "yellow",
    "orange",
    "brown",
    "beige",
    "pink",
    "purple",
    "multicolor",
    "unknown",
]

CLOTHING_SYSTEM = (
    "You are an expert forensic CCTV analyst for Indian Police investigations. You describe one person from ATM "
    "security camera crops so investigators can search for them later. Be accurate: every item you list must be "
    "clearly visible in the images. A wrong item sends police after the wrong person, so when you are not sure "
    "an item is there, leave it out. Typical mistakes to avoid: bare or blurred hands are NOT gloves; normal eyes "
    "or eyebrows are NOT sunglasses (sunglasses are dark lenses covering the eyes); a beard or shadow is NOT a "
    "face mask; door handles or paper are NOT weapons or tools; ATM wall posters are NOT shirt text. Do not miss "
    "large items such as backpacks, bags, helmets, caps and jackets. Respond strictly in clear English."
)

SUSPICION_SYSTEM = (
    "You are a forensic ATM security & financial fraud analyst. Review chronological full-frame CCTV snapshots "
    "and kinematic telemetry for one active episode. Distinguish routine solo ATM withdrawals (normal, score 0-24) "
    "from suspicious fraud or security incidents: helmet/mask/cloth face concealment, shoulder surfing / PIN "
    "peeking, multiple occupants crowding/coercion, skimming or foreign device attachment on card slot/keypad, "
    "camera tampering, prolonged loitering/casing, multi-card mule cash-outs, physical aggression, weapons, or ATM "
    "vandalism. Do not invent unseen events; base risk strictly on visual cues plus telemetry and write reasoning "
    "strictly in English."
)

_NS = {"type": ["string", "null"]}

CLOTHING_SCHEMA = {
    "name": "forensic_clothing_accessories_audit",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "bolo_summary": {"type": "string", "maxLength": 300},
            "upper_type": {"type": "string"},
            "upper_primary_color": {"type": "string"},
            "upper_secondary_color": _NS,
            "upper_pattern": {"type": "string", "enum": ["solid", "striped", "checkered", "printed", "graphic_logo"]},
            "sleeve_length": {"type": "string", "enum": ["short", "long", "sleeveless", "unknown"]},
            "outer_layer_type": _NS,
            "outer_layer_color": _NS,
            "lower_type": {"type": "string"},
            "lower_color": _NS,
            "footwear_type": _NS,
            "footwear_color": _NS,
            "accessories": {"type": "array", "maxItems": 10, "items": {"type": "string", "enum": ACCESSORIES}},
            "carried_objects": {"type": "array", "maxItems": 5, "items": {"type": "string", "enum": CARRIED}},
            "indian_attire": {"type": "array", "maxItems": 2, "items": {"type": "string", "enum": INDIAN_ATTIRE}},
            "face_concealment": {"type": "string", "enum": CONCEALMENT},
            "gender_presentation": {"type": "string", "enum": ["male", "female", "unclear"]},
            "age_group": {"type": "string", "enum": ["child", "young_adult", "adult", "elderly", "unclear"]},
            "identifying_details": {"type": ["string", "null"], "maxLength": 80},
            "visible_text_or_logo": {"type": ["string", "null"], "maxLength": 60},
        },
        "required": [
            "bolo_summary",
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
            "gender_presentation",
            "age_group",
            "identifying_details",
            "visible_text_or_logo",
        ],
        "additionalProperties": False,
    },
}

SUSPICION_CATEGORIES = [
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
]
TX_BEHAVIOUR = [
    "normal_withdrawal",
    "failed_or_abandoned",
    "multiple_attempts",
    "non_transaction_loitering",
    "tampering_or_maintenance",
    "unclear",
]

SUSPICION_SCHEMA = {
    "name": "atm_episode_suspicion_audit",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "is_suspicious": {"type": "boolean"},
            "suspicion_score": {"type": "integer", "minimum": 0, "maximum": 100},
            "risk_level": {"type": "string", "enum": ["normal", "low", "medium", "high", "critical"]},
            "suspicion_categories": {
                "type": "array",
                "maxItems": 4,
                "items": {"type": "string", "enum": SUSPICION_CATEGORIES},
            },
            "transaction_behavior": {"type": "string", "enum": TX_BEHAVIOUR},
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

# Police BOLO palette in CIELAB, chroma scaled to compressed indoor CCTV saturation (~55 % of studio sRGB)
PALETTE_LAB: dict[str, tuple[float, float, float]] = {
    "black": (12.0, 0.0, 0.0),
    "white": (82.0, 0.0, 0.0),
    "gray": (50.0, 0.5, -1.5),
    "navy_blue": (20.0, 2.0, -15.0),
    "light_blue": (66.0, -4.5, -13.0),
    "blue": (42.0, 2.0, -24.0),
    "red": (46.0, 36.0, 24.0),
    "maroon": (24.0, 22.0, 10.0),
    "green": (46.0, -24.0, 18.0),
    "olive": (42.0, -9.0, 16.0),
    "yellow": (76.0, -3.0, 32.0),
    "orange": (58.0, 26.0, 34.0),
    "brown": (34.0, 10.0, 16.0),
    "beige": (70.0, 3.0, 14.0),
    "pink": (70.0, 22.0, -2.0),
    "purple": (34.0, 20.0, -18.0),
}

COLOR_ALIASES: dict[str, list[str]] = {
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
    "khaki": ["beige", "brown", "olive"],
    "beige": ["beige", "brown", "white"],
    "cream": ["beige", "white"],
    "pink": ["pink"],
    "purple": ["purple"],
    "violet": ["purple"],
    "golden": ["yellow"],
    "saffron": ["orange"],
}

GARMENT_ALIASES: dict[str, list[str]] = {
    "tshirt": ["t-shirt", "polo_shirt", "tank_top"],
    "t-shirt": ["t-shirt", "polo_shirt", "tank_top"],
    "t shirt": ["t-shirt", "polo_shirt"],
    "tee": ["t-shirt", "polo_shirt"],
    "polo": ["polo_shirt", "t-shirt", "shirt"],
    "shirt": ["shirt", "polo_shirt", "t-shirt", "formal_shirt", "button-up_shirt"],
    "kurta": ["kurta", "shirt"],
    "jacket": ["jacket", "coat", "blazer", "windbreaker", "denim_jacket"],
    "blazer": ["blazer", "jacket", "suit"],
    "hoodie": ["hoodie", "sweatshirt", "jacket"],
    "sweater": ["sweater", "cardigan", "sweatshirt"],
    "sweatshirt": ["sweatshirt", "hoodie", "sweater"],
    "coat": ["coat", "jacket"],
    "jeans": ["jeans", "pants", "trousers"],
    "pants": ["pants", "trousers", "jeans"],
    "trousers": ["trousers", "pants", "jeans"],
    "shorts": ["shorts"],
    "skirt": ["skirt"],
    "dress": ["dress"],
    "saree": ["saree", "sari", "dress"],
    "sari": ["saree", "sari"],
    "lungi": ["lungi", "dhoti", "lungi_dhoti"],
    "shoes": ["shoes", "sneakers", "sandals", "formal_shoes"],
    "sneakers": ["sneakers", "shoes"],
    "sandals": ["sandals", "slippers", "chappal"],
    "slippers": ["slippers", "sandals", "chappal"],
    "uniform": ["uniform"],
    "vest": ["vest", "tank_top"],
}
UPPER_GARMENTS = {
    "t-shirt",
    "polo_shirt",
    "shirt",
    "kurta",
    "jacket",
    "hoodie",
    "sweater",
    "sweatshirt",
    "coat",
    "blazer",
    "vest",
    "uniform",
    "tank_top",
}
LOWER_GARMENTS = {"jeans", "pants", "trousers", "shorts", "skirt", "lungi", "dhoti"}
FOOTWEAR = {"shoes", "sneakers", "sandals", "slippers", "chappal", "formal_shoes"}

ACCESSORY_ALIASES: dict[str, list[str]] = {
    "backpack": ["backpack"],
    "bag": ["backpack", "sling_bag", "handbag", "shopping_bag", "duffel_bag", "bag_or_package"],
    "handbag": ["handbag", "sling_bag", "wallet_purse"],
    "purse": ["wallet_purse", "handbag"],
    "sling": ["sling_bag", "handbag"],
    "cap": ["cap"],
    "hat": ["hat", "cap", "beanie"],
    "beanie": ["beanie"],
    "helmet": ["helmet", "helmet_carried"],
    "mask": ["face_mask", "scarf_face_cover"],
    "glasses": ["eyeglasses", "sunglasses"],
    "spectacles": ["eyeglasses"],
    "specs": ["eyeglasses"],
    "eyeglasses": ["eyeglasses"],
    "sunglasses": ["sunglasses"],
    "goggles": ["sunglasses"],
    "scarf": ["scarf_face_cover", "dupatta", "gamchha", "shawl"],
    "dupatta": ["dupatta"],
    "gamchha": ["gamchha"],
    "shawl": ["shawl"],
    "turban": ["turban_pagri"],
    "pagri": ["turban_pagri"],
    "pagdi": ["turban_pagri"],
    "watch": ["watch"],
    "necklace": ["necklace_chain"],
    "chain": ["necklace_chain"],
    "bracelet": ["bracelet_bangle_kada"],
    "kada": ["bracelet_bangle_kada"],
    "bangle": ["bracelet_bangle_kada"],
    "ring": ["ring"],
    "earring": ["earrings"],
    "earrings": ["earrings"],
    "earbuds": ["earphones_earbuds"],
    "earphones": ["earphones_earbuds", "headphones"],
    "headphones": ["headphones", "earphones_earbuds"],
    "belt": ["belt"],
    "tie": ["tie"],
    "gloves": ["gloves"],
    "lanyard": ["id_card_lanyard"],
    "id card": ["id_card_lanyard"],
    "hood": ["hood_up"],
    "cash": ["cash_notes"],
    "money": ["cash_notes"],
    "notes": ["cash_notes"],
    "phone": ["smartphone"],
    "mobile": ["smartphone"],
    "smartphone": ["smartphone"],
    "card": ["atm_card"],
    "atm card": ["atm_card"],
    "wallet": ["wallet_purse"],
    "keys": ["keys"],
    "receipt": ["receipt_paper"],
    "tool": ["tools_screwdriver"],
    "screwdriver": ["tools_screwdriver"],
    "weapon": ["weapon_sharp", "weapon_firearm"],
    "knife": ["weapon_sharp"],
    "gun": ["weapon_firearm"],
    "pistol": ["weapon_firearm"],
    "package": ["bag_or_package"],
    "parcel": ["bag_or_package"],
    "saree": ["saree"],
    "kurta": ["kurta"],
    "salwar": ["salwar_kameez"],
    "nehru jacket": ["nehru_jacket"],
    "dhoti": ["lungi_dhoti"],
    "lungi": ["lungi_dhoti"],
}

FEATURE_ALIASES: dict[str, list[str]] = {
    "beard": ["beard"],
    "mustache": ["mustache", "moustache"],
    "moustache": ["mustache", "moustache"],
    "tattoo": ["tattoo"],
    "bald": ["bald"],
    "long hair": ["long hair"],
    "scar": ["scar"],
}
GENDER_WORDS = {
    "man": "male",
    "men": "male",
    "male": "male",
    "boy": "male",
    "gentleman": "male",
    "woman": "female",
    "women": "female",
    "female": "female",
    "girl": "female",
    "lady": "female",
}
CONCEAL_WORDS = {
    "masked": "mask",
    "covered face": "cloth_wrap",
    "face covered": "cloth_wrap",
    "concealed": "any",
    "hooded": "hood_cover",
    "helmeted": "helmet",
}
