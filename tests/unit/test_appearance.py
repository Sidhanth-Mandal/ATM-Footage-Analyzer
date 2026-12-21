"""Unit tests for appearance profiling, hybrid search parsing/scoring, and episode telemetry/fusion."""

import numpy as np

from atmcctv.appearance import episodes as E
from atmcctv.appearance import profile as P
from atmcctv.appearance import search as S
from atmcctv.core.types import PersonTrack, TrackSample

W, H = 1280, 720


def _track(tid: int, t0: float, t1: float, box, kpts=None, fps: float = 2.0) -> PersonTrack:
    samples = []
    n = max(1, int(round((t1 - t0) * fps)) + 1)
    for i in range(n):
        k = np.zeros((17, 3), np.float32) if kpts is None else kpts.copy()
        b = np.asarray(box, np.float32)
        samples.append(TrackSample(t0 + i / fps, b, k, 0.9, bool(b[1] <= 2)))
    return PersonTrack(tid, "person", samples)


# ------------------------------------------------------------------ profile


def test_profile_garment_and_color():
    assert P.garment("dark blue jeans") == "jeans"
    assert P.garment("light blue t_shirt") == "t-shirt"
    assert P.garment("black") is None
    assert P.garment("not_visible") is None

    assert P.color("dark blue") == "navy_blue"
    assert P.color("sky blue") == "light_blue"
    assert P.color("dark brown") == "brown"
    assert P.color("grey") == "gray"
    assert P.color("unknown") is None


def test_profile_items_from_text_negation():
    pos = P.items_from_text("A male wearing a black backpack and holding a phone, no headwear or eyewear.")
    assert "backpack" in pos["accessories"]
    assert "smartphone" in pos["carried_objects"]
    assert not (pos["accessories"] & {"cap", "hat", "sunglasses", "eyeglasses"})

    sun = P.items_from_text("Woman wearing sunglasses and carrying a shopping bag.")
    assert "sunglasses" in sun["accessories"]
    assert "eyeglasses" not in sun["accessories"]
    assert "shopping_bag" in sun["accessories"]


def test_profile_normalise_rgb_and_ir():
    raw = {
        "bolo_summary": "A male adult in a dark blue polo shirt and black jeans with a backpack.",
        "upper_type": "polo shirt",
        "upper_primary_color": "dark blue",
        "upper_secondary_color": "navy",  # same canonical colour -> collapsed to None
        "upper_pattern": "solid",
        "sleeve_length": "short",
        "outer_layer_type": "polo shirt",  # same as upper -> cleared
        "outer_layer_color": "blue",
        "lower_type": "dark jeans",
        "lower_color": "charcoal",
        "footwear_type": "sneakers",
        "footwear_color": "white",
        "accessories": ["backpack"],
        "carried_objects": ["bag_or_package", "smartphone"],
        "indian_attire": [],
        "face_concealment": "helmet",
        "gender_presentation": "male",
        "age_group": "adult",
        "identifying_details": "short beard",
        "visible_text_or_logo": None,
    }
    a = P.normalise(raw, "RGB_VISIBLE")
    assert a["upper_type"] == "polo_shirt"
    assert a["upper_color"] == "navy_blue"
    assert a["upper_secondary_color"] is None
    assert a["outer_type"] is None and a["outer_color"] is None
    assert a["lower_type"] == "jeans" and a["lower_color"] == "black"
    assert "backpack" in a["accessories"]
    assert "bag_or_package" not in a["carried_objects"]
    assert "smartphone" in a["carried_objects"]
    assert "FACE_CONCEALMENT_HELMET" in P.flags_of(a)
    assert "polo shirt" in P.search_text(a)

    ir = P.normalise(raw, "NIR_GRAYSCALE")
    assert ir["upper_color"] == "ir_monochrome"
    assert ir["lower_color"] == "ir_monochrome"
    assert ir["footwear_color"] == "ir_monochrome"


def test_spectral_mode():
    gray = np.full((90, 160, 3), 120, dtype=np.uint8)
    assert P.spectral_mode([gray]) == "NIR_GRAYSCALE"
    color = np.zeros((90, 160, 3), dtype=np.uint8)
    color[:, :, 2] = 220
    assert P.spectral_mode([color]) == "RGB_VISIBLE"


# ------------------------------------------------------------------ search


def test_search_parse_binds_colours_and_traits():
    q = S.parse("woman in red saree with a backpack")
    assert q.gender == "female"
    assert q.colour_constraints == [(["red", "maroon"], "upper")]
    assert any(w == "saree" for w, _ in q.garments)
    assert any(w == "backpack" for w, _ in q.items)

    q2 = S.parse("white t-shirt blue jeans")
    assert q2.colour_constraints == [(["white"], "upper"), (["blue", "navy_blue", "light_blue"], "lower")]
    assert [w for w, _ in q2.garments] == ["t-shirt", "jeans"]

    q3 = S.parse("elderly masked man with beard")
    assert q3.age == "elderly"
    assert q3.gender == "male"
    assert q3.concealment is True
    assert "beard" in q3.features


def test_search_structured_scoring_and_combine():
    attrs = {
        "upper_type": "t-shirt",
        "upper_color": "white",
        "upper_secondary_color": "red",
        "outer_type": None,
        "outer_color": None,
        "lower_type": "jeans",
        "lower_color": "navy_blue",
        "footwear_type": "shoes",
        "footwear_color": "black",
        "accessories": ["backpack", "eyeglasses"],
        "carried_objects": ["smartphone"],
        "indian_attire": [],
        "face_concealment": "none",
        "gender": "male",
        "age_group": "adult",
        "identifying_details": "beard",
        "summary": "A male adult with a beard wearing a white t-shirt and navy blue jeans with a backpack.",
    }
    q = S.parse("white t-shirt blue jeans backpack man with beard")
    res = S.structured(q, attrs)
    parts = res["parts"]
    assert parts["colour"] == 1.0
    assert parts["garment"] == 1.0
    assert parts["items"] == 1.0
    assert parts["person"] == 1.0
    assert "white upper" in res["why"]
    assert "blue lower" in res["why"]
    assert "backpack" in res["why"]
    assert "beard" in res["why"]

    score = S.combine({**parts, "visual": S.visual_norm(0.18), "keyword": 1.0})
    assert 0.9 <= score <= 1.0

    # IR monochrome never matches colour queries
    assert S.colour_sim(["blue"], "ir_monochrome") == 0.0
    assert S.colour_sim(["blue"], "navy_blue") > S.colour_sim(["blue"], "red")


# ------------------------------------------------------------------ episodes


def test_episodes_telemetry_proximity_and_kinematics(cfg):
    k_head = np.zeros((17, 3), np.float32)
    k_head[0] = [500, 200, 0.9]
    k_head[9] = [510, 210, 0.9]  # wrist near head
    # near machine (tall box >= 0.45 * H = 324 px) and 260s dwell -> CRITICAL_EXTENDED_DWELL + FREQUENT_HAND_NEAR_HEAD
    t1 = _track(1, 0, 260, [400, 100, 620, 620], k_head, fps=1.0)
    # second person close by for 10s (distance ~ 200 / 520 = 0.38 <= 1.15)
    t2 = _track(2, 10, 20, [600, 100, 820, 620], fps=1.0)
    # far passer-by (small box 100px < 0.5 * 520px) ignored for crowding
    t3 = _track(3, 0, 30, [50, 200, 100, 300], fps=1.0)

    tel = E.telemetry([t1, t2, t3], 0.0, 260.0, 1.0, cfg, W, H, rois={}, cam="fascia")
    assert "CRITICAL_EXTENDED_DWELL" in tel["kinematic_flags"]
    assert "FREQUENT_HAND_NEAR_HEAD" in tel["kinematic_flags"]
    assert "SHOULDER_SURFING_PROXIMITY" in tel["kinematic_flags"]
    assert tel["close_proximity_duration_s"] >= 10.0


def test_episodes_fuse_rules_and_cap():
    # Routine episode
    low = E.fuse(
        0,
        20,
        {"kinematic_flags": []},
        [],
        [],
        {
            "suspicion_score": 10,
            "suspicion_categories": ["none"],
            "transaction_behavior": "normal_withdrawal",
            "reasoning": "Routine.",
        },
    )
    assert low["risk_level"] == "normal" and not low["is_suspicious"]

    # Uncorroborated high VLM score is capped at 55 (medium)
    capped = E.fuse(
        0,
        20,
        {"kinematic_flags": []},
        [],
        [],
        {
            "suspicion_score": 88,
            "suspicion_categories": ["face_concealment"],
            "transaction_behavior": "unclear",
            "reasoning": "Dark face.",
        },
    )
    assert capped["risk_score"] == 55
    assert capped["risk_level"] == "medium"

    # Camera obstruction -> critical (>= 80)
    tamper = E.fuse(
        0,
        30,
        {"kinematic_flags": []},
        [],
        [{"reason": "lens_covered", "t_start": 5.0, "t_end": 12.0}],
        {"suspicion_score": 82, "suspicion_categories": ["camera_obstruction"], "reasoning": "Lens covered."},
    )
    assert tamper["risk_level"] == "critical"
    assert tamper["risk_score"] >= 85
    assert "camera_obstruction" in tamper["categories"]

    # Helmet + matching VLM category -> corroborated + bonus
    helmet = E.fuse(
        0,
        30,
        {"kinematic_flags": []},
        [{"track_no": 1, "attrs": {"face_concealment": "helmet"}}],
        [],
        {"suspicion_score": 70, "suspicion_categories": ["face_concealment"], "reasoning": "Helmet worn."},
    )
    assert helmet["risk_score"] == 78
    assert helmet["risk_level"] == "high"
    assert "face_concealment" in helmet["categories"]
