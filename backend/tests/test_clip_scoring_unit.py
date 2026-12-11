"""Unit and regression tests for hierarchical scoring, linear probe blending, TTA, and calibration."""
import json
from pathlib import Path
import numpy as np
import pytest

from app.services.clip_classifier import (
    CANONICAL_CATEGORIES,
    DEFAULT_PER_CATEGORY_THRESHOLDS,
    LocalCLIPWasteClassifier,
    analyze_multicrop_disagreement,
    blend_category_probabilities,
    compute_hierarchical_category_probs,
    compute_linear_probe_probs,
    evaluate_category_decision,
    softmax_1d,
)


def test_softmax_temperature_scaling():
    logits = np.array([2.0, 1.0, 0.0], dtype=np.float32)
    p_cold = softmax_1d(logits, temperature=0.5)
    p_warm = softmax_1d(logits, temperature=2.0)
    assert np.isclose(np.sum(p_cold), 1.0)
    assert np.isclose(np.sum(p_warm), 1.0)
    assert p_cold[0] > p_warm[0]


def test_hierarchical_category_summing_beats_single_fine_argmax():
    classes = ["food_waste", "fruit_veg_peel", "ceramic_crockery"]
    tax = {
        "food_waste": {"top_level_category": "Organic"},
        "fruit_veg_peel": {"top_level_category": "Organic"},
        "ceramic_crockery": {"top_level_category": "Other"},
    }
    fine_probs = np.array([0.32, 0.28, 0.40], dtype=np.float32)
    cat_probs = compute_hierarchical_category_probs(fine_probs, classes, tax, CANONICAL_CATEGORIES)
    # Organic = 0.32 + 0.28 = 0.60 > Other = 0.40
    assert pytest.approx(cat_probs["Organic"], abs=1e-5) == 0.60
    assert pytest.approx(cat_probs["Other"], abs=1e-5) == 0.40


def test_linear_probe_and_blending_numpy_only():
    emb = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    coef = np.array([
        [3.0, 0.0, 0.0],
        [0.0, 3.0, 0.0],
    ], dtype=np.float32)
    intercept = np.array([0.0, 0.0], dtype=np.float32)
    lp = compute_linear_probe_probs(emb, coef, intercept, ["Organic", "Plastic"], temperature=1.0)
    assert lp["Organic"] > 0.90

    zs = {"Organic": 0.20, "Plastic": 0.80}
    blended = blend_category_probabilities(zs, lp, blend_weight=0.7)
    assert blended["Organic"] > blended["Plastic"]
    assert pytest.approx(sum(blended.values()), abs=1e-5) == 1.0


def test_evaluate_category_decision_safety_bias_and_low_confidence():
    # Hazardous with 0.30 should pass (threshold 0.28) even with tight margin
    cat_probs_haz = {"Hazardous": 0.30, "Plastic": 0.28, "Other": 0.42 - 0.15}
    # Normalize
    s = sum(cat_probs_haz.values())
    cat_probs_haz = {k: v / s for k, v in cat_probs_haz.items()}
    best_cat, _, _, is_ambig = evaluate_category_decision(
        cat_probs=cat_probs_haz,
        best_fine_class="battery_household",
        best_sim=0.22,
        min_cosine_sim=0.165,
        per_category_thresholds=DEFAULT_PER_CATEGORY_THRESHOLDS,
        default_threshold=0.38,
        margin_threshold=0.08,
    )
    assert best_cat == "Hazardous"
    assert is_ambig is False

    # Low-confidence Plastic below threshold should require confirmation
    cat_probs_low = {"Plastic": 0.25, "Paper": 0.24, "Glass": 0.20, "Other": 0.31}
    _, _, _, is_ambig_low = evaluate_category_decision(
        cat_probs=cat_probs_low,
        best_fine_class="plastic_bottle_pet",
        best_sim=0.14,
        min_cosine_sim=0.165,
        per_category_thresholds=DEFAULT_PER_CATEGORY_THRESHOLDS,
        default_threshold=0.38,
        margin_threshold=0.08,
    )
    assert is_ambig_low is True


def test_benchmark_regression_above_baseline():
    """CI-friendly regression guard: never drop below recorded baseline accuracy."""
    clf = LocalCLIPWasteClassifier()
    assert clf.is_available()

    # 1. Always verify canonical fixture images (>= 8/9)
    fixtures = Path(__file__).resolve().parent / "fixtures" / "images"
    expected_fixtures = [
        ("test_plastic_bottle.jpg", "Plastic"),
        ("test_paper_carton.jpg", "Paper"),
        ("test_glass_bottle.jpg", "Glass"),
        ("test_metal_can.jpg", "Metal"),
        ("test_steel_can.jpg", "Metal"),
        ("test_food_organic.jpg", "Organic"),
        ("test_ewaste_keyboard.jpg", "E-Waste"),
        ("test_hazardous_battery.jpg", "Hazardous"),
        ("test_other_ambiguous.jpg", "Other"),
    ]
    fix_ok = sum(1 for f, exp in expected_fixtures if clf.classify(fixtures / f, f)["waste_type"] == exp)
    assert fix_ok >= 8, f"Fixture accuracy regressed: {fix_ok}/9"

    # 2. If eval_data/test is present locally, assert answered accuracy >= 85% and coverage >= 70%
    eval_test_dir = Path(__file__).resolve().parent.parent / "eval" / "eval_data" / "test"
    if eval_test_dir.exists():
        ans_correct = 0
        ans_total = 0
        total = 0
        for cat_dir in eval_test_dir.iterdir():
            if not cat_dir.is_dir():
                continue
            for img in cat_dir.iterdir():
                if img.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                    total += 1
                    res = clf.classify(img, img.name)
                    if res.get("is_low_confidence") or res.get("decision_status") in ("ambiguous", "multiple_objects"):
                        continue
                    ans_total += 1
                    if res["waste_type"] == cat_dir.name:
                        ans_correct += 1
        if total > 0 and ans_total > 0:
            cov = ans_total / total
            acc = ans_correct / ans_total
            assert cov >= 0.70, f"Coverage {cov:.2%} fell below 70.0%"
            assert acc >= 0.85, f"Answered accuracy {acc:.2%} fell below 85.0%"


def test_multicrop_disagreement_detection():
    crop_results = [
        ("Plastic", "plastic_bottle_pet", {"display_name": "PET Plastic Bottle"}, 0.85, 0.25),
        ("E-Waste", "phone", {"display_name": "Smartphone"}, 0.78, 0.24),
        ("Plastic", "plastic_bottle_pet", {"display_name": "PET Plastic Bottle"}, 0.62, 0.21),
        ("Other", "mixed_unidentifiable", {"display_name": "Unclear"}, 0.50, 0.15),
    ]
    is_multi, names, _, cats = analyze_multicrop_disagreement(crop_results)
    assert is_multi is True
    assert "PET Plastic Bottle" in names
    assert "Smartphone" in names
    assert len(cats) == 2
    assert {c["waste_type"] for c in cats} == {"Plastic", "E-Waste"}


def test_leakage_assertion_blocks_real_world_test():
    from ml.train_linear_probe import assert_no_real_world_leakage

    for name in ("dev_fixtures_test", "real_photos_test"):
        protected_dir = Path(__file__).resolve().parent.parent / "eval" / "eval_data" / name
        if protected_dir.exists():
            with pytest.raises(AssertionError, match="leakage"):
                assert_no_real_world_leakage([protected_dir])


def test_hazard_alert_gating_confident_battery_vs_uncertain_bicycle():
    from app.services.recycling_guidance import get_recycling_guidance

    clf = LocalCLIPWasteClassifier()
    fixtures = Path(__file__).resolve().parent / "fixtures" / "images"

    # 1. Confident battery -> red hazard alert MUST be shown, never labeled "Other"
    batt = clf.classify(fixtures / "test_hazardous_battery.jpg", "batt.jpg")
    assert batt["waste_type"] == "Hazardous"
    assert batt["hazard_warning"] is not None
    assert batt["hazard_warning"]["triggered"] is True
    assert batt["hazard_warning"].get("label") in ("Hazardous", "E-Waste")

    # 2. Bicycle / uncertain photo -> NEVER trigger red hazard alert
    bicycle_path = Path(__file__).resolve().parent.parent / "eval" / "custom_photos" / "Other" / "bulky_bicycle.jpg"
    if bicycle_path.exists():
        bike_res = clf.classify(bicycle_path, "bulky_bicycle.jpg")
        hw = bike_res.get("hazard_warning")
        assert hw is None or hw.get("triggered") is False, f"Uncertain/bicycle should NEVER show red hazard alert: {hw}"

    # 3. Uncertain decision with moderate hazard in top-3 -> mild note only, no red alert
    best_meta = clf.taxonomy_by_fine["rubber"]
    fake_top3 = [
        {"fine_class": "rubber", "confidence": 0.24},
        {"fine_class": "battery_lithium", "confidence": 0.19},
        {"fine_class": "aerosol_can", "confidence": 0.16},
    ]
    mild = clf._build_hazard_warning(
        best_meta, fake_top3, best_cat="Other", best_prob=0.24, is_ambiguous=True
    )
    assert mild is not None
    assert mild["triggered"] is False
    assert "battery or charger" in (mild.get("mild_note") or "").lower()

    # 4. Bulky / Non-household-waste classes exist in taxonomy.json and resolve guidance
    for fc in ("bulky_bicycle", "bulky_furniture", "bulky_mattress", "bulky_large_appliance", "bulky_tyre", "bulky_sports_equipment", "bulky_toys"):
        assert fc in clf.taxonomy_by_fine
        assert clf.taxonomy_by_fine[fc]["top_level_category"] == "Other"
        g = get_recycling_guidance("Other", is_low_confidence=False, fine_class=fc)
        assert "bulky" in (g.get("india_bin") or "").lower()
        assert "kerbside" in " ".join(g.get("precautions") or []).lower() or "bin" in " ".join(g.get("precautions") or []).lower()
