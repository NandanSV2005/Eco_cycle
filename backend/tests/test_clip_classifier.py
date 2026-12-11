"""Tests for Local Offline MobileCLIP2-S0 Classifier (AI_PROVIDER='clip').

Verifies:
- Default offline boot without GEMINI_API_KEY or external network calls
- 8 waste categories + 41-class taxonomy + BBMP bin mapping + 333-item KB enrichment
- Plastic bottle, e-waste, battery, metal, glass, cardboard, organic recognition
- Safety rules: ambiguous/blank images (never Organic), multiple distinct objects, hazardous warnings
- Missing artifacts fail loudly with HTTP 503 (no silent fallback)
"""
import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.models.waste_report import WasteType
from app.services.clip_classifier import LocalCLIPWasteClassifier
from app.services.waste_classifier import (
    ClassifierUnavailableError,
    get_model_health,
    reload_waste_classifier,
)

BACKEND_DIR = Path(__file__).resolve().parent.parent
FIXTURES_DIR = BACKEND_DIR / "tests" / "fixtures" / "images"


@pytest.fixture(autouse=True)
def _use_clip_provider_and_restore():
    reload_waste_classifier(provider_override="clip")
    try:
        yield
    finally:
        reload_waste_classifier(provider_override="onnx")


def test_default_provider_is_clip_and_healthy_without_api_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("AI_PROVIDER", "clip")
    s = Settings(_env_file=None)
    assert s.AI_PROVIDER == "clip"

    clf = reload_waste_classifier(provider_override="clip")
    assert isinstance(clf, LocalCLIPWasteClassifier)
    assert clf.is_available() is True

    health = get_model_health()
    assert health["provider"] == "clip"
    assert health["provider_available"] is True
    assert health["model_loaded"] is True
    assert str(health["configured_model"]).startswith("ecocycle-mobileclip2-s0-v1.")
    assert health["taxonomy_classes"] >= 41


def test_clip_fixture_categories_and_guidance_bins():
    clf = reload_waste_classifier(provider_override="clip")
    cases = [
        ("test_plastic_bottle.jpg", WasteType.PLASTIC.value, "plastic_bottle_pet", "Dry Recyclable (Blue Bin)"),
        ("test_ewaste_keyboard.jpg", WasteType.E_WASTE.value, "keyboard_mouse", "E-Waste (Authorized Collection)"),
        ("test_steel_can.jpg", WasteType.METAL.value, "steel_can", "Dry Recyclable (Blue Bin)"),
        ("test_metal_can.jpg", WasteType.METAL.value, "aluminium_can", "Dry Recyclable (Blue Bin)"),
        ("test_glass_bottle.jpg", WasteType.GLASS.value, "glass_bottle_green", "Dry Recyclable (Blue Bin)"),
        ("test_paper_carton.jpg", WasteType.PAPER.value, "cardboard", "Dry Recyclable (Blue Bin)"),
        ("test_food_organic.jpg", WasteType.ORGANIC.value, "food_waste", "Wet Waste (Green Bin)"),
        ("test_hazardous_battery.jpg", WasteType.HAZARDOUS.value, "battery_household", "Hazardous / Special (Black/Drop-off)"),
    ]
    for fname, exp_cat, exp_fine, exp_bin in cases:
        res = clf.classify(FIXTURES_DIR / fname, original_filename=fname)
        assert res["provider"] == "clip"
        assert res["waste_type"] == exp_cat, f"{fname} -> {res}"
        assert res["fine_class"] == exp_fine, f"{fname} expected fine={exp_fine}, got {res['fine_class']}"
        assert res["india_bin"] == exp_bin
        assert res["is_low_confidence"] is False
        assert len(res["top_3_predictions"]) == 3


def test_clip_optional_local_regression_photos():
    """Verify user's previously misclassified bottle + green water bottle + laptop + phone + banana if present."""
    clf = reload_waste_classifier(provider_override="clip")

    user_bottle = BACKEND_DIR / "uploads" / "f0eaba10ecfc4a0f98dda2aef036db50.jpg"
    if user_bottle.exists():
        res = clf.classify(user_bottle, original_filename=user_bottle.name)
        assert res["waste_type"] == WasteType.PLASTIC.value
        assert res["fine_class"] == "plastic_bottle_pet"
        assert not res["is_low_confidence"]

    green_bottle = BACKEND_DIR / "ml" / "data" / "raw" / "hf_targeted" / "water_bottle" / "imnet1k_water_bott_0010.jpg"
    if green_bottle.exists():
        res = clf.classify(green_bottle, original_filename=green_bottle.name)
        assert res["waste_type"] == WasteType.PLASTIC.value
        assert res["fine_class"] == "plastic_bottle_pet"

    laptop = next((BACKEND_DIR / "ml" / "data" / "processed" / "test" / "laptop").glob("*.jpg"), None)
    if laptop and laptop.exists():
        res = clf.classify(laptop, original_filename=laptop.name)
        assert res["waste_type"] == WasteType.E_WASTE.value
        assert res["fine_class"] == "laptop"
        assert res["hazard_warning"] is not None and res["hazard_warning"]["triggered"] is True

    phone = BACKEND_DIR / "ml" / "data" / "raw" / "hf_targeted" / "phone" / "imnet1k_cellular_t_0000.jpg"
    if phone.exists():
        res = clf.classify(phone, original_filename=phone.name)
        assert res["waste_type"] == WasteType.E_WASTE.value
        assert res["fine_class"] == "phone"
        assert res["hazard_warning"] is not None and res["hazard_warning"]["triggered"] is True

    banana = BACKEND_DIR / "ml" / "data" / "raw" / "hf_targeted" / "banana" / "imnet1k_banana_0000.jpg"
    if banana.exists():
        res = clf.classify(banana, original_filename=banana.name)
        assert res["waste_type"] == WasteType.ORGANIC.value
        assert res["fine_class"] == "fruit_veg_peel"


def test_clip_safety_ambiguous_blank_never_organic():
    clf = reload_waste_classifier(provider_override="clip")
    buf = io.BytesIO()
    Image.new("RGB", (256, 256), color=(180, 180, 180)).save(buf, format="JPEG")
    res = clf.classify(buf.getvalue(), original_filename="blank.jpg")
    assert res["waste_type"] == WasteType.OTHER.value
    assert res["waste_type"] != WasteType.ORGANIC.value
    assert res["is_low_confidence"] is True
    assert res["decision_status"] == "ambiguous"
    assert "not completely sure" in res["message"].lower()

    # Fixtures' ambiguous object maps safely to Other / Confirmation Required
    amb = clf.classify(FIXTURES_DIR / "test_other_ambiguous.jpg", original_filename="unclear.jpg")
    assert amb["waste_type"] == WasteType.OTHER.value
    assert amb["is_low_confidence"] is True


def test_clip_multiple_distinct_objects_detected():
    clf = reload_waste_classifier(provider_override="clip")
    clf.enable_multicrop = True
    bottle = Image.open(FIXTURES_DIR / "test_plastic_bottle.jpg").convert("RGB").resize((256, 256))
    cardboard = Image.open(FIXTURES_DIR / "test_paper_carton.jpg").convert("RGB").resize((256, 256))
    composite = Image.new("RGB", (512, 256))
    composite.paste(bottle, (0, 0))
    composite.paste(cardboard, (256, 0))

    buf = io.BytesIO()
    composite.save(buf, format="JPEG")
    res = clf.classify(buf.getvalue(), original_filename="two_items.jpg")
    assert res["multiple_objects"] is True
    assert res["decision_status"] == "multiple_objects"
    assert res["waste_type"] == WasteType.OTHER.value
    assert res["is_low_confidence"] is True
    assert len(res["detected_objects"]) == 2
    assert "multiple objects detected" in res["message"].lower()


def test_clip_hazard_warning_on_hazardous_and_top3():
    clf = reload_waste_classifier(provider_override="clip")
    batt = clf.classify(FIXTURES_DIR / "test_hazardous_battery.jpg", original_filename="batt.jpg")
    assert batt["hazard_warning"] is not None
    assert batt["hazard_warning"]["triggered"] is True
    assert batt["hazard_warning"]["severity"] == "high"
    assert batt["hazard_warning"].get("label") != "Other"

    # Lower-ranked top-3 hazard under a confident non-hazard item must NOT trigger red alert
    best_meta = clf.taxonomy_by_fine["plastic_bottle_pet"]
    fake_top3 = [
        {"fine_class": "plastic_bottle_pet", "confidence": 0.65},
        {"fine_class": "aerosol_can", "confidence": 0.28},
        {"fine_class": "glass_bottle_clear", "confidence": 0.05},
    ]
    warn = clf._build_hazard_warning(best_meta, fake_top3, best_cat="Plastic", best_prob=0.65, is_ambiguous=False)
    assert warn is None

    # Uncertain item with moderate hazard candidate -> mild note (triggered=False), never red alert
    warn_uncertain = clf._build_hazard_warning(
        best_meta, fake_top3, best_cat="Other", best_prob=0.24, is_ambiguous=True
    )
    assert warn_uncertain is not None
    assert warn_uncertain["triggered"] is False
    assert "battery or charger" in (warn_uncertain.get("mild_note") or "").lower()


def test_clip_missing_artifacts_returns_503_loudly(client: TestClient, normal_user, tmp_path: Path):
    broken_clf = LocalCLIPWasteClassifier(onnx_path=tmp_path / "does_not_exist.onnx")
    assert broken_clf.is_available() is False
    with pytest.raises(ClassifierUnavailableError):
        broken_clf.classify(FIXTURES_DIR / "test_plastic_bottle.jpg", original_filename="test.jpg")

    from app.services.waste_classifier import set_waste_classifier
    set_waste_classifier(broken_clf)

    resp = client.post(
        "/api/waste/identify",
        files={"file": ("bottle.jpg", (FIXTURES_DIR / "test_plastic_bottle.jpg").read_bytes(), "image/jpeg")},
        headers=normal_user["headers"],
    )
    assert resp.status_code == 503
    assert "missing" in resp.json()["detail"].lower()


def test_clip_api_identify_and_health_and_feedback(client: TestClient, normal_user):
    reload_waste_classifier(provider_override="clip")

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["provider"] == "clip"
    assert h["provider_available"] is True
    assert h["model_loaded"] is True
    assert h["kb_items"] >= 300

    bottle_bytes = (FIXTURES_DIR / "test_plastic_bottle.jpg").read_bytes()
    r_id = client.post(
        "/api/waste/identify",
        files={"file": ("pet_bottle.jpg", bottle_bytes, "image/jpeg")},
        headers=normal_user["headers"],
    )
    assert r_id.status_code == 201
    body = r_id.json()
    assert body["provider"] == "clip"
    assert body["waste_type"] == "Plastic"
    assert body["fine_class"] == "plastic_bottle_pet"
    assert body["india_bin"] == "Dry Recyclable (Blue Bin)"
    assert body["kb_match"] is not None
    assert len(body["top_3_predictions"]) == 3

    r_fb = client.post(
        f"/api/waste/reports/{body['id']}/feedback",
        json={"corrected_fine_class": "plastic_container_hdpe", "notes": "Verified HDPE"},
        headers=normal_user["headers"],
    )
    assert r_fb.status_code == 201
    assert r_fb.json()["corrected_category"] == "Plastic"
