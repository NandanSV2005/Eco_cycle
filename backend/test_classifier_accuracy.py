#!/usr/bin/env python3
"""Evaluate EcoCycle's active waste classifier across all canonical categories.

Runs every fixture image in `backend/tests/fixtures/images/` through the active
classifier (default: offline MobileCLIP2-S0 ONNX) and prints per-sample
predictions, confidence, top-3 candidates, and overall accuracy.
"""
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

from app.models.waste_report import WasteType
from app.services.waste_classifier import classify_waste, get_waste_classifier


EXPECTED_SAMPLES = [
    ("test_plastic_bottle.jpg", WasteType.PLASTIC.value),
    ("test_paper_carton.jpg", WasteType.PAPER.value),
    ("test_glass_bottle.jpg", WasteType.GLASS.value),
    ("test_metal_can.jpg", WasteType.METAL.value),
    ("test_steel_can.jpg", WasteType.METAL.value),
    ("test_food_organic.jpg", WasteType.ORGANIC.value),
    ("test_ewaste_keyboard.jpg", WasteType.E_WASTE.value),
    ("test_hazardous_battery.jpg", WasteType.HAZARDOUS.value),
    ("test_other_ambiguous.jpg", WasteType.OTHER.value),
]


def main() -> int:
    fixtures_dir = BACKEND_DIR / "tests" / "fixtures" / "images"
    clf = get_waste_classifier()
    print(f"Active classifier: {type(clf).__name__}")
    print("-" * 88)
    print(f"{'Image':<28} {'Expected':<12} {'Predicted':<12} {'Conf':>6}  {'Top-3 Predictions'}")
    print("-" * 88)

    correct = 0
    total = 0

    for filename, expected in EXPECTED_SAMPLES:
        path = fixtures_dir / filename
        if not path.exists():
            print(f"{filename:<28} MISSING")
            continue

        total += 1
        result = classify_waste(path, original_filename=filename)
        predicted = result.get("waste_type", "Other")
        conf = float(result.get("confidence") or 0.0)
        top3 = result.get("top_3_predictions") or []
        top3_str = ", ".join(
            f"{item.get('display_name') or item.get('waste_type')} ({round(float(item.get('confidence', 0)) * 100)}%)"
            for item in top3[:3]
        )

        is_ok = predicted == expected
        if is_ok:
            correct += 1
        mark = "OK" if is_ok else "MISS"
        print(f"{filename:<28} {expected:<12} {predicted:<12} {conf*100:>5.1f}%  [{mark}] {top3_str}")

    print("-" * 88)
    accuracy = (correct / total * 100.0) if total else 0.0
    print(f"Accuracy: {correct}/{total} ({accuracy:.1f}%)")
    return 0 if correct == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
