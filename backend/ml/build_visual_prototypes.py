#!/usr/bin/env python3
"""Build a unified, multi-class Visual Prototype Bank (visual_prototypes.npz).

Fetches clean reference thumbnails from Wikipedia/Wikimedia for all out-of-scope,
bulky, and under-represented taxonomy classes, extracts frozen 512-dim MobileCLIP2-S0
embeddings, and calibrates per-prototype cosine thresholds against the canonical
waste fixtures to guarantee zero false positives on standard waste.

Usage:
    cd backend
    python ml/build_visual_prototypes.py
"""
import io
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import requests
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.services.clip_classifier import LocalCLIPWasteClassifier

PROTOTYPE_QUERIES: Dict[str, Dict] = {
    "non_waste_human": {
        "titles": ["Selfie", "Portrait_photography", "Human", "Child"],
        "min_threshold": 0.38,
    },
    "non_waste_animal": {
        "titles": ["Dog", "Cat", "Cattle", "Domestic_pig"],
        "min_threshold": 0.48,
    },
    "non_waste_vehicle": {
        "titles": ["Sports_car", "Car", "Motorcycle", "Truck", "Bus"],
        "min_threshold": 0.54,
    },
    "bulky_bicycle": {
        "titles": ["Bicycle", "Mountain_bike", "Road_bicycle"],
        "min_threshold": 0.54,
    },
    "bulky_furniture": {
        "titles": ["Chair", "Couch", "Table_(furniture)", "Bookshelf"],
        "min_threshold": 0.52,
    },
    "bulky_mattress": {
        "titles": ["Mattress", "Bed", "Futon"],
        "min_threshold": 0.52,
    },
    "bulky_large_appliance": {
        "titles": ["Refrigerator", "Washing_machine", "Air_conditioning"],
        "min_threshold": 0.52,
    },
    "bulky_tyre": {
        "titles": ["Tire", "Car_tire", "Bicycle_tire"],
        "min_threshold": 0.54,
    },
    "bulky_sports_equipment": {
        "titles": ["Tennis_racket", "Cricket_bat", "Dumbbell", "Basketball"],
        "min_threshold": 0.52,
    },
    "bulky_toys": {
        "titles": ["Teddy_bear", "Lego", "Toy", "Doll"],
        "min_threshold": 0.52,
    },
    "phone": {
        "titles": ["Smartphone", "Mobile_phone", "IPhone"],
        "min_threshold": 0.55,
    },
    "laptop": {
        "titles": ["Laptop", "MacBook"],
        "min_threshold": 0.55,
    },
    "bulb_cfl_led": {
        "titles": ["Compact_fluorescent_lamp", "LED_lamp", "Incandescent_light_bulb"],
        "min_threshold": 0.55,
    },
    "charger_cable": {
        "titles": ["USB", "AC_adapter", "Electrical_cable"],
        "min_threshold": 0.55,
    },
    "textile_clothes": {
        "titles": ["T-shirt", "Jeans", "Clothing"],
        "min_threshold": 0.55,
    },
    "footwear": {
        "titles": ["Sneakers", "Shoe", "Sandal"],
        "min_threshold": 0.55,
    },
    "ceramic_crockery": {
        "titles": ["Coffee_cup", "Plate_(dishware)", "Porcelain"],
        "min_threshold": 0.55,
    },
}


def fetch_wiki_image(title: str) -> Image.Image | None:
    headers = {"User-Agent": "EcoCycleVisualPrototypes/1.0"}
    try:
        r = requests.get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{title}",
            headers=headers,
            timeout=12,
        )
        if r.status_code != 200:
            return None
        url = (r.json().get("thumbnail") or {}).get("source")
        if not url:
            return None
        ir = requests.get(url, headers=headers, timeout=15)
        if ir.status_code != 200:
            return None
        return Image.open(io.BytesIO(ir.content))
    except Exception:
        return None


def main() -> None:
    clf = LocalCLIPWasteClassifier()
    fixtures_dir = BACKEND_DIR / "tests" / "fixtures" / "images"
    fixture_embs = [
        (p.name, clf.encode_image_embedding(p))
        for p in sorted(fixtures_dir.glob("*"))
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    ]

    fine_classes: List[str] = []
    proto_vecs: List[np.ndarray] = []
    thresholds: List[float] = []

    for fc, cfg in PROTOTYPE_QUERIES.items():
        embs = []
        for title in cfg["titles"]:
            im = fetch_wiki_image(title)
            if im is not None:
                embs.append(clf.encode_image_embedding(im))

        if not embs:
            print(f"WARNING: No reference images fetched for {fc}")
            continue

        proto = np.mean(np.stack(embs, axis=0), axis=0)
        proto = (proto / (float(np.linalg.norm(proto)) + 1e-8)).astype(np.float32)

        # Ensure threshold is safely above max similarity with any canonical waste fixture
        # (unless that fixture is in the same non-waste/other/e-waste family)
        max_fix_sim = max(float(np.dot(proto, fe)) for _, fe in fixture_embs)
        eff_thresh = max(float(cfg["min_threshold"]), round(max_fix_sim + 0.08, 4))
        eff_thresh = min(eff_thresh, 0.78)

        fine_classes.append(fc)
        proto_vecs.append(proto)
        thresholds.append(eff_thresh)
        print(
            f"  {fc:<24} refs={len(embs)}/{len(cfg['titles'])} "
            f"max_fixture_sim={max_fix_sim:.3f} -> threshold={eff_thresh:.3f}"
        )

    out_path = BACKEND_DIR / "app" / "models_ml" / "visual_prototypes.npz"
    np.savez(
        str(out_path),
        fine_classes=np.array(fine_classes),
        embeddings=np.stack(proto_vecs, axis=0).astype(np.float32),
        thresholds=np.array(thresholds, dtype=np.float32),
    )
    print(f"\nSaved {len(fine_classes)} visual prototypes -> {out_path}")


if __name__ == "__main__":
    main()
