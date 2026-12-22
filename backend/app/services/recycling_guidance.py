"""Dedicated Recycling Guidance Service backed by taxonomy.json (single source of truth)."""
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

from app.models.waste_report import WasteType

TAXONOMY_PATH = Path(__file__).resolve().parent.parent / "models_ml" / "taxonomy.json"


@lru_cache(maxsize=1)
def load_taxonomy_data() -> Dict[str, Any]:
    with open(TAXONOMY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _build_catalog() -> Dict[str, Dict[str, Any]]:
    data = load_taxonomy_data()
    return {k: dict(v) for k, v in data.get("top_level_guidance", {}).items()}


RECYCLING_GUIDANCE_CATALOG: Dict[str, Dict[str, Any]] = _build_catalog()


def get_recycling_guidance(
    waste_type: str,
    is_low_confidence: bool = False,
    subtype: Optional[str] = None,
    fine_class: Optional[str] = None,
) -> Dict[str, Any]:
    """Retrieve structured recycling methods and disposal recommendations from taxonomy.json."""
    taxonomy = load_taxonomy_data()
    top_guidance = taxonomy.get("top_level_guidance", {})
    fine_map = {c["fine_class"]: c for c in taxonomy.get("classes", [])}

    if is_low_confidence:
        guidance = dict(top_guidance.get(WasteType.OTHER.value, {}))
        guidance["category"] = "Unidentified / Verification Required"
        guidance["recommended_bin"] = "Verification Required"
        guidance["bin"] = "Verification Required"
        guidance["india_bin"] = "Verification Required"
        guidance["primary_method"] = (
            "We could not confidently identify this item from the photo. Inspect it for a "
            "recycling symbol (PET #1, HDPE #2, PAP, ALU), search by item name above, or "
            "select the category below before disposing."
        )
        guidance["india_notes"] = (
            "BBMP Rule: Never put unidentified items in the Green (Wet/Organic) bin — "
            "contamination spoils compost. Confirm the material first, or place confirmed "
            "non-recyclable residue in Reject/Dry Residual waste."
        )
        guidance["environmental_impact"] = (
            "Verifying before tossing prevents contamination of clean dry recyclables and "
            "wet organic compost."
        )
        return guidance

    normalized_type = (waste_type or "").strip()
    matched_entry = None
    for key, data in top_guidance.items():
        if key.lower() == normalized_type.lower():
            matched_entry = dict(data)
            break

    if not matched_entry:
        matched_entry = dict(top_guidance.get(WasteType.OTHER.value, {}))
        matched_entry["category"] = "Unidentified / Other"
        matched_entry["recommended_bin"] = "Verification Required"
        matched_entry["bin"] = "Verification Required"

    # Enrich with fine-grained class instructions if available
    if fine_class and fine_class in fine_map:
        fc = fine_map[fine_class]
        matched_entry["fine_class"] = fine_class
        if fc.get("category"):
            matched_entry["category"] = fc["category"]
        matched_entry["india_bin"] = fc.get("india_bin", matched_entry.get("india_bin"))
        matched_entry["recommended_bin"] = fc.get("legacy_bin", matched_entry.get("recommended_bin"))
        matched_entry["bin"] = matched_entry["recommended_bin"]
        matched_entry["subtype"] = subtype or fc.get("subtype") or matched_entry.get("subtype")
        matched_entry["primary_method"] = fc.get("primary_method", matched_entry.get("primary_method"))
        if fc.get("action_steps"):
            matched_entry["action_steps"] = list(fc["action_steps"])
        if fc.get("precautions"):
            matched_entry["precautions"] = list(fc["precautions"])
        if fc.get("environmental_impact"):
            matched_entry["environmental_impact"] = fc["environmental_impact"]
        matched_entry["recyclable"] = bool(fc.get("is_recyclable", matched_entry.get("recyclable", False)))
        matched_entry["collection_recommended"] = bool(
            fc.get("collection_recommended", matched_entry.get("collection_recommended", False))
        )
    elif subtype:
        matched_entry["subtype"] = subtype

    return matched_entry
