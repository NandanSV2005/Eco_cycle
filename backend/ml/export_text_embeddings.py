#!/usr/bin/env python3
"""Regenerate clip_text_embeddings.npy from clip_prompts.json using open_clip MobileCLIP2-S0.

Requires `torch` and `open_clip_torch` (see backend/requirements-ml.txt).
Averages L2-normalized prompt embeddings across all templates for each of the 41 classes
in taxonomy.json and writes backend/app/models_ml/clip_text_embeddings.npy.

Usage:
    cd backend
    pip install -r requirements-ml.txt
    python ml/export_text_embeddings.py
"""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BACKEND_DIR / "app" / "models_ml"
PROMPTS_PATH = BACKEND_DIR / "ml" / "clip_prompts.json"

MODEL_NAME = "MobileCLIP2-S0"
PRETRAINED = "dfndr2b"


def export_text_embeddings(
    prompts_path: Path = PROMPTS_PATH,
    taxonomy_path: Path = MODELS_DIR / "taxonomy.json",
    output_npy: Path = MODELS_DIR / "clip_text_embeddings.npy",
    card_path: Path = MODELS_DIR / "clip_model_card.json",
) -> np.ndarray:
    import open_clip
    import torch

    taxonomy = json.loads(taxonomy_path.read_text(encoding="utf-8"))["classes"]
    fine_classes = [c["fine_class"] for c in taxonomy]
    prompts_raw = prompts_path.read_text(encoding="utf-8")
    prompt_map: Dict[str, List[str]] = json.loads(prompts_raw)

    missing = [fc for fc in fine_classes if not prompt_map.get(fc)]
    if missing:
        raise RuntimeError(f"Missing prompt templates for classes: {missing}")

    print(f"Loading {MODEL_NAME} ({PRETRAINED}) text encoder...")
    model, _, _ = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    model.eval()

    class_embs: List[np.ndarray] = []
    with torch.no_grad():
        for fc in fine_classes:
            templates = prompt_map[fc]
            tokens = tokenizer(templates)
            txt_feat = model.encode_text(tokens)
            txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
            mean_feat = txt_feat.mean(dim=0)
            mean_feat = mean_feat / mean_feat.norm()
            class_embs.append(mean_feat.cpu().numpy().astype(np.float32))

    mat = np.stack(class_embs, axis=0).astype(np.float32)
    output_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(output_npy), mat)

    if card_path.exists():
        card = json.loads(card_path.read_text(encoding="utf-8"))
        card["prompts_sha256"] = hashlib.sha256(prompts_raw.encode("utf-8")).hexdigest()[:16]
        card["text_embeddings_exported_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
        card["classes"] = fine_classes
        card["num_classes"] = len(fine_classes)
        card_path.write_text(json.dumps(card, indent=2), encoding="utf-8")

    print(f"Saved {mat.shape} text embeddings -> {output_npy}")
    return mat


def main() -> None:
    parser = argparse.ArgumentParser(description="Export MobileCLIP2-S0 prompt-ensemble text embeddings")
    parser.add_argument("--prompts", default=str(PROMPTS_PATH))
    parser.add_argument("--output", default=str(MODELS_DIR / "clip_text_embeddings.npy"))
    args = parser.parse_args()
    export_text_embeddings(prompts_path=Path(args.prompts), output_npy=Path(args.output))


if __name__ == "__main__":
    main()
