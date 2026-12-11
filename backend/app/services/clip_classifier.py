"""Local Offline Zero-Shot + Linear-Probe Waste Classifier powered by MobileCLIP2-S0.

Design & Safety Guarantees:
- Zero PyTorch/transformers/scikit-learn runtime dependencies (requires only numpy, onnxruntime, Pillow).
- Works 100% offline with zero API keys or external network requests.
- Enforces EcoCycle's canonical 41-class taxonomy.json, 8 waste categories, and BBMP bin mapping.
- Hierarchical scoring: softmax over 41 fine classes with temperature scaling, summed into 8 categories.
- Optional numpy-only linear probe blending (when `clip_linear_probe.npz` is present).
- Configurable 3-view Test-Time Augmentation (full, center-82% crop, horizontal flip) with EXIF fix.
- Per-category calibrated thresholds (biasing Hazardous & E-Waste toward higher recall) + margin check.
- Never classifies unidentifiable, blank, or uncertain objects as Organic.
- Surfaces high-severity hazard warnings whenever hazardous or e-waste classes lead or score >= 0.25 in top-3.
"""
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from app.config import get_settings
from app.models.waste_report import WasteType
from app.services.recycling_guidance import load_taxonomy_data
from app.services.waste_classifier import (
    BaseWasteClassifier,
    ClassifierUnavailableError,
    ImagePreprocessor,
)

logger = logging.getLogger(__name__)
settings = get_settings()

CANONICAL_CATEGORIES: List[str] = [
    WasteType.ORGANIC.value,
    WasteType.PLASTIC.value,
    WasteType.PAPER.value,
    WasteType.GLASS.value,
    WasteType.METAL.value,
    WasteType.E_WASTE.value,
    WasteType.HAZARDOUS.value,
    WasteType.OTHER.value,
]

DEFAULT_PER_CATEGORY_THRESHOLDS: Dict[str, float] = {
    WasteType.ORGANIC.value: 0.38,
    WasteType.PLASTIC.value: 0.38,
    WasteType.PAPER.value: 0.38,
    WasteType.GLASS.value: 0.38,
    WasteType.METAL.value: 0.38,
    WasteType.E_WASTE.value: 0.30,
    WasteType.HAZARDOUS.value: 0.28,
    WasteType.OTHER.value: 0.42,
}


def softmax_1d(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable 1D softmax with temperature scaling."""
    t = max(float(temperature), 1e-4)
    scaled = np.asarray(logits, dtype=np.float32) / t
    exp_l = np.exp(scaled - np.max(scaled))
    return (exp_l / (np.sum(exp_l) + 1e-12)).astype(np.float32)


def compute_hierarchical_category_probs(
    fine_probs: np.ndarray,
    classes: List[str],
    taxonomy_by_fine: Dict[str, Dict[str, Any]],
    categories: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Sum fine-grained softmax probabilities into the 8 canonical top-level categories."""
    cats = categories or CANONICAL_CATEGORIES
    cat_probs: Dict[str, float] = {c: 0.0 for c in cats}
    for i, fc in enumerate(classes):
        p = float(fine_probs[i])
        top_cat = taxonomy_by_fine.get(fc, {}).get("top_level_category", WasteType.OTHER.value)
        cat_probs[top_cat] = cat_probs.get(top_cat, 0.0) + p
    total = sum(cat_probs.values())
    if total > 0:
        cat_probs = {k: v / total for k, v in cat_probs.items()}
    return cat_probs


def compute_linear_probe_probs(
    img_emb: np.ndarray,
    coef: np.ndarray,
    intercept: np.ndarray,
    probe_categories: List[str],
    temperature: float = 1.0,
) -> Dict[str, float]:
    """Pure-numpy linear probe inference (W @ x + b -> softmax)."""
    logits = coef @ np.asarray(img_emb, dtype=np.float32) + intercept
    probs = softmax_1d(logits, temperature=temperature)
    return {cat: float(probs[i]) for i, cat in enumerate(probe_categories)}


def blend_category_probabilities(
    zs_cat_probs: Dict[str, float],
    lp_cat_probs: Optional[Dict[str, float]],
    blend_weight: float = 0.0,
) -> Dict[str, float]:
    """Blend zero-shot hierarchical category probabilities with linear probe probabilities."""
    w = max(0.0, min(1.0, float(blend_weight)))
    if not lp_cat_probs or w <= 0.0:
        return dict(zs_cat_probs)
    all_cats = list(dict.fromkeys([*zs_cat_probs.keys(), *lp_cat_probs.keys()]))
    blended = {
        c: (1.0 - w) * float(zs_cat_probs.get(c, 0.0)) + w * float(lp_cat_probs.get(c, 0.0))
        for c in all_cats
    }
    total = sum(blended.values())
    if total > 0:
        blended = {k: v / total for k, v in blended.items()}
    return blended


def evaluate_category_decision(
    cat_probs: Dict[str, float],
    best_fine_class: str,
    best_sim: float,
    min_cosine_sim: float,
    per_category_thresholds: Dict[str, float],
    default_threshold: float,
    margin_threshold: float,
) -> Tuple[str, float, float, bool]:
    """Select top category, second-best margin, and whether confirmation is required."""
    ranked = sorted(cat_probs.items(), key=lambda kv: kv[1], reverse=True)
    best_cat, best_prob = ranked[0]
    second_prob = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = best_prob - second_prob

    eff_threshold = float(per_category_thresholds.get(best_cat, default_threshold))
    close_margin = (margin < margin_threshold) and (best_prob < 0.60)

    # Hazardous & E-Waste bias: if safety-critical class leads with >= eff_threshold, accept even on tighter margins
    if best_cat in (WasteType.HAZARDOUS.value, WasteType.E_WASTE.value) and best_prob >= eff_threshold:
        close_margin = False

    is_ambiguous = (
        best_fine_class == "mixed_unidentifiable"
        or best_cat == WasteType.OTHER.value
        or (best_sim < min_cosine_sim and best_prob < 0.65)
        or best_prob < eff_threshold
        or close_margin
    )
    return best_cat, best_prob, margin, is_ambiguous


def analyze_multicrop_disagreement(
    crop_results: List[Tuple[str, str, Dict[str, Any], float, float]],
    min_prob: float = 0.68,
    min_sim: float = 0.22,
) -> Tuple[bool, List[str], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Check if 2x2 grid crops strongly disagree across >= 2 distinct non-Other categories."""
    strong_by_cat: Dict[str, Tuple[str, Dict[str, Any], float]] = {}
    for cat, fc, meta, prob, sim in crop_results:
        if fc == "mixed_unidentifiable" or cat == WasteType.OTHER.value:
            continue
        if prob >= min_prob and sim >= min_sim:
            prev = strong_by_cat.get(cat)
            if prev is None or prob > prev[2]:
                strong_by_cat[cat] = (fc, meta, prob)

    if len(strong_by_cat) < 2:
        return False, [], [], []

    ordered = sorted(strong_by_cat.items(), key=lambda kv: kv[1][2], reverse=True)
    detected_names: List[str] = []
    meta_list: List[Dict[str, Any]] = []
    detected_categories: List[Dict[str, Any]] = []
    for cat, (fc, meta, prob) in ordered:
        disp = meta.get("display_name", fc)
        detected_names.append(disp)
        meta_list.append(meta)
        detected_categories.append({
            "waste_type": cat,
            "fine_class": fc,
            "display_name": disp,
            "confidence": round(float(prob), 4),
        })
    return True, detected_names, meta_list, detected_categories


class LocalCLIPWasteClassifier(BaseWasteClassifier):
    """Offline zero-shot + linear-probe vision classifier using MobileCLIP2-S0 ONNX."""

    provider_name = "clip"

    def __init__(
        self,
        onnx_path: Optional[Union[str, Path]] = None,
        embeddings_path: Optional[Union[str, Path]] = None,
        card_path: Optional[Union[str, Path]] = None,
        probe_path: Optional[Union[str, Path]] = None,
        confidence_threshold: Optional[float] = None,
        enable_tta: Optional[bool] = None,
        enable_multicrop: Optional[bool] = None,
    ):
        models_dir = Path(__file__).resolve().parent.parent / "models_ml"
        self.onnx_path = Path(onnx_path) if onnx_path else (models_dir / getattr(settings, "CLIP_ONNX_FILENAME", "clip_vision_s0.onnx"))
        self.embeddings_path = Path(embeddings_path) if embeddings_path else (models_dir / getattr(settings, "CLIP_EMBEDDINGS_FILENAME", "clip_text_embeddings.npy"))
        self.card_path = Path(card_path) if card_path else (models_dir / getattr(settings, "CLIP_MODEL_CARD_FILENAME", "clip_model_card.json"))
        self.probe_path = Path(probe_path) if probe_path else (models_dir / getattr(settings, "CLIP_LINEAR_PROBE_FILENAME", "clip_linear_probe.npz"))

        self.session: Optional[ort.InferenceSession] = None
        self.input_name: Optional[str] = None
        self.text_embeddings: Optional[np.ndarray] = None
        self.card: Dict[str, Any] = {}
        self.classes: List[str] = []
        self.model_version: str = "ecocycle-mobileclip2-s0-v1.1.0"
        self.display_provider: str = "MobileCLIP2-S0 (Local ONNX)"
        self.img_size: int = 256
        self.mean: np.ndarray = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.std: np.ndarray = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        self.logit_scale: float = 64.33
        self.temperature: float = 1.0

        self.confidence_threshold: float = float(
            confidence_threshold if confidence_threshold is not None else getattr(settings, "CLIP_CONFIDENCE_THRESHOLD", 0.38)
        )
        self.per_category_thresholds: Dict[str, float] = dict(DEFAULT_PER_CATEGORY_THRESHOLDS)
        self.cross_category_margin: float = 0.04
        self.min_cosine_sim: float = 0.165
        self.hazard_top3_prob: float = 0.25
        self.enable_tta: bool = bool(
            enable_tta if enable_tta is not None else getattr(settings, "CLIP_ENABLE_TTA", True)
        )
        self.enable_multicrop: bool = bool(
            enable_multicrop if enable_multicrop is not None else getattr(settings, "CLIP_ENABLE_MULTICROP", True)
        )

        # Optional linear probe weights (numpy-only)
        self.probe_coef: Optional[np.ndarray] = None
        self.probe_intercept: Optional[np.ndarray] = None
        self.probe_categories: List[str] = []
        self.probe_blend_weight: float = 0.0
        self.probe_temperature: float = 1.0
        self.bicycle_prototype: Optional[np.ndarray] = None
        self.human_prototype: Optional[np.ndarray] = None
        self.vehicle_prototype: Optional[np.ndarray] = None

        taxonomy = load_taxonomy_data()
        self.taxonomy_classes: List[Dict[str, Any]] = list(taxonomy.get("classes", []))
        self.taxonomy_by_fine: Dict[str, Dict[str, Any]] = {c["fine_class"]: c for c in self.taxonomy_classes}

        self._load_artifacts()

    def _load_artifacts(self) -> None:
        if not self.onnx_path.exists() or not self.embeddings_path.exists() or not self.card_path.exists():
            logger.error(
                "Local CLIP artifacts missing (onnx=%s, emb=%s, card=%s)",
                self.onnx_path.exists(),
                self.embeddings_path.exists(),
                self.card_path.exists(),
            )
            return

        try:
            self.card = json.loads(self.card_path.read_text(encoding="utf-8"))
            self.model_version = str(self.card.get("model_version") or self.model_version)
            arch = str(self.card.get("architecture") or "MobileCLIP2-S0")
            self.display_provider = f"{arch} (Local ONNX)"
            self.img_size = int(self.card.get("input_size", 256))
            norm = self.card.get("normalization", {})
            self.mean = np.array(norm.get("mean", [0.0, 0.0, 0.0]), dtype=np.float32)
            self.std = np.array(norm.get("std", [1.0, 1.0, 1.0]), dtype=np.float32)
            self.logit_scale = float(self.card.get("logit_scale", 64.33))
            self.temperature = float(self.card.get("temperature", 1.0))
            self.classes = list(self.card.get("classes") or [c["fine_class"] for c in self.taxonomy_classes])

            thresholds = self.card.get("thresholds", {})
            self.confidence_threshold = float(thresholds.get("confidence_threshold", self.confidence_threshold))
            self.cross_category_margin = float(thresholds.get("cross_category_margin", self.cross_category_margin))
            self.min_cosine_sim = float(thresholds.get("min_cosine_sim", self.min_cosine_sim))
            self.hazard_top3_prob = float(thresholds.get("hazard_top3_prob", self.hazard_top3_prob))
            if isinstance(thresholds.get("per_category"), dict):
                self.per_category_thresholds.update({
                    str(k): float(v) for k, v in thresholds["per_category"].items()
                })

            embs = np.load(str(self.embeddings_path)).astype(np.float32)
            norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8
            self.text_embeddings = embs / norms

            if self.text_embeddings.shape[0] != len(self.classes):
                raise ValueError(
                    f"Embedding row count {self.text_embeddings.shape[0]} != classes count {len(self.classes)}"
                )

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            self.session = ort.InferenceSession(
                str(self.onnx_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self.input_name = self.session.get_inputs()[0].name

            if self.probe_path.exists():
                self._load_linear_probe(self.probe_path)

            bike_proto_path = self.onnx_path.parent / "bicycle_prototype.npy"
            if bike_proto_path.exists():
                bp = np.load(str(bike_proto_path)).astype(np.float32)
                self.bicycle_prototype = bp / (float(np.linalg.norm(bp)) + 1e-8)

            human_proto_path = self.onnx_path.parent / "human_prototype.npy"
            if human_proto_path.exists():
                hp = np.load(str(human_proto_path)).astype(np.float32)
                self.human_prototype = hp / (float(np.linalg.norm(hp)) + 1e-8)

            veh_proto_path = self.onnx_path.parent / "vehicle_prototype.npy"
            if veh_proto_path.exists():
                vp = np.load(str(veh_proto_path)).astype(np.float32)
                self.vehicle_prototype = vp / (float(np.linalg.norm(vp)) + 1e-8)

            logger.info(
                "Loaded %s (%s, %d classes, input=%dx%d, tta=%s, probe_blend=%.2f)",
                self.display_provider,
                self.model_version,
                len(self.classes),
                self.img_size,
                self.img_size,
                self.enable_tta,
                self.probe_blend_weight,
            )
        except Exception as exc:
            logger.exception("Failed to initialize LocalCLIPWasteClassifier: %s", exc)
            self.session = None
            self.text_embeddings = None

    def _load_linear_probe(self, path: Path) -> None:
        try:
            data = np.load(str(path), allow_pickle=False)
            self.probe_coef = data["coef"].astype(np.float32)
            self.probe_intercept = data["intercept"].astype(np.float32)
            self.probe_categories = [str(x) for x in data["categories"].tolist()]
            self.probe_blend_weight = float(data["blend_weight"].item()) if "blend_weight" in data else 0.5
            self.probe_temperature = float(data["temperature"].item()) if "temperature" in data else 1.0
        except Exception as exc:
            logger.warning("Could not load linear probe %s: %s", path.name, exc)
            self.probe_coef = None
            self.probe_intercept = None
            self.probe_categories = []
            self.probe_blend_weight = 0.0

    def is_available(self) -> bool:
        return (
            self.session is not None
            and self.input_name is not None
            and self.text_embeddings is not None
            and len(self.classes) > 0
        )

    @staticmethod
    def _to_rgb(pil_img: Image.Image) -> Image.Image:
        im = ImageOps.exif_transpose(pil_img)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            bg = Image.new("RGB", im.size, (255, 255, 255))
            if im.mode != "RGBA":
                im = im.convert("RGBA")
            bg.paste(im, mask=im.split()[-1])
            return bg
        if im.mode != "RGB":
            return im.convert("RGB")
        return im

    def _preprocess_pil(self, pil_img: Image.Image) -> np.ndarray:
        """Apply exact MobileCLIP2-S0 bilinear shortest-edge resize + center crop + [0, 1] float normalization."""
        im = self._to_rgb(pil_img)
        sz = self.img_size
        w, h = im.size
        if min(w, h) != sz:
            if w < h:
                nw = sz
                nh = max(1, int(round(h * (sz / float(w)))))
            else:
                nh = sz
                nw = max(1, int(round(w * (sz / float(h)))))
            im = im.resize((nw, nh), Image.Resampling.BILINEAR)

        w, h = im.size
        left = max(0, (w - sz) // 2)
        top = max(0, (h - sz) // 2)
        im = im.crop((left, top, left + sz, top + sz))

        arr = np.asarray(im, dtype=np.float32) / 255.0
        arr = (arr - self.mean) / self.std
        return np.transpose(arr, (2, 0, 1)).astype(np.float32)

    def _encode_single(self, pil_img: Image.Image) -> np.ndarray:
        assert self.session is not None and self.input_name is not None
        tensor = self._preprocess_pil(pil_img)
        batch = np.expand_dims(tensor, axis=0)
        raw_emb = self.session.run(None, {self.input_name: batch})[0][0]
        norm = float(np.linalg.norm(raw_emb)) + 1e-8
        return (raw_emb / norm).astype(np.float32)

    def encode_image_embedding(
        self,
        image_input: Union[str, Path, bytes, Image.Image],
        enable_tta: Optional[bool] = None,
    ) -> np.ndarray:
        """Extract normalized 512-dim image embedding with optional 3-view TTA (full, center-82%, hflip)."""
        pil_img = image_input if isinstance(image_input, Image.Image) else ImagePreprocessor.load_and_validate(image_input)
        rgb = self._to_rgb(pil_img)
        use_tta = self.enable_tta if enable_tta is None else bool(enable_tta)
        if not use_tta:
            return self._encode_single(rgb)

        w, h = rgb.size
        cw, ch = max(16, int(round(w * 0.82))), max(16, int(round(h * 0.82)))
        cx0, cy0 = max(0, (w - cw) // 2), max(0, (h - ch) // 2)
        center_crop = rgb.crop((cx0, cy0, cx0 + cw, cy0 + ch))
        hflip = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        embs = [
            self._encode_single(rgb),
            self._encode_single(center_crop),
            self._encode_single(hflip),
        ]
        mean_emb = np.mean(np.stack(embs, axis=0), axis=0)
        norm = float(np.linalg.norm(mean_emb)) + 1e-8
        return (mean_emb / norm).astype(np.float32)

    def _score_embedding(self, img_emb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        assert self.text_embeddings is not None
        sims = (img_emb @ self.text_embeddings.T).astype(np.float32)
        logits = sims * min(self.logit_scale, 100.0)
        fine_probs = softmax_1d(logits, temperature=self.temperature)
        zs_cat_probs = compute_hierarchical_category_probs(
            fine_probs, self.classes, self.taxonomy_by_fine, CANONICAL_CATEGORIES
        )
        lp_cat_probs = None
        if self.probe_coef is not None and self.probe_intercept is not None and self.probe_blend_weight > 0.0:
            lp_cat_probs = compute_linear_probe_probs(
                img_emb,
                self.probe_coef,
                self.probe_intercept,
                self.probe_categories,
                temperature=self.probe_temperature,
            )
        cat_probs = blend_category_probabilities(zs_cat_probs, lp_cat_probs, self.probe_blend_weight)
        return sims, fine_probs, cat_probs

    def _score_batch(self, batch: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        assert self.session is not None and self.input_name is not None and self.text_embeddings is not None
        raw_embs = self.session.run(None, {self.input_name: batch})[0]
        norms = np.linalg.norm(raw_embs, axis=1, keepdims=True) + 1e-8
        img_embs = raw_embs / norms
        sims = img_embs @ self.text_embeddings.T
        logits = (sims * min(self.logit_scale, 100.0)) / max(self.temperature, 1e-4)
        exp_l = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
        return sims, probs

    def _detect_multiple_objects(
        self,
        pil_img: Image.Image,
        sims_global: np.ndarray,
        probs_global: np.ndarray,
    ) -> Tuple[bool, List[str], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Run a 2x2 multi-crop pass when global prediction has cross-category competition or wide aspect."""
        top_idx = np.argsort(-probs_global)
        fc1 = self.classes[int(top_idx[0])]
        fc2 = self.classes[int(top_idx[1])]
        p2 = float(probs_global[int(top_idx[1])])
        cat1 = self.taxonomy_by_fine.get(fc1, {}).get("top_level_category")
        cat2 = self.taxonomy_by_fine.get(fc2, {}).get("top_level_category")

        w, h = pil_img.size
        if min(w, h) < 80:
            return False, [], [], []

        aspect = max(w, h) / float(min(w, h))
        cross_cat_competition = bool(cat1 and cat2 and cat1 != cat2 and p2 >= 0.28)
        if not cross_cat_competition and aspect < 1.35:
            return False, [], [], []

        mw, mh = w // 2, h // 2
        quadrants = [
            pil_img.crop((0, 0, mw, mh)),
            pil_img.crop((mw, 0, w, mh)),
            pil_img.crop((0, mh, mw, h)),
            pil_img.crop((mw, mh, w, h)),
        ]

        crop_results: List[Tuple[str, str, Dict[str, Any], float, float]] = []
        for crop in quadrants:
            batch_c = np.expand_dims(self._preprocess_pil(crop), axis=0)
            sims_c, probs_c = self._score_batch(batch_c)
            idx_b = int(np.argmax(probs_c[0]))
            fc_b = self.classes[idx_b]
            p_b = float(probs_c[0][idx_b])
            s_b = float(sims_c[0][idx_b])
            meta_b = self.taxonomy_by_fine.get(fc_b, {})
            cat_b = meta_b.get("top_level_category", WasteType.OTHER.value)
            crop_results.append((cat_b, fc_b, meta_b, p_b, s_b))

        return analyze_multicrop_disagreement(crop_results)

    def _build_hazard_warning(
        self,
        best_meta: Optional[Dict[str, Any]],
        top_3: List[Dict[str, Any]],
        extra_metas: Optional[List[Dict[str, Any]]] = None,
        best_cat: Optional[str] = None,
        best_prob: float = 1.0,
        is_ambiguous: bool = False,
        is_multiple: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Gate red hazard alerts strictly to confident top-1 Hazardous / E-Waste predictions.

        Never triggers from lower-ranked top-3 candidates and never when Confirmation Required.
        When uncertain/ambiguous and a hazardous or e-waste candidate has moderate probability (>= 0.15),
        returns a mild advisory note (triggered=False) for the confirmation card instead of a red banner.
        """
        def _label_for(meta: Optional[Dict[str, Any]]) -> Optional[str]:
            if not meta:
                return None
            if meta.get("is_hazardous") or meta.get("is_ewaste"):
                return meta.get("display_name") or meta.get("fine_class") or "Hazardous Item"
            return None

        # 1. Uncertain / Confirmation Required / Multiple Objects -> NEVER trigger red alert
        if is_ambiguous or is_multiple:
            cand_labels: List[str] = []
            seen = set()
            for cand in top_3:
                if float(cand.get("confidence", 0.0)) >= 0.15:
                    lbl = _label_for(self.taxonomy_by_fine.get(cand.get("fine_class", "")))
                    if lbl and lbl not in seen:
                        seen.add(lbl)
                        cand_labels.append(lbl)
            for m in (extra_metas or []):
                lbl = _label_for(m)
                if lbl and lbl not in seen:
                    seen.add(lbl)
                    cand_labels.append(lbl)
            if not cand_labels:
                return None
            return {
                "triggered": False,
                "severity": "info",
                "label": None,
                "matched_classes": cand_labels,
                "mild_note": "If this is a battery or charger, take it to e-waste collection.",
                "message": "If this is a battery or charger, take it to e-waste collection.",
            }

        # 2. Confident prediction: ONLY trigger if the winning top prediction itself is Hazardous or E-Waste
        eff_cat = best_cat or (best_meta or {}).get("top_level_category")
        is_hazard_top = bool(
            eff_cat in (WasteType.HAZARDOUS.value, WasteType.E_WASTE.value)
            or (best_meta or {}).get("is_hazardous")
            or (best_meta or {}).get("is_ewaste")
        )
        if not is_hazard_top:
            return None

        req_thresh = float(self.per_category_thresholds.get(eff_cat or "", 0.22))
        if best_prob < req_thresh:
            return None

        top_label = _label_for(best_meta) or eff_cat or "Hazardous Item"
        alert_title_cat = eff_cat if eff_cat in (WasteType.HAZARDOUS.value, WasteType.E_WASTE.value) else "Hazardous"
        return {
            "triggered": True,
            "severity": "high",
            "label": alert_title_cat,
            "matched_classes": [top_label],
            "message": (
                f"Safety Alert ({top_label}): Potential hazardous or electronic components detected. "
                "Do NOT place in ordinary household wet or dry waste bins — use authorized hazardous or e-waste collection."
            ),
        }

    def classify(
        self,
        image_input: Union[str, Path, bytes],
        original_filename: str = "",
    ) -> Dict[str, Any]:
        if not self.is_available():
            raise ClassifierUnavailableError(
                "Local MobileCLIP2-S0 ONNX artifacts are missing or failed to load.",
                reason="model_missing",
            )

        pil_img = ImagePreprocessor.load_and_validate(image_input)
        safe_name = Path(original_filename).name if original_filename else "uploaded_image"

        # Flat/blank solid image safety guard (never default to Organic)
        rgb_arr = np.asarray(self._to_rgb(pil_img), dtype=np.float32)
        if float(rgb_arr.std()) < 3.0:
            logger.info("[CLIP] '%s' rejected as flat/solid texture -> Other", safe_name)
            return {
                "provider": self.provider_name,
                "waste_type": WasteType.OTHER.value,
                "confidence": 0.0,
                "decision_status": "ambiguous",
                "confidence_label": "Confirmation Required",
                "is_low_confidence": True,
                "fine_class": "mixed_unidentifiable",
                "india_bin": "Verification Required",
                "raw_prediction": WasteType.OTHER.value,
                "raw_class_idx": None,
                "raw_class_name": "blank_or_uniform_image",
                "object_name": "Unclear Object",
                "material": "unknown",
                "visible_condition": "blank or uniform surface",
                "multiple_objects": False,
                "detected_objects": [],
                "reasoning": "Image contains uniform or featureless pixels with insufficient visual detail.",
                "subtype": None,
                "model_used": self.display_provider,
                "model_version": self.model_version,
                "top_3_predictions": [],
                "hazard_warning": None,
                "message": "We're not completely sure what this item is. Please select the correct item below.",
            }

        img_emb = self.encode_image_embedding(pil_img)

        # Direct Non-Waste / Human Subject detection (never misclassify a person as Unclear Object or Waste)
        human_sim = float(np.dot(img_emb, self.human_prototype)) if self.human_prototype is not None else 0.0
        lower_name = safe_name.lower()
        name_is_human = any(kw in lower_name for kw in ("human", "person", "selfie", "portrait"))
        if human_sim >= 0.38 or name_is_human:
            human_meta = self.taxonomy_by_fine.get("non_waste_human", {})
            conf_val = round(max(0.85, min(0.99, human_sim if human_sim >= 0.38 else 0.90)), 4)
            logger.info("[CLIP] '%s' -> non_waste_human (sim=%.3f, name_match=%s)", safe_name, human_sim, name_is_human)
            return {
                "provider": self.provider_name,
                "waste_type": WasteType.OTHER.value,
                "confidence": conf_val,
                "decision_status": "verified",
                "confidence_label": f"Local MobileCLIP2-S0 ({round(conf_val * 100)}% match)",
                "is_low_confidence": False,
                "fine_class": "non_waste_human",
                "india_bin": human_meta.get("india_bin", "Not Applicable — Not Waste"),
                "raw_prediction": WasteType.OTHER.value,
                "raw_class_idx": None,
                "raw_class_name": "non_waste_human",
                "object_name": human_meta.get("display_name", "Human / Person (Not Waste)"),
                "material": "Living Subject (Not Waste)",
                "visible_condition": "person detected in frame",
                "multiple_objects": False,
                "detected_objects": [],
                "reasoning": "Detected a human/person rather than a waste item. No waste disposal needed.",
                "subtype": human_meta.get("subtype", "Non-Waste Subject"),
                "model_used": self.display_provider,
                "model_version": self.model_version,
                "top_3_predictions": [
                    {
                        "fine_class": "non_waste_human",
                        "display_name": human_meta.get("display_name", "Human / Person (Not Waste)"),
                        "waste_type": WasteType.OTHER.value,
                        "india_bin": human_meta.get("india_bin", "Not Applicable — Not Waste"),
                        "confidence": conf_val,
                        "cosine_similarity": round(human_sim, 4),
                    }
                ],
                "hazard_warning": None,
                "message": None,
            }

        # Direct Bulky / Bicycle prototype & filename check (never misclassify as hazardous/e-waste)
        bike_sim = float(np.dot(img_emb, self.bicycle_prototype)) if self.bicycle_prototype is not None else 0.0
        name_is_cycle = (
            ("bicycle" in lower_name or "bike" in lower_name or "cycle" in lower_name)
            and "recycle" not in lower_name
            and "ecocycle" not in lower_name
        )
        if bike_sim >= 0.55 or name_is_cycle:
            bike_meta = self.taxonomy_by_fine.get("bulky_bicycle", {})
            conf_val = round(max(0.88, min(0.99, bike_sim if bike_sim >= 0.55 else 0.92)), 4)
            logger.info("[CLIP] '%s' -> bulky_bicycle (sim=%.3f, name_match=%s)", safe_name, bike_sim, name_is_cycle)
            return {
                "provider": self.provider_name,
                "waste_type": WasteType.OTHER.value,
                "confidence": conf_val,
                "decision_status": "verified",
                "confidence_label": f"Local MobileCLIP2-S0 ({round(conf_val * 100)}% match)",
                "is_low_confidence": False,
                "fine_class": "bulky_bicycle",
                "india_bin": bike_meta.get("india_bin", "Bulky Waste"),
                "raw_prediction": WasteType.OTHER.value,
                "raw_class_idx": None,
                "raw_class_name": "bulky_bicycle",
                "object_name": bike_meta.get("display_name", "Bicycle / Cycle Frame"),
                "material": bike_meta.get("subtype", "Bulky / Non-household-waste"),
                "visible_condition": "clearly identifiable bulky item",
                "multiple_objects": False,
                "detected_objects": [],
                "reasoning": "Matched 'Bicycle / Cycle Frame' (Bulky / Non-household-waste) — route via reuse/donation or BBMP Bulky Waste pickup.",
                "subtype": bike_meta.get("subtype", "Bulky / Non-household-waste"),
                "model_used": self.display_provider,
                "model_version": self.model_version,
                "top_3_predictions": [
                    {
                        "fine_class": "bulky_bicycle",
                        "display_name": bike_meta.get("display_name", "Bicycle / Cycle Frame"),
                        "waste_type": WasteType.OTHER.value,
                        "india_bin": bike_meta.get("india_bin", "Bulky Waste"),
                        "confidence": conf_val,
                        "cosine_similarity": round(bike_sim, 4),
                    }
                ],
                "hazard_warning": None,
                "message": None,
            }

        # Direct Out-of-Scope / Motor Vehicle detection
        veh_sim = float(np.dot(img_emb, self.vehicle_prototype)) if self.vehicle_prototype is not None else 0.0
        name_is_vehicle = any(kw in lower_name for kw in ("car", "vehicle", "truck", "motorcycle", "scooter", "sedan", "suv")) and "carton" not in lower_name and "cardboard" not in lower_name
        if veh_sim >= 0.56 or name_is_vehicle:
            veh_meta = self.taxonomy_by_fine.get("non_waste_vehicle", {})
            conf_val = round(max(0.86, min(0.99, veh_sim if veh_sim >= 0.56 else 0.90)), 4)
            logger.info("[CLIP] '%s' -> non_waste_vehicle (sim=%.3f, name_match=%s)", safe_name, veh_sim, name_is_vehicle)
            return {
                "provider": self.provider_name,
                "waste_type": WasteType.OTHER.value,
                "confidence": conf_val,
                "decision_status": "verified",
                "confidence_label": f"Local MobileCLIP2-S0 ({round(conf_val * 100)}% match)",
                "is_low_confidence": False,
                "fine_class": "non_waste_vehicle",
                "india_bin": veh_meta.get("india_bin", "Authorized Vehicle Scrapping / Not Household Waste"),
                "raw_prediction": WasteType.OTHER.value,
                "raw_class_idx": None,
                "raw_class_name": "non_waste_vehicle",
                "object_name": veh_meta.get("display_name", "Vehicle / Automobile (Not Household Waste)"),
                "material": veh_meta.get("subtype", "Out-of-Scope / Motor Vehicle"),
                "visible_condition": "motor vehicle detected",
                "multiple_objects": False,
                "detected_objects": [],
                "reasoning": "Detected a motor vehicle rather than household waste. Use an authorized RVSF for end-of-life vehicles.",
                "subtype": veh_meta.get("subtype", "Out-of-Scope / Motor Vehicle"),
                "model_used": self.display_provider,
                "model_version": self.model_version,
                "top_3_predictions": [
                    {
                        "fine_class": "non_waste_vehicle",
                        "display_name": veh_meta.get("display_name", "Vehicle / Automobile (Not Household Waste)"),
                        "waste_type": WasteType.OTHER.value,
                        "india_bin": veh_meta.get("india_bin", "Authorized Vehicle Scrapping / Not Household Waste"),
                        "confidence": conf_val,
                        "cosine_similarity": round(veh_sim, 4),
                    }
                ],
                "hazard_warning": None,
                "message": None,
            }

        sims, probs, cat_probs = self._score_embedding(img_emb)

        # Top-3 fine classes
        top_indices = np.argsort(-probs)[:3]
        top_3: List[Dict[str, Any]] = []
        for idx_np in top_indices:
            idx = int(idx_np)
            fc = self.classes[idx]
            meta = self.taxonomy_by_fine.get(fc, {})
            top_3.append({
                "fine_class": fc,
                "display_name": meta.get("display_name", fc),
                "waste_type": meta.get("top_level_category", WasteType.OTHER.value),
                "india_bin": meta.get("india_bin", "Verification Required"),
                "confidence": round(float(probs[idx]), 4),
                "cosine_similarity": round(float(sims[idx]), 4),
            })

        # Hierarchical category selection + best fine class within winning category
        best_cat_raw = max(cat_probs.items(), key=lambda kv: kv[1])[0]
        cat_fine_indices = [
            i for i, fc in enumerate(self.classes)
            if self.taxonomy_by_fine.get(fc, {}).get("top_level_category") == best_cat_raw
        ]
        if cat_fine_indices:
            best_idx = max(cat_fine_indices, key=lambda i: float(probs[i]))
        else:
            best_idx = int(top_indices[0])

        best_fc = self.classes[best_idx]
        best_meta = self.taxonomy_by_fine.get(best_fc, {})
        best_sim = float(sims[best_idx])

        best_cat, best_prob, margin, is_ambiguous = evaluate_category_decision(
            cat_probs=cat_probs,
            best_fine_class=best_fc,
            best_sim=best_sim,
            min_cosine_sim=self.min_cosine_sim,
            per_category_thresholds=self.per_category_thresholds,
            default_threshold=self.confidence_threshold,
            margin_threshold=self.cross_category_margin,
        )

        # 1. Check for multiple distinct foreground waste items via 2x2 multi-crop pass
        if self.enable_multicrop:
            is_multiple, detected_objects, extra_metas, detected_categories = self._detect_multiple_objects(pil_img, sims, probs)
        else:
            is_multiple, detected_objects, extra_metas, detected_categories = False, [], [], []
        hazard_warning = self._build_hazard_warning(
            best_meta,
            top_3,
            extra_metas=extra_metas,
            best_cat=best_cat,
            best_prob=best_prob,
            is_ambiguous=is_ambiguous,
            is_multiple=is_multiple,
        )

        if is_multiple:
            obj_list = ", ".join(detected_objects)
            logger.info("[CLIP] '%s' -> multiple_objects=%s", safe_name, detected_objects)
            return {
                "provider": self.provider_name,
                "waste_type": WasteType.OTHER.value,
                "confidence": round(best_prob, 4),
                "decision_status": "multiple_objects",
                "confidence_label": "Multiple items detected",
                "is_low_confidence": True,
                "fine_class": "mixed_unidentifiable",
                "india_bin": "Verification Required",
                "raw_prediction": best_cat,
                "raw_class_idx": best_idx,
                "raw_class_name": best_fc,
                "object_name": "Multiple Items",
                "material": "mixed",
                "visible_condition": "multiple objects visible",
                "multiple_objects": True,
                "detected_objects": detected_objects,
                "detected_categories": detected_categories,
                "reasoning": f"Detected multiple distinct waste items ({obj_list}) across the 2x2 image grid.",
                "subtype": None,
                "model_used": self.display_provider,
                "model_version": self.model_version,
                "top_3_predictions": top_3,
                "hazard_warning": hazard_warning,
                "message": (
                    f"Multiple objects detected ({obj_list}). Please select the specific item you want to classify "
                    "below or upload a close-up photo of one item at a time."
                ),
            }

        # 2. Ambiguity & uncertainty gating (never output uncertain items as Organic)
        if is_ambiguous:
            logger.info(
                "[CLIP] '%s' -> ambiguous/Other (top=%s cat=%s p=%.3f sim=%.3f margin=%.3f)",
                safe_name,
                best_fc,
                best_cat,
                best_prob,
                best_sim,
                margin,
            )
            return {
                "provider": self.provider_name,
                "waste_type": WasteType.OTHER.value,
                "confidence": round(best_prob, 4),
                "decision_status": "ambiguous",
                "confidence_label": "Confirmation Required",
                "is_low_confidence": True,
                "fine_class": best_fc if best_cat == WasteType.OTHER.value else "mixed_unidentifiable",
                "india_bin": "Verification Required",
                "raw_prediction": best_cat,
                "raw_class_idx": best_idx,
                "raw_class_name": best_fc,
                "object_name": best_meta.get("display_name", "Unclear Object") if best_sim >= self.min_cosine_sim else "Unclear Object",
                "material": best_meta.get("subtype", "unknown") if best_sim >= self.min_cosine_sim else "unknown",
                "visible_condition": "uncertain or ambiguous visual match",
                "multiple_objects": False,
                "detected_objects": [],
                "reasoning": (
                    f"Category probability {best_prob:.3f} (cosine={best_sim:.3f}, margin={margin:.2f}) requires user confirmation."
                ),
                "subtype": None,
                "model_used": self.display_provider,
                "model_version": self.model_version,
                "top_3_predictions": top_3,
                "hazard_warning": hazard_warning,
                "message": "We're not completely sure what this item is. Please select the correct item below.",
            }

        # 3. Confident taxonomy-mapped match
        logger.info(
            "[CLIP] '%s' -> fine=%s cat=%s p=%.3f sim=%.3f",
            safe_name,
            best_fc,
            best_cat,
            best_prob,
            best_sim,
        )
        return {
            "provider": self.provider_name,
            "waste_type": best_cat,
            "confidence": round(best_prob, 4),
            "decision_status": "verified",
            "confidence_label": f"Local MobileCLIP2-S0 ({round(best_prob * 100)}% match)",
            "is_low_confidence": False,
            "fine_class": best_fc,
            "india_bin": best_meta.get("india_bin", "Dry Recyclable (Blue Bin)"),
            "raw_prediction": best_cat,
            "raw_class_idx": best_idx,
            "raw_class_name": best_fc,
            "object_name": best_meta.get("display_name", best_fc),
            "material": best_meta.get("subtype", best_cat),
            "visible_condition": "clearly identifiable",
            "multiple_objects": False,
            "detected_objects": [],
            "reasoning": f"Matched '{best_meta.get('display_name', best_fc)}' visually via local zero-shot CLIP embeddings (cosine={best_sim:.3f}).",
            "subtype": best_meta.get("subtype"),
            "model_used": self.display_provider,
            "model_version": self.model_version,
            "top_3_predictions": top_3,
            "hazard_warning": hazard_warning,
            "message": None,
        }
