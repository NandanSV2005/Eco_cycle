#!/usr/bin/env python3
"""Train & calibrate a lightweight numpy-only Linear Probe on frozen MobileCLIP2-S0 embeddings.

Features:
1. Leakage guard: asserts train/val/extra dirs never overlap eval_data/real_world_test or fixtures.
2. Phone-photo augmentation during probe training (random crop, brightness/color jitter, Gaussian blur).
3. Hard-negative mining & sample weighting for previously confused items (plastic bottles, metal scrap,
   smartphones, medical gloves, spray cans, and Organic).
4. Temperature scaling (scipy.optimize.minimize), zero-shot/probe blend tuning, and per-category thresholds.
5. Exports numpy-only weights to backend/app/models_ml/clip_linear_probe.npz.
"""
import argparse
import datetime as dt
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.services.clip_classifier import (
    CANONICAL_CATEGORIES,
    LocalCLIPWasteClassifier,
    blend_category_probabilities,
    compute_hierarchical_category_probs,
    compute_linear_probe_probs,
    softmax_1d,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
HARD_KEYWORDS = ("plastic_bottle", "construction_scrap", "smartphone", "medical_gloves", "spray_cans", "food101")


def _collect_hashes(directory: Path) -> Set[str]:
    hashes: Set[str] = set()
    if not directory.exists():
        return hashes
    for p in directory.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            hashes.add(hashlib.sha256(p.read_bytes()).hexdigest())
    return hashes


def assert_no_real_world_leakage(dirs_to_check: List[Optional[Path]]) -> None:
    """Enforce that dev_fixtures_test, real_photos_test, and fixtures are never used in train or val."""
    dev_dir = (BACKEND_DIR / "eval" / "eval_data" / "dev_fixtures_test").resolve()
    rp_dir = (BACKEND_DIR / "eval" / "eval_data" / "real_photos_test").resolve()
    fixtures_dir = (BACKEND_DIR / "tests" / "fixtures" / "images").resolve()
    protected_hashes = _collect_hashes(dev_dir) | _collect_hashes(rp_dir) | _collect_hashes(fixtures_dir)

    for d in dirs_to_check:
        if d is None or not d.exists():
            continue
        resolved = d.resolve()
        for protected in (dev_dir, rp_dir, fixtures_dir):
            assert resolved != protected and protected not in resolved.parents, (
                f"Data leakage detected: {resolved} overlaps protected split {protected.name}!"
            )
        for p in resolved.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                sha = hashlib.sha256(p.read_bytes()).hexdigest()
                assert sha not in protected_hashes, (
                    f"Data leakage detected: {p} matches a frozen/fixture image hash!"
                )


def augment_pil_views(pil_img: Image.Image, rng: random.Random) -> List[Image.Image]:
    """Generate phone-photo augmentations (random crop, brightness/color jitter, mild blur)."""
    base = ImageOps.exif_transpose(pil_img).convert("RGB")
    w, h = base.size
    views: List[Image.Image] = []

    # 1. Random crop (78% - 92% scale)
    scale = rng.uniform(0.78, 0.92)
    cw, ch = max(16, int(w * scale)), max(16, int(h * scale))
    x0 = rng.randint(0, max(0, w - cw))
    y0 = rng.randint(0, max(0, h - ch))
    views.append(base.crop((x0, y0, x0 + cw, y0 + ch)))

    # 2. Brightness + contrast + color jitter
    jit = ImageEnhance.Brightness(base).enhance(rng.uniform(0.80, 1.22))
    jit = ImageEnhance.Contrast(jit).enhance(rng.uniform(0.85, 1.20))
    jit = ImageEnhance.Color(jit).enhance(rng.uniform(0.82, 1.20))
    views.append(jit)

    # 3. Mild motion/focus blur + slight brightness shift
    blurred = base.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.6, 1.1)))
    blurred = ImageEnhance.Brightness(blurred).enhance(rng.uniform(0.90, 1.10))
    views.append(blurred)

    return views


def load_embeddings_for_dir(
    clf: LocalCLIPWasteClassifier,
    root_dir: Path,
    extra_dir: Optional[Path] = None,
    augment: bool = False,
    use_hard_neg: bool = True,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    embs: List[np.ndarray] = []
    labels: List[int] = []
    weights: List[float] = []
    files: List[str] = []
    rng = random.Random(seed)

    dirs_to_scan = [root_dir]
    if extra_dir and extra_dir.exists():
        dirs_to_scan.append(extra_dir)

    for base in dirs_to_scan:
        for cat_idx, cat in enumerate(CANONICAL_CATEGORIES):
            cdir = base / cat
            if not cdir.exists():
                continue
            for p in sorted(cdir.iterdir()):
                if p.suffix.lower() not in IMAGE_EXTS:
                    continue
                try:
                    is_hard = use_hard_neg and any(kw in p.name.lower() for kw in HARD_KEYWORDS)
                    base_w = 1.4 if is_hard else 1.0

                    # Original (with TTA)
                    embs.append(clf.encode_image_embedding(p))
                    labels.append(cat_idx)
                    weights.append(base_w)
                    files.append(str(p))

                    if augment:
                        with Image.open(p) as raw_im:
                            aug_views = augment_pil_views(raw_im, rng)
                        for av in aug_views:
                            embs.append(clf.encode_image_embedding(av, enable_tta=False))
                            labels.append(cat_idx)
                            weights.append(base_w * 0.65)
                            files.append(f"{p}#aug")
                except Exception as exc:
                    print(f"Skipping unreadable image {p}: {exc}")

    if not embs:
        raise RuntimeError(f"No valid images found under {root_dir}")
    return (
        np.stack(embs, axis=0).astype(np.float32),
        np.array(labels, dtype=np.int64),
        np.array(weights, dtype=np.float32),
        files,
    )


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit scalar temperature T > 0 minimizing NLL on validation logits."""
    def nll(params):
        t = max(float(params[0]), 0.05)
        scaled = logits / t
        scaled = scaled - np.max(scaled, axis=1, keepdims=True)
        exp_l = np.exp(scaled)
        probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
        p_true = np.clip(probs[np.arange(len(y_true)), y_true], 1e-7, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize(nll, x0=[1.0], bounds=[(0.2, 5.0)], method="L-BFGS-B")
    return float(round(float(res.x[0]), 4))


def tune_per_category_thresholds(
    blended_probs: np.ndarray,
    y_val: np.ndarray,
) -> Dict[str, float]:
    """Choose per-category thresholds on val, biasing Hazardous and E-Waste for high recall."""
    thresholds: Dict[str, float] = {}
    for idx, cat in enumerate(CANONICAL_CATEGORIES):
        if cat == "Other":
            thresholds[cat] = 0.40
            continue
        if cat in ("Hazardous", "E-Waste"):
            candidates = [0.22, 0.25, 0.28, 0.30, 0.34]
            min_recall = 0.85
        else:
            candidates = [0.30, 0.34, 0.38, 0.42, 0.46]
            min_recall = 0.70

        best_t = candidates[1]
        best_score = -1.0
        cat_mask = y_val == idx
        if not np.any(cat_mask):
            thresholds[cat] = 0.28 if cat in ("Hazardous", "E-Waste") else 0.36
            continue

        preds_top = np.argmax(blended_probs, axis=1)
        for t in candidates:
            accepted_correct = np.sum((preds_top == idx) & cat_mask & (blended_probs[:, idx] >= t))
            accepted_wrong = np.sum((preds_top == idx) & (~cat_mask) & (blended_probs[:, idx] >= t))
            recall = accepted_correct / max(1, int(np.sum(cat_mask)))
            prec = accepted_correct / max(1, int(accepted_correct + accepted_wrong))
            f1 = (2 * prec * recall / (prec + recall)) if (prec + recall) > 0 else 0.0
            score = f1 + (0.15 if recall >= min_recall else 0.0)
            if score > best_score:
                best_score = score
                best_t = t
        thresholds[cat] = float(best_t)
    return thresholds


def train_and_calibrate(
    train_dir: Path,
    val_dir: Path,
    output_probe_path: Path,
    extra_train_dir: Optional[Path] = None,
    version_tag: Optional[str] = None,
    augment_train: bool = True,
    use_hard_neg: bool = True,
) -> Dict:
    assert_no_real_world_leakage([train_dir, val_dir, extra_train_dir])

    clf = LocalCLIPWasteClassifier(enable_tta=True)
    clf.probe_blend_weight = 0.0
    clf.temperature = 1.0

    print(f"Extracting train embeddings from {train_dir} (augment={augment_train}, hard_neg={use_hard_neg})...")
    X_train, y_train, w_train, _ = load_embeddings_for_dir(
        clf, train_dir, extra_dir=extra_train_dir, augment=augment_train, use_hard_neg=use_hard_neg
    )
    print(f"Extracting val embeddings from {val_dir} (clean, no augmentation)...")
    X_val, y_val, _, _ = load_embeddings_for_dir(clf, val_dir, augment=False)

    present_classes = sorted(set(y_train.tolist()))
    if len(present_classes) < 2:
        raise RuntimeError("Need at least 2 classes in training set to fit linear probe.")

    # 1. Tune C on validation log-loss + accuracy with initial sample weights
    best_model = None
    best_c = 1.0
    best_val_score = -1.0
    for c_val in (0.1, 0.5, 1.0, 2.0, 5.0, 10.0):
        lr = LogisticRegression(
            C=c_val,
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        )
        lr.fit(X_train, y_train, sample_weight=w_train)
        val_acc = float(np.mean(lr.predict(X_val) == y_val))
        val_probs_raw = lr.predict_proba(X_val)
        val_ll = float(log_loss(y_val, val_probs_raw, labels=lr.classes_))
        score = val_acc - 0.05 * val_ll
        if score > best_val_score:
            best_val_score = score
            best_c = c_val
            best_model = lr

    assert best_model is not None

    # 2. Hard-negative mining pass on training set: upweight misclassified or low-margin train items
    hard_mined_count = 0
    if use_hard_neg:
        train_probs = best_model.predict_proba(X_train)
        cls_to_col = {int(c): idx for idx, c in enumerate(best_model.classes_)}
        hard_weights = w_train.copy()
        for i, yt in enumerate(y_train):
            col = cls_to_col.get(int(yt))
            p_true = float(train_probs[i, col]) if col is not None else 0.0
            if p_true < 0.55:
                hard_weights[i] *= 1.5
                hard_mined_count += 1

        lr_refined = LogisticRegression(
            C=best_c,
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        )
        lr_refined.fit(X_train, y_train, sample_weight=hard_weights)
        if float(np.mean(lr_refined.predict(X_val) == y_val)) >= float(np.mean(best_model.predict(X_val) == y_val)):
            best_model = lr_refined

    # Expand coef/intercept to full 8 CANONICAL_CATEGORIES order
    coef_full = np.zeros((len(CANONICAL_CATEGORIES), X_train.shape[1]), dtype=np.float32)
    intercept_full = np.full((len(CANONICAL_CATEGORIES),), -10.0, dtype=np.float32)
    for row_i, cls_idx in enumerate(best_model.classes_):
        coef_full[int(cls_idx)] = best_model.coef_[row_i].astype(np.float32)
        intercept_full[int(cls_idx)] = float(best_model.intercept_[row_i])

    # 3. Fit temperature scaling on val for linear probe
    lp_val_logits = X_val @ coef_full.T + intercept_full
    t_lp = fit_temperature(lp_val_logits, y_val)

    # 4. Compute zero-shot hierarchical val probs & tune blend_weight
    assert clf.text_embeddings is not None
    zs_val_probs_list = []
    for emb in X_val:
        sims = emb @ clf.text_embeddings.T
        fine_p = softmax_1d(sims * min(clf.logit_scale, 100.0), temperature=1.0)
        cat_p = compute_hierarchical_category_probs(fine_p, clf.classes, clf.taxonomy_by_fine, CANONICAL_CATEGORIES)
        zs_val_probs_list.append(cat_p)

    best_alpha = 0.5
    best_blend_acc = -1.0
    best_blend_ll = 1e9
    # Keep at least 30% zero-shot weight so unseen real-world items retain zero-shot generalization
    for alpha in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        blended_mat = []
        for i, emb in enumerate(X_val):
            lp_p = compute_linear_probe_probs(emb, coef_full, intercept_full, CANONICAL_CATEGORIES, temperature=t_lp)
            b_p = blend_category_probabilities(zs_val_probs_list[i], lp_p, blend_weight=alpha)
            blended_mat.append([b_p[c] for c in CANONICAL_CATEGORIES])
        b_arr = np.array(blended_mat, dtype=np.float32)
        acc = float(np.mean(np.argmax(b_arr, axis=1) == y_val))
        ll = float(log_loss(y_val, np.clip(b_arr, 1e-6, 1.0), labels=list(range(len(CANONICAL_CATEGORIES)))))
        if (acc > best_blend_acc) or (abs(acc - best_blend_acc) < 1e-6 and ll < best_blend_ll):
            best_blend_acc = acc
            best_blend_ll = ll
            best_alpha = alpha

    final_val_mat = []
    for i, emb in enumerate(X_val):
        lp_p = compute_linear_probe_probs(emb, coef_full, intercept_full, CANONICAL_CATEGORIES, temperature=t_lp)
        b_p = blend_category_probabilities(zs_val_probs_list[i], lp_p, blend_weight=best_alpha)
        final_val_mat.append([b_p[c] for c in CANONICAL_CATEGORIES])
    final_val_arr = np.array(final_val_mat, dtype=np.float32)

    per_cat_thresholds = tune_per_category_thresholds(final_val_arr, y_val)

    output_probe_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(output_probe_path),
        coef=coef_full,
        intercept=intercept_full,
        categories=np.array(CANONICAL_CATEGORIES),
        blend_weight=np.array([best_alpha], dtype=np.float32),
        temperature=np.array([t_lp], dtype=np.float32),
    )
    if version_tag:
        versioned_path = output_probe_path.parent / f"clip_linear_probe_{version_tag}.npz"
        np.savez(
            str(versioned_path),
            coef=coef_full,
            intercept=intercept_full,
            categories=np.array(CANONICAL_CATEGORIES),
            blend_weight=np.array([best_alpha], dtype=np.float32),
            temperature=np.array([t_lp], dtype=np.float32),
        )

    card_path = BACKEND_DIR / "app" / "models_ml" / "clip_model_card.json"
    card = json.loads(card_path.read_text(encoding="utf-8"))
    card["model_version"] = "ecocycle-mobileclip2-s0-v1.2.0" if not version_tag else f"ecocycle-mobileclip2-s0-{version_tag}"
    card["linear_probe_filename"] = output_probe_path.name
    card["probe_blend_weight"] = best_alpha
    card["probe_temperature"] = t_lp
    card["thresholds"]["cross_category_margin"] = 0.04
    card["thresholds"]["per_category"] = per_cat_thresholds
    card["calibrated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    card_path.write_text(json.dumps(card, indent=2), encoding="utf-8")

    summary = {
        "train_embeddings": int(len(y_train)),
        "val_samples": int(len(y_val)),
        "hard_mined_upweighted": hard_mined_count,
        "best_C": best_c,
        "probe_temperature": t_lp,
        "blend_weight": best_alpha,
        "val_blended_accuracy": round(best_blend_acc, 4),
        "per_category_thresholds": per_cat_thresholds,
        "probe_path": str(output_probe_path),
    }
    print("\nLinear Probe Training & Calibration Complete:")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & calibrate MobileCLIP2-S0 linear probe")
    parser.add_argument("--train-dir", default="eval/eval_data/train")
    parser.add_argument("--val-dir", default="eval/eval_data/val")
    parser.add_argument("--extra-train-dir", default=None)
    parser.add_argument("--output", default="app/models_ml/clip_linear_probe.npz")
    parser.add_argument("--version-tag", default=None)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--no-hard-neg", action="store_true")
    args = parser.parse_args()

    train_and_calibrate(
        train_dir=(BACKEND_DIR / args.train_dir) if not Path(args.train_dir).is_absolute() else Path(args.train_dir),
        val_dir=(BACKEND_DIR / args.val_dir) if not Path(args.val_dir).is_absolute() else Path(args.val_dir),
        output_probe_path=(BACKEND_DIR / args.output) if not Path(args.output).is_absolute() else Path(args.output),
        extra_train_dir=(BACKEND_DIR / args.extra_train_dir) if args.extra_train_dir else None,
        version_tag=args.version_tag,
        augment_train=not args.no_augment,
        use_hard_neg=not args.no_hard_neg,
    )


if __name__ == "__main__":
    main()
