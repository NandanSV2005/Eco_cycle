#!/usr/bin/env python3
"""Train & calibrate a lightweight numpy-only Linear Probe on frozen MobileCLIP2-S0 embeddings.

Steps:
1. Extract 512-dim L2-normalized image embeddings (with TTA) for train and val splits
   (plus optional feedback_export directory).
2. Train scikit-learn LogisticRegression over the 8 canonical categories, tuning C on val.
3. Fit temperature scaling (T_zs, T_lp) on val logits via scipy.optimize.minimize.
4. Tune blend_weight between zero-shot hierarchical probabilities and linear probe on val.
5. Select per-category confidence thresholds from val (biasing Hazardous & E-Waste for high recall).
6. Export weights to backend/app/models_ml/clip_linear_probe.npz (numpy-only inference!)
   and update backend/app/models_ml/clip_model_card.json.
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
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


def load_embeddings_for_dir(
    clf: LocalCLIPWasteClassifier,
    root_dir: Path,
    extra_dir: Optional[Path] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    embs: List[np.ndarray] = []
    labels: List[int] = []
    files: List[str] = []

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
                    emb = clf.encode_image_embedding(p)
                    embs.append(emb)
                    labels.append(cat_idx)
                    files.append(str(p))
                except Exception as exc:
                    print(f"Skipping unreadable image {p}: {exc}")

    if not embs:
        raise RuntimeError(f"No valid images found under {root_dir}")
    return np.stack(embs, axis=0).astype(np.float32), np.array(labels, dtype=np.int64), files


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
            # Bias safety-critical classes toward higher recall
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
) -> Dict:
    clf = LocalCLIPWasteClassifier(enable_tta=True)
    # Force pure zero-shot during feature extraction
    clf.probe_blend_weight = 0.0
    clf.temperature = 1.0

    print(f"Extracting train embeddings from {train_dir}...")
    X_train, y_train, _ = load_embeddings_for_dir(clf, train_dir, extra_dir=extra_train_dir)
    print(f"Extracting val embeddings from {val_dir}...")
    X_val, y_val, _ = load_embeddings_for_dir(clf, val_dir)

    present_classes = sorted(set(y_train.tolist()))
    if len(present_classes) < 2:
        raise RuntimeError("Need at least 2 classes in training set to fit linear probe.")

    # 1. Tune C on validation log-loss + accuracy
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
        lr.fit(X_train, y_train)
        val_acc = float(np.mean(lr.predict(X_val) == y_val))
        val_probs_raw = lr.predict_proba(X_val)
        val_ll = float(log_loss(y_val, val_probs_raw, labels=lr.classes_))
        score = val_acc - 0.05 * val_ll
        if score > best_val_score:
            best_val_score = score
            best_c = c_val
            best_model = lr

    assert best_model is not None
    # Expand coef/intercept to full 8 CANONICAL_CATEGORIES order
    coef_full = np.zeros((len(CANONICAL_CATEGORIES), X_train.shape[1]), dtype=np.float32)
    intercept_full = np.full((len(CANONICAL_CATEGORIES),), -10.0, dtype=np.float32)
    for row_i, cls_idx in enumerate(best_model.classes_):
        coef_full[int(cls_idx)] = best_model.coef_[row_i].astype(np.float32)
        intercept_full[int(cls_idx)] = float(best_model.intercept_[row_i])

    # 2. Fit temperature scaling on val for linear probe
    lp_val_logits = X_val @ coef_full.T + intercept_full
    t_lp = fit_temperature(lp_val_logits, y_val)

    # 3. Compute zero-shot hierarchical val probs & tune blend_weight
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
    for alpha in [round(x * 0.1, 1) for x in range(11)]:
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

    # Compute final blended val matrix for threshold tuning
    final_val_mat = []
    for i, emb in enumerate(X_val):
        lp_p = compute_linear_probe_probs(emb, coef_full, intercept_full, CANONICAL_CATEGORIES, temperature=t_lp)
        b_p = blend_category_probabilities(zs_val_probs_list[i], lp_p, blend_weight=best_alpha)
        final_val_mat.append([b_p[c] for c in CANONICAL_CATEGORIES])
    final_val_arr = np.array(final_val_mat, dtype=np.float32)

    per_cat_thresholds = tune_per_category_thresholds(final_val_arr, y_val)

    # 4. Save numpy-only .npz weights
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

    # 5. Update clip_model_card.json thresholds & metadata
    card_path = BACKEND_DIR / "app" / "models_ml" / "clip_model_card.json"
    card = json.loads(card_path.read_text(encoding="utf-8"))
    card["model_version"] = f"ecocycle-mobileclip2-s0-v1.1.0" if not version_tag else f"ecocycle-mobileclip2-s0-{version_tag}"
    card["linear_probe_filename"] = output_probe_path.name
    card["probe_blend_weight"] = best_alpha
    card["probe_temperature"] = t_lp
    card["thresholds"]["cross_category_margin"] = 0.08
    card["thresholds"]["per_category"] = per_cat_thresholds
    card["calibrated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    card_path.write_text(json.dumps(card, indent=2), encoding="utf-8")

    summary = {
        "train_samples": int(len(y_train)),
        "val_samples": int(len(y_val)),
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
    args = parser.parse_args()

    train_and_calibrate(
        train_dir=(BACKEND_DIR / args.train_dir) if not Path(args.train_dir).is_absolute() else Path(args.train_dir),
        val_dir=(BACKEND_DIR / args.val_dir) if not Path(args.val_dir).is_absolute() else Path(args.val_dir),
        output_probe_path=(BACKEND_DIR / args.output) if not Path(args.output).is_absolute() else Path(args.output),
        extra_train_dir=(BACKEND_DIR / args.extra_train_dir) if args.extra_train_dir else None,
        version_tag=args.version_tag,
    )


if __name__ == "__main__":
    main()
