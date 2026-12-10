#!/usr/bin/env python3
"""Evaluate LocalCLIPWasteClassifier with rigorous coverage, Wilson CIs, and 5-fold CV.

Key Guarantees:
- 'Confirmation Required' (low-confidence abstention) is NEVER counted as a category prediction.
- Reports:
  (a) Accuracy on answered images + 95% Wilson confidence interval
  (b) Coverage (% answered) + 95% Wilson CI
  (c) Per-class precision / recall / F1 on answered images
  (d) Rejection (abstention) rate per true class
  (e) 5-fold stratified cross-validation mean & std on train+val
"""
import argparse
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold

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

CATEGORIES = ["Organic", "Plastic", "Paper", "Glass", "Metal", "E-Waste", "Hazardous", "Other"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def wilson_ci(successes: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    """Compute 95% Wilson score confidence interval (lower, upper) in [0, 1]."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / float(total)
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (max(0.0, round(center - half, 4)), min(1.0, round(center + half, 4)))


def is_rejected_prediction(res: Dict) -> bool:
    """True if the classifier abstained ('Confirmation Required' / ambiguous / multiple_objects)."""
    return bool(
        res.get("is_low_confidence")
        or res.get("decision_status") in ("ambiguous", "multiple_objects")
        or res.get("confidence_label") == "Confirmation Required"
    )


def run_5fold_cv_on_train_val(
    clf: LocalCLIPWasteClassifier,
    eval_root: Path,
    blend_weight: float = 0.7,
    c_val: float = 10.0,
) -> Dict:
    """5-fold stratified CV on train+val using frozen embeddings + linear probe blending."""
    X_list: List[np.ndarray] = []
    y_list: List[int] = []

    for split_name in ("train", "val"):
        sdir = eval_root / split_name
        if not sdir.exists():
            continue
        for cat_idx, cat in enumerate(CANONICAL_CATEGORIES):
            cdir = sdir / cat
            if not cdir.exists():
                continue
            for p in sorted(cdir.iterdir()):
                if p.suffix.lower() in IMAGE_EXTS:
                    X_list.append(clf.encode_image_embedding(p))
                    y_list.append(cat_idx)

    if len(X_list) < 10:
        return {"folds": 0, "mean_accuracy": 0.0, "std_accuracy": 0.0, "wilson_95_ci": [0.0, 0.0]}

    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.array(y_list, dtype=np.int64)

    # Precompute zero-shot hierarchical category probs for each sample
    assert clf.text_embeddings is not None
    zs_probs = []
    for emb in X:
        sims = emb @ clf.text_embeddings.T
        fp = softmax_1d(sims * min(clf.logit_scale, 100.0), temperature=1.0)
        zs_probs.append(compute_hierarchical_category_probs(fp, clf.classes, clf.taxonomy_by_fine, CANONICAL_CATEGORIES))

    # Ensure n_splits <= min class count (fallback to min >= 2)
    _, counts = np.unique(y, return_counts=True)
    n_splits = min(5, max(2, int(np.min(counts))))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    fold_accs: List[float] = []
    total_correct = 0
    total_n = 0

    for train_idx, val_idx in skf.split(X, y):
        lr = LogisticRegression(C=c_val, max_iter=2000, class_weight="balanced", random_state=42)
        lr.fit(X[train_idx], y[train_idx])

        coef_full = np.zeros((len(CANONICAL_CATEGORIES), X.shape[1]), dtype=np.float32)
        intercept_full = np.full((len(CANONICAL_CATEGORIES),), -10.0, dtype=np.float32)
        for row_i, cls_idx in enumerate(lr.classes_):
            coef_full[int(cls_idx)] = lr.coef_[row_i].astype(np.float32)
            intercept_full[int(cls_idx)] = float(lr.intercept_[row_i])

        correct = 0
        for idx in val_idx:
            lp_p = compute_linear_probe_probs(X[idx], coef_full, intercept_full, CANONICAL_CATEGORIES, temperature=1.0)
            b_p = blend_category_probabilities(zs_probs[idx], lp_p, blend_weight=blend_weight)
            pred_cat = max(b_p.items(), key=lambda kv: kv[1])[0]
            if pred_cat == CANONICAL_CATEGORIES[int(y[idx])]:
                correct += 1
        fold_accs.append(correct / len(val_idx))
        total_correct += correct
        total_n += len(val_idx)

    mean_acc = float(statistics.mean(fold_accs))
    std_acc = float(statistics.stdev(fold_accs)) if len(fold_accs) > 1 else 0.0
    ci_low, ci_high = wilson_ci(total_correct, total_n)
    return {
        "folds": n_splits,
        "total_samples": total_n,
        "mean_accuracy": round(mean_acc, 4),
        "std_accuracy": round(std_acc, 4),
        "wilson_95_ci": [ci_low, ci_high],
        "fold_accuracies": [round(a, 4) for a in fold_accs],
    }


def evaluate_split(
    data_dir: Path,
    classifier: LocalCLIPWasteClassifier,
    tag: str = "eval",
    output_dir: Path = Path(__file__).resolve().parent / "reports",
    run_cv: bool = False,
    eval_root: Optional[Path] = None,
) -> Dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    y_true_ans: List[str] = []
    y_pred_ans: List[str] = []
    latencies_ms: List[float] = []
    errors: List[Dict] = []

    class_total: Dict[str, int] = defaultdict(int)
    class_rejected: Dict[str, int] = defaultdict(int)

    samples: List[Tuple[Path, str]] = []
    for cat in CATEGORIES:
        cdir = data_dir / cat
        if not cdir.exists():
            continue
        for p in sorted(cdir.iterdir()):
            if p.suffix.lower() in IMAGE_EXTS:
                samples.append((p, cat))

    if not samples:
        raise RuntimeError(f"No images found under {data_dir}")

    for path, expected in samples:
        t0 = time.perf_counter()
        res = classifier.classify(path, original_filename=path.name)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        class_total[expected] += 1
        if is_rejected_prediction(res):
            class_rejected[expected] += 1
            continue

        predicted = res.get("waste_type", "Other")
        conf = float(res.get("confidence", 0.0))
        y_true_ans.append(expected)
        y_pred_ans.append(predicted)

        if predicted != expected:
            errors.append({
                "file": str(path.relative_to(data_dir)),
                "expected": expected,
                "predicted": predicted,
                "confidence": round(conf, 4),
                "fine_class": res.get("fine_class"),
                "decision_status": res.get("decision_status"),
            })

    total_samples = len(samples)
    answered_count = len(y_true_ans)
    answered_correct = sum(1 for t, p in zip(y_true_ans, y_pred_ans) if t == p)

    coverage = answered_count / total_samples
    cov_ci = wilson_ci(answered_count, total_samples)

    answered_accuracy = (answered_correct / answered_count) if answered_count > 0 else 0.0
    ans_ci = wilson_ci(answered_correct, answered_count)

    e2e_accuracy = (answered_correct / total_samples) if total_samples > 0 else 0.0
    e2e_ci = wilson_ci(answered_correct, total_samples)

    mean_ms = statistics.mean(latencies_ms)
    p95_ms = float(np.percentile(latencies_ms, 95))

    present_labels = [c for c in CATEGORIES if c in set(y_true_ans) or c in set(y_pred_ans)]
    cls_report = (
        classification_report(
            y_true_ans,
            y_pred_ans,
            labels=present_labels,
            output_dict=True,
            zero_division=0,
        )
        if answered_count > 0
        else {}
    )

    cm_path = output_dir / f"confusion_matrix_{tag}.png"
    if answered_count > 0 and present_labels:
        cm = confusion_matrix(y_true_ans, y_pred_ans, labels=present_labels)
        fig, ax = plt.subplots(figsize=(9, 7.5))
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax)
        ax.set(
            xticks=np.arange(len(present_labels)),
            yticks=np.arange(len(present_labels)),
            xticklabels=present_labels,
            yticklabels=present_labels,
            ylabel="True Category",
            xlabel="Predicted Category (Answered Only)",
            title=f"EcoCycle ({tag}) — Answered Acc: {answered_accuracy*100:.1f}% | Cov: {coverage*100:.1f}%",
        )
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
        thresh = cm.max() / 2.0 if cm.size else 0.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=9,
                )
        fig.tight_layout()
        fig.savefig(cm_path, dpi=150)
        plt.close(fig)

    errors_sorted = sorted(errors, key=lambda x: x["confidence"], reverse=True)[:20]

    per_class_metrics = {}
    for cat in CATEGORIES:
        tot_c = class_total.get(cat, 0)
        rej_c = class_rejected.get(cat, 0)
        if tot_c == 0 and cat not in cls_report:
            continue
        rep_c = cls_report.get(cat, {})
        per_class_metrics[cat] = {
            "precision_answered": round(float(rep_c.get("precision", 0.0)), 4),
            "recall_answered": round(float(rep_c.get("recall", 0.0)), 4),
            "f1_answered": round(float(rep_c.get("f1-score", 0.0)), 4),
            "answered_support": int(rep_c.get("support", 0)),
            "total_support": tot_c,
            "rejection_rate": round((rej_c / tot_c) if tot_c > 0 else 0.0, 4),
        }

    cv_summary = None
    if run_cv and eval_root is not None:
        cv_summary = run_5fold_cv_on_train_val(classifier, eval_root)

    summary = {
        "tag": tag,
        "data_dir": str(data_dir),
        "total_samples": total_samples,
        "answered_samples": answered_count,
        "answered_correct": answered_correct,
        "e2e_accuracy": round(e2e_accuracy, 4),
        "e2e_accuracy_wilson_95_ci": list(e2e_ci),
        "coverage": round(coverage, 4),
        "coverage_wilson_95_ci": list(cov_ci),
        "answered_accuracy": round(answered_accuracy, 4),
        "answered_accuracy_wilson_95_ci": list(ans_ci),
        "mean_latency_ms": round(mean_ms, 2),
        "p95_latency_ms": round(p95_ms, 2),
        "per_class": per_class_metrics,
        "top_20_confident_errors": errors_sorted,
        "cv_5fold": cv_summary,
        "confusion_matrix_path": str(cm_path),
    }

    report_path = output_dir / f"report_{tag}.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== Evaluation [{tag}] ({total_samples} samples) ===")
    print(
        f"End-to-End Correct: {e2e_accuracy*100:.2f}% ({answered_correct}/{total_samples}) "
        f"[95% Wilson CI: {e2e_ci[0]*100:.1f}%–{e2e_ci[1]*100:.1f}%]"
    )
    print(
        f"Answered Accuracy : {answered_accuracy*100:.2f}% ({answered_correct}/{answered_count}) "
        f"[95% Wilson CI: {ans_ci[0]*100:.1f}%–{ans_ci[1]*100:.1f}%]"
    )
    print(
        f"Coverage          : {coverage*100:.2f}% ({answered_count}/{total_samples}) "
        f"[95% Wilson CI: {cov_ci[0]*100:.1f}%–{cov_ci[1]*100:.1f}%]"
    )
    print(f"Mean Latency      : {mean_ms:.2f} ms/image (p95: {p95_ms:.2f} ms)")
    if cv_summary:
        print(
            f"{cv_summary['folds']}-Fold CV (train+val, n={cv_summary['total_samples']}): "
            f"{cv_summary['mean_accuracy']*100:.2f}% ± {cv_summary['std_accuracy']*100:.2f}% "
            f"[95% Wilson CI: {cv_summary['wilson_95_ci'][0]*100:.1f}%–{cv_summary['wilson_95_ci'][1]*100:.1f}%]"
        )

    print("\nPer-Class Metrics (on Answered Images) & Rejection Rate:")
    print(f"{'Category':<12} {'Prec':>7} {'Recall':>7} {'F1':>7} {'RejRate':>8} {'Ans/Tot':>9}")
    print("-" * 58)
    for cat, m in per_class_metrics.items():
        print(
            f"{cat:<12} {m['precision_answered']*100:>6.1f}% {m['recall_answered']*100:>6.1f}% "
            f"{m['f1_answered']*100:>6.1f}% {m['rejection_rate']*100:>7.1f}% "
            f"{m['answered_support']:>4}/{m['total_support']:<4}"
        )

    print(f"\nTop {len(errors_sorted)} Most Confidently Wrong Answered Predictions:")
    for idx, err in enumerate(errors_sorted, 1):
        print(
            f"  {idx:>2}. [{err['confidence']*100:5.1f}%] true={err['expected']:<10} pred={err['predicted']:<10} "
            f"({err['fine_class']}) — {err['file']}"
        )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LocalCLIPWasteClassifier on labelled split")
    parser.add_argument("--split", default="test", choices=["train", "val", "test", "dev_fixtures_test", "real_photos_test"])
    parser.add_argument("--tag", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--text-embeddings", default=None, help="Optional path to custom clip_text_embeddings.npy to compare")
    parser.add_argument("--no-multicrop", action="store_true", help="Disable 2x2 multi-crop disagreement gate")
    parser.add_argument("--cv", action="store_true", help="Also run 5-fold stratified CV on train+val")
    args = parser.parse_args()

    eval_root = Path(__file__).resolve().parent / "eval_data"
    data_dir = Path(args.data_dir) if args.data_dir else (eval_root / args.split)
    tag = args.tag or f"{args.split}"

    clf = LocalCLIPWasteClassifier(
        embeddings_path=Path(args.text_embeddings) if args.text_embeddings else None,
        enable_multicrop=False if args.no_multicrop else None,
    )
    evaluate_split(data_dir=data_dir, classifier=clf, tag=tag, run_cv=args.cv, eval_root=eval_root)


if __name__ == "__main__":
    main()
