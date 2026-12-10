#!/usr/bin/env python3
"""Evaluate LocalCLIPWasteClassifier on a labelled eval_data/<split>/<category>/*.jpg folder.

Outputs:
- Overall accuracy and mean CPU latency (ms/image)
- Per-class Precision, Recall, F1, and Support
- Confusion matrix PNG
- Top-20 most confidently wrong predictions
- Machine-readable JSON report
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.services.clip_classifier import LocalCLIPWasteClassifier

CATEGORIES = ["Organic", "Plastic", "Paper", "Glass", "Metal", "E-Waste", "Hazardous", "Other"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def evaluate_split(
    data_dir: Path,
    classifier: LocalCLIPWasteClassifier,
    tag: str = "eval",
    output_dir: Path = Path(__file__).resolve().parent / "reports",
) -> Dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    y_true: List[str] = []
    y_pred: List[str] = []
    latencies_ms: List[float] = []
    errors: List[Dict] = []

    samples: List[tuple[Path, str]] = []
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

        predicted = res.get("waste_type", "Other")
        conf = float(res.get("confidence", 0.0))
        y_true.append(expected)
        y_pred.append(predicted)

        if predicted != expected:
            errors.append({
                "file": str(path.relative_to(data_dir)),
                "expected": expected,
                "predicted": predicted,
                "confidence": round(conf, 4),
                "fine_class": res.get("fine_class"),
                "decision_status": res.get("decision_status"),
            })

    accuracy = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)
    mean_ms = statistics.mean(latencies_ms)
    p95_ms = float(np.percentile(latencies_ms, 95))

    present_labels = [c for c in CATEGORIES if c in set(y_true) or c in set(y_pred)]
    cls_report = classification_report(
        y_true,
        y_pred,
        labels=present_labels,
        output_dict=True,
        zero_division=0,
    )

    # Save confusion matrix PNG
    cm = confusion_matrix(y_true, y_pred, labels=present_labels)
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(present_labels)),
        yticks=np.arange(len(present_labels)),
        xticklabels=present_labels,
        yticklabels=present_labels,
        ylabel="True Category",
        xlabel="Predicted Category",
        title=f"EcoCycle Waste Classifier Confusion Matrix ({tag}) — Acc: {accuracy*100:.1f}%",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
            )
    fig.tight_layout()
    cm_path = output_dir / f"confusion_matrix_{tag}.png"
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)

    errors_sorted = sorted(errors, key=lambda x: x["confidence"], reverse=True)[:20]

    summary = {
        "tag": tag,
        "data_dir": str(data_dir),
        "total_samples": len(y_true),
        "accuracy": round(accuracy, 4),
        "mean_latency_ms": round(mean_ms, 2),
        "p95_latency_ms": round(p95_ms, 2),
        "per_class": {
            lbl: {
                "precision": round(float(cls_report[lbl]["precision"]), 4),
                "recall": round(float(cls_report[lbl]["recall"]), 4),
                "f1": round(float(cls_report[lbl]["f1-score"]), 4),
                "support": int(cls_report[lbl]["support"]),
            }
            for lbl in present_labels
        },
        "top_20_confident_errors": errors_sorted,
        "confusion_matrix_path": str(cm_path),
    }

    report_path = output_dir / f"report_{tag}.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== Evaluation [{tag}] ({len(y_true)} samples) ===")
    print(f"Overall Accuracy : {accuracy*100:.2f}% ({sum(1 for t, p in zip(y_true, y_pred) if t == p)}/{len(y_true)})")
    print(f"Mean Latency     : {mean_ms:.2f} ms/image (p95: {p95_ms:.2f} ms)")
    print(f"Confusion Matrix : {cm_path}")
    print("\nPer-Class Metrics:")
    print(f"{'Category':<12} {'Prec':>7} {'Recall':>7} {'F1':>7} {'Support':>8}")
    print("-" * 46)
    for lbl in present_labels:
        m = summary["per_class"][lbl]
        print(f"{lbl:<12} {m['precision']*100:>6.1f}% {m['recall']*100:>6.1f}% {m['f1']*100:>6.1f}% {m['support']:>8}")

    print(f"\nTop {len(errors_sorted)} Most Confidently Wrong Predictions:")
    for idx, err in enumerate(errors_sorted, 1):
        print(
            f"  {idx:>2}. [{err['confidence']*100:5.1f}%] true={err['expected']:<10} pred={err['predicted']:<10} "
            f"({err['fine_class']}) — {err['file']}"
        )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LocalCLIPWasteClassifier on labelled split")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--tag", default=None)
    parser.add_argument("--data-dir", default=None)
    args = parser.parse_args()

    eval_root = Path(__file__).resolve().parent / "eval_data"
    data_dir = Path(args.data_dir) if args.data_dir else (eval_root / args.split)
    tag = args.tag or f"{args.split}"

    clf = LocalCLIPWasteClassifier()
    evaluate_split(data_dir=data_dir, classifier=clf, tag=tag)


if __name__ == "__main__":
    main()
