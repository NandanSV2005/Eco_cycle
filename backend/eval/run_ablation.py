#!/usr/bin/env python3
"""Run 5-way ablation on public test split + 5-fold CV, and val-only coverage/accuracy sweep."""
import json
import sys
from pathlib import Path
from typing import Dict, List

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.services.clip_classifier import (
    CANONICAL_CATEGORIES,
    LocalCLIPWasteClassifier,
)
from eval.evaluate import evaluate_split, is_rejected_prediction, wilson_ci
from ml.train_linear_probe import train_and_calibrate

EVAL_ROOT = BACKEND_DIR / "eval" / "eval_data"
REPORTS_DIR = BACKEND_DIR / "eval" / "reports"


def run_ablation() -> List[Dict]:
    train_dir = EVAL_ROOT / "train"
    val_dir = EVAL_ROOT / "val"
    test_dir = EVAL_ROOT / "test"
    tmp_probe = BACKEND_DIR / "app" / "models_ml" / "clip_linear_probe.npz"

    configs = [
        ("a_pre_aug", False, False, False),
        ("b_aug_only", True, False, False),
        ("c_aug_hardneg", True, True, False),
        ("d_full_multicrop_off", True, True, False),
        ("e_full_multicrop_on", True, True, True),
    ]

    results = []
    cached_probe_params = {}

    for tag, aug, hard, multicrop in configs:
        key = (aug, hard)
        if key not in cached_probe_params:
            print(f"\n>>> Training probe for {tag} (augment={aug}, hard_neg={hard})...")
            train_and_calibrate(
                train_dir=train_dir,
                val_dir=val_dir,
                output_probe_path=tmp_probe,
                augment_train=aug,
                use_hard_neg=hard,
            )
            cached_probe_params[key] = tmp_probe.read_bytes()
        else:
            tmp_probe.write_bytes(cached_probe_params[key])

        clf = LocalCLIPWasteClassifier(enable_multicrop=multicrop)
        res = evaluate_split(
            data_dir=test_dir,
            classifier=clf,
            tag=f"ablation_{tag}",
            output_dir=REPORTS_DIR,
            run_cv=(tag in ("a_pre_aug", "b_aug_only", "c_aug_hardneg")),
            eval_root=EVAL_ROOT,
        )
        results.append(res)

    (REPORTS_DIR / "ablation_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def val_coverage_accuracy_curve() -> List[Dict]:
    """Sweep global confidence threshold on val split ONLY (multicrop=False) to find >=90% acc @ >=85% cov."""
    val_dir = EVAL_ROOT / "val"
    clf = LocalCLIPWasteClassifier(enable_multicrop=False)

    # Collect raw predictions on val once
    samples = []
    for cat in CANONICAL_CATEGORIES:
        cdir = val_dir / cat
        if not cdir.exists():
            continue
        for p in sorted(cdir.iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                samples.append((p, cat))

    print("\n>>> Sweeping threshold on VAL split ONLY (n={}) with multicrop=False...".format(len(samples)))
    curve = []
    for t in [0.18, 0.22, 0.25, 0.28, 0.30, 0.32, 0.35, 0.38, 0.42]:
        clf.per_category_thresholds = {c: t for c in CANONICAL_CATEGORIES}
        clf.per_category_thresholds["Hazardous"] = max(0.18, t - 0.06)
        clf.per_category_thresholds["E-Waste"] = max(0.18, t - 0.06)
        clf.per_category_thresholds["Other"] = max(0.35, t)
        clf.confidence_threshold = t

        ans_c = 0
        ans_tot = 0
        for p, exp in samples:
            r = clf.classify(p, p.name)
            if is_rejected_prediction(r):
                continue
            ans_tot += 1
            if r["waste_type"] == exp:
                ans_c += 1

        cov = ans_tot / len(samples)
        acc = (ans_c / ans_tot) if ans_tot else 0.0
        e2e = ans_c / len(samples)
        curve.append({
            "threshold": t,
            "val_answered_acc": round(acc, 4),
            "val_coverage": round(cov, 4),
            "val_e2e_acc": round(e2e, 4),
            "ans_ci": list(wilson_ci(ans_c, ans_tot)),
            "cov_ci": list(wilson_ci(ans_tot, len(samples))),
        })
        print(
            f"  t={t:.2f} | val_ans_acc={acc*100:5.1f}% ({ans_c}/{ans_tot}) "
            f"| val_cov={cov*100:5.1f}% ({ans_tot}/{len(samples)}) | val_e2e={e2e*100:5.1f}%"
        )

    (REPORTS_DIR / "val_coverage_curve.json").write_text(json.dumps(curve, indent=2), encoding="utf-8")
    return curve


if __name__ == "__main__":
    run_ablation()
    val_coverage_accuracy_curve()
