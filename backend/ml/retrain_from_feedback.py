#!/usr/bin/env python3
"""Export user corrections from the DB and retrain the versioned Linear Probe.

Usage:
    cd backend
    python ml/retrain_from_feedback.py
    python ml/retrain_from_feedback.py --include-pending
"""
import argparse
import datetime as dt
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from ml.export_feedback import export_approved_feedback
from ml.train_linear_probe import train_and_calibrate


def main() -> None:
    parser = argparse.ArgumentParser(description="Export feedback corrections and retrain versioned linear probe")
    parser.add_argument("--feedback-dir", default="ml/data/feedback_export")
    parser.add_argument("--train-dir", default="eval/eval_data/train")
    parser.add_argument("--val-dir", default="eval/eval_data/val")
    parser.add_argument("--include-pending", action="store_true")
    parser.add_argument("--version-tag", default=None)
    args = parser.parse_args()

    fb_dir = (BACKEND_DIR / args.feedback_dir) if not Path(args.feedback_dir).is_absolute() else Path(args.feedback_dir)
    summary = export_approved_feedback(fb_dir, include_pending=args.include_pending, layout="category")
    print(f"Exported {summary['total_exported']} feedback correction image(s) -> {fb_dir}")

    tag = args.version_tag or f"v{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    train_and_calibrate(
        train_dir=BACKEND_DIR / args.train_dir,
        val_dir=BACKEND_DIR / args.val_dir,
        output_probe_path=BACKEND_DIR / "app" / "models_ml" / "clip_linear_probe.npz",
        extra_train_dir=fb_dir if summary["total_exported"] > 0 else None,
        version_tag=tag,
    )


if __name__ == "__main__":
    main()
