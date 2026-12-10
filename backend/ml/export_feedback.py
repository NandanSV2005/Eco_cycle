#!/usr/bin/env python3
"""Export admin-approved citizen classification corrections into a dataset folder for retraining.

Usage:
    python ml/export_feedback.py --output-dir ml/data/feedback_export
"""
import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

from app.config import get_settings
from app.database import SessionLocal
from app.models.classification_feedback import ClassificationFeedback
from app.models.waste_report import WasteReport


def export_approved_feedback(
    output_dir: Path,
    include_pending: bool = False,
    layout: str = "category",
) -> dict:
    settings = get_settings()
    output_dir.mkdir(parents=True, exist_ok=True)
    db = SessionLocal()
    try:
        query = db.query(ClassificationFeedback, WasteReport).join(
            WasteReport, ClassificationFeedback.waste_report_id == WasteReport.id
        )
        if not include_pending:
            query = query.filter(ClassificationFeedback.review_status == "approved")

        rows = query.all()
        counts = Counter()
        exported = []
        base_backend_dir = Path(__file__).resolve().parent.parent

        for fb, report in rows:
            if not report.image_path:
                continue
            rel = report.image_path.lstrip("/")
            candidate = base_backend_dir / rel
            if not candidate.exists():
                candidate = settings.upload_path / Path(rel).name
            if not candidate.exists():
                continue

            folder_name = fb.corrected_category if layout == "category" else fb.corrected_fine_class
            cls_dir = output_dir / folder_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            dst = cls_dir / f"fb_{fb.id}_report_{report.id}{candidate.suffix or '.jpg'}"
            shutil.copy2(candidate, dst)
            counts[folder_name] += 1
            exported.append({
                "feedback_id": fb.id,
                "waste_report_id": report.id,
                "predicted_fine_class": fb.predicted_fine_class,
                "corrected_fine_class": fb.corrected_fine_class,
                "corrected_category": fb.corrected_category,
                "file": str(dst),
            })

        summary = {
            "total_exported": len(exported),
            "layout": layout,
            "class_counts": dict(counts),
            "records": exported,
        }
        (output_dir / "feedback_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
    finally:
        db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export approved citizen feedback images for retraining")
    parser.add_argument("--output-dir", default="ml/data/feedback_export")
    parser.add_argument("--include-pending", action="store_true")
    parser.add_argument("--layout", default="category", choices=["category", "fine_class"])
    args = parser.parse_args()
    res = export_approved_feedback(Path(args.output_dir), include_pending=args.include_pending, layout=args.layout)
    print(f"Exported {res['total_exported']} feedback samples ({res['layout']}) -> {args.output_dir}")
