#!/usr/bin/env python3
"""Download & prepare a stratified train/val/test waste benchmark in backend/eval/eval_data/.

Sources:
- nikhilvenkatkumsetty/TrashBox (GitHub): cardboard->Paper, paper->Paper, glass->Glass,
  metal->Metal, plastic->Plastic, e-waste->E-Waste, medical->Hazardous
- ethz/food101 (HuggingFace Datasets Server): food items -> Organic
- Local repo fixtures (backend/tests/fixtures/images) & custom_photos/<Category>/
"""
import argparse
import hashlib
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import requests

BACKEND_DIR = Path(__file__).resolve().parent.parent
EVAL_DIR = Path(__file__).resolve().parent
EVAL_DATA_DIR = EVAL_DIR / "eval_data"
CUSTOM_PHOTOS_DIR = EVAL_DIR / "custom_photos"

CATEGORIES = ["Organic", "Plastic", "Paper", "Glass", "Metal", "E-Waste", "Hazardous", "Other"]

TRASHBOX_SUBFOLDER_MAP = {
    "cardboard": "Paper",
    "paper": "Paper",
    "glass": "Glass",
    "metal": "Metal",
    "plastic": "Plastic",
    "e-waste": "E-Waste",
    "medical": "Hazardous",
}

FIXTURE_MAP = {
    "test_plastic_bottle.jpg": "Plastic",
    "test_paper_carton.jpg": "Paper",
    "test_glass_bottle.jpg": "Glass",
    "test_metal_can.jpg": "Metal",
    "test_steel_can.jpg": "Metal",
    "test_food_organic.jpg": "Organic",
    "test_ewaste_keyboard.jpg": "E-Waste",
    "test_hazardous_battery.jpg": "Hazardous",
    "test_other_ambiguous.jpg": "Other",
}


def _download_image(src_url: str, dst_path: Path) -> bool:
    if dst_path.exists() and dst_path.stat().st_size > 0:
        return True
    try:
        r = requests.get(src_url, timeout=15)
        r.raise_for_status()
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst_path.write_bytes(r.content)
        return True
    except Exception:
        return False


def collect_trashbox(cache_dir: Path, per_folder_limit: int = 25) -> Dict[str, List[Path]]:
    collected: Dict[str, List[Path]] = defaultdict(list)

    def _gather_entries(api_url: str) -> List[Dict]:
        try:
            resp = requests.get(api_url, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, list) else []
        except Exception as exc:
            print(f"Warning: TrashBox fetch failed for {api_url}: {exc}")
            return []

    for folder, cat in TRASHBOX_SUBFOLDER_MAP.items():
        base_url = (
            f"https://api.github.com/repos/nikhilvenkatkumsetty/TrashBox/contents/"
            f"TrashBox_train_dataset_subfolders/{folder}"
        )
        entries = _gather_entries(base_url)
        img_entries = [
            e for e in entries
            if e.get("type") == "file" and e.get("download_url") and Path(e.get("name", "")).suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        ]
        # Recurse 1 level if folder contains sub-categories (e.g. plastic/plastic bottles, e-waste/laptops)
        if not img_entries:
            subdirs = [e for e in entries if e.get("type") == "dir" and e.get("url")]
            per_sub = max(5, per_folder_limit // max(1, len(subdirs)))
            for sd in subdirs:
                sub_name = sd.get("name", "").lower()
                sub_entries = _gather_entries(sd["url"])
                sub_imgs = [
                    e for e in sub_entries
                    if e.get("type") == "file" and e.get("download_url") and Path(e.get("name", "")).suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
                ]
                for item in sub_imgs[:per_sub]:
                    target_cat = cat
                    if "cigarette" in sub_name:
                        target_cat = "Other"
                    elif "spray" in sub_name:
                        target_cat = "Hazardous"
                    img_entries.append((item, target_cat))
        else:
            img_entries = [(item, cat) for item in img_entries]

        for item, target_cat in img_entries[:per_folder_limit]:
            name = item["name"]
            dst = cache_dir / target_cat / f"trashbox_{folder}_{name}"
            if _download_image(item["download_url"], dst):
                collected[target_cat].append(dst)
    return collected


def collect_food101(cache_dir: Path, food_limit: int = 30) -> Dict[str, List[Path]]:
    collected: Dict[str, List[Path]] = defaultdict(list)
    food_count = 0
    offset = 0
    while food_count < food_limit and offset < 500:
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset=ethz/food101&config=default&split=validation&offset={offset}&length=40"
        )
        try:
            resp = requests.get(url, timeout=20)
            resp.raise_for_status()
            rows = resp.json().get("rows", [])
        except Exception as exc:
            print(f"Warning: Food-101 fetch failed at offset {offset}: {exc}")
            break
        if not rows:
            break
        for item in rows:
            if food_count >= food_limit:
                break
            row = item.get("row", {})
            src = (row.get("image") or {}).get("src")
            if not src:
                continue
            h = hashlib.md5(f"food101_{item.get('row_idx')}".encode()).hexdigest()[:10]
            dst = cache_dir / "Organic" / f"food101_{h}.jpg"
            if _download_image(src, dst):
                collected["Organic"].append(dst)
                food_count += 1
        offset += 40
    return collected


def collect_local_and_custom(cache_dir: Path) -> Dict[str, List[Path]]:
    collected: Dict[str, List[Path]] = defaultdict(list)

    fixtures_dir = BACKEND_DIR / "tests" / "fixtures" / "images"
    for fname, cat in FIXTURE_MAP.items():
        p = fixtures_dir / fname
        if p.exists():
            dst = cache_dir / cat / f"fixture_{fname}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                shutil.copy2(p, dst)
            collected[cat].append(dst)

    if CUSTOM_PHOTOS_DIR.exists():
        for cat in CATEGORIES:
            cdir = CUSTOM_PHOTOS_DIR / cat
            if not cdir.exists():
                continue
            for img in sorted(cdir.iterdir()):
                if img.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                    dst = cache_dir / cat / f"custom_{img.name}"
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if not dst.exists():
                        shutil.copy2(img, dst)
                    collected[cat].append(dst)

    return collected


def build_splits(
    all_by_cat: Dict[str, List[Path]],
    output_dir: Path,
    seed: int = 42,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
) -> Dict[str, Dict[str, int]]:
    rng = random.Random(seed)
    for split in ("train", "val", "test"):
        split_dir = output_dir / split
        if split_dir.exists():
            shutil.rmtree(split_dir)
        for cat in CATEGORIES:
            (split_dir / cat).mkdir(parents=True, exist_ok=True)

    stats: Dict[str, Dict[str, int]] = {"train": {}, "val": {}, "test": {}}
    manifest: List[Dict[str, str]] = []

    for cat in CATEGORIES:
        files = sorted(set(all_by_cat.get(cat, [])))
        rng.shuffle(files)
        n = len(files)
        if n == 0:
            stats["train"][cat] = stats["val"][cat] = stats["test"][cat] = 0
            continue
        if n == 1:
            splits_assign = [("test", files[0])]
        elif n == 2:
            splits_assign = [("train", files[0]), ("test", files[1])]
        else:
            n_train = max(1, int(round(n * train_ratio)))
            n_val = max(1, int(round(n * val_ratio)))
            if n_train + n_val >= n:
                n_train = max(1, n - 2)
                n_val = 1
            splits_assign = (
                [("train", f) for f in files[:n_train]]
                + [("val", f) for f in files[n_train : n_train + n_val]]
                + [("test", f) for f in files[n_train + n_val :]]
            )

        counts = {"train": 0, "val": 0, "test": 0}
        for sp, src in splits_assign:
            dst = output_dir / sp / cat / src.name
            shutil.copy2(src, dst)
            counts[sp] += 1
            manifest.append({"split": sp, "category": cat, "file": str(dst.relative_to(output_dir))})
        for sp in ("train", "val", "test"):
            stats[sp][cat] = counts[sp]

    (output_dir / "manifest.json").write_text(
        json.dumps({"stats": stats, "samples": manifest}, indent=2),
        encoding="utf-8",
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare eval_data train/val/test splits")
    parser.add_argument("--trashbox-per-folder", type=int, default=25)
    parser.add_argument("--food-limit", type=int, default=30)
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    cache_dir = EVAL_DIR / "_raw_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    merged: Dict[str, List[Path]] = defaultdict(list)
    if not args.skip_download:
        print("Fetching TrashBox & Food-101 subsets...")
        for src_fn in (
            lambda: collect_trashbox(cache_dir, per_folder_limit=args.trashbox_per_folder),
            lambda: collect_food101(cache_dir, food_limit=args.food_limit),
        ):
            dl = src_fn()
            for k, v in dl.items():
                merged[k].extend(v)
    else:
        for cat in CATEGORIES:
            cdir = cache_dir / cat
            if cdir.exists():
                for img in sorted(cdir.iterdir()):
                    if img.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                        merged[cat].append(img)

    local = collect_local_and_custom(cache_dir)
    for k, v in local.items():
        merged[k].extend(v)

    stats = build_splits(merged, EVAL_DATA_DIR)
    print("Dataset split summary:")
    for sp in ("train", "val", "test"):
        total = sum(stats[sp].values())
        print(f"  {sp:<5} ({total:>3} total): {stats[sp]}")


if __name__ == "__main__":
    main()
