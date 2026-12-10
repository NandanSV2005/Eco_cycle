#!/usr/bin/env python3
"""Download & prepare deduplicated train/val/test splits + frozen real_world_test.

Leakage & Deduplication Guarantees:
- Exact SHA-256 deduplication + 64-bit perceptual dHash near-duplicate removal (Hamming <= 4).
- Public datasets (TrashBox, Food-101) -> train / val / test ONLY.
- Repo fixture images (9) + user phone photos (eval/custom_photos/<Category>/) -> frozen
  eval_data/real_world_test/<Category>/ ONLY (never included in train or val).
"""
import argparse
import hashlib
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import requests
from PIL import Image, ImageOps

BACKEND_DIR = Path(__file__).resolve().parent.parent
EVAL_DIR = Path(__file__).resolve().parent
EVAL_DATA_DIR = EVAL_DIR / "eval_data"
DEV_FIXTURES_TEST_DIR = EVAL_DATA_DIR / "dev_fixtures_test"
REAL_PHOTOS_TEST_DIR = EVAL_DATA_DIR / "real_photos_test"
CUSTOM_PHOTOS_DIR = EVAL_DIR / "custom_photos"

CATEGORIES = ["Organic", "Plastic", "Paper", "Glass", "Metal", "E-Waste", "Hazardous", "Other"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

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


def compute_dhash(path: Path, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) using Pillow + numpy."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("L").resize(
            (hash_size + 1, hash_size), Image.Resampling.BILINEAR
        )
        arr = np.asarray(im, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(bool(b))
    return bits


def hamming_distance(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def deduplicate_images(
    by_cat: Dict[str, List[Path]],
    max_hamming: int = 4,
) -> Tuple[Dict[str, List[Path]], Dict[str, int]]:
    """Remove exact SHA-256 duplicates and perceptual near-duplicates across all categories."""
    seen_sha: Set[str] = set()
    seen_dhash: List[Tuple[int, str]] = []
    cleaned: Dict[str, List[Path]] = defaultdict(list)
    stats = {"total_input": 0, "exact_dups_removed": 0, "near_dups_removed": 0, "unreadable_removed": 0}

    for cat in CATEGORIES:
        for p in sorted(by_cat.get(cat, [])):
            stats["total_input"] += 1
            try:
                raw = p.read_bytes()
                sha = hashlib.sha256(raw).hexdigest()
                if sha in seen_sha:
                    stats["exact_dups_removed"] += 1
                    continue
                dh = compute_dhash(p)
            except Exception:
                stats["unreadable_removed"] += 1
                continue

            if any(hamming_distance(dh, prev_h) <= max_hamming for prev_h, _ in seen_dhash):
                stats["near_dups_removed"] += 1
                continue

            seen_sha.add(sha)
            seen_dhash.append((dh, str(p)))
            cleaned[cat].append(p)

    return cleaned, stats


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
            (e, cat) for e in entries
            if e.get("type") == "file" and e.get("download_url") and Path(e.get("name", "")).suffix.lower() in IMAGE_EXTS
        ]
        if not img_entries:
            subdirs = [e for e in entries if e.get("type") == "dir" and e.get("url")]
            per_sub = max(5, per_folder_limit // max(1, len(subdirs)))
            for sd in subdirs:
                sub_name = sd.get("name", "").lower()
                sub_entries = _gather_entries(sd["url"])
                sub_imgs = [
                    e for e in sub_entries
                    if e.get("type") == "file" and e.get("download_url") and Path(e.get("name", "")).suffix.lower() in IMAGE_EXTS
                ]
                for item in sub_imgs[:per_sub]:
                    target_cat = cat
                    if "cigarette" in sub_name:
                        target_cat = "Other"
                    elif "spray" in sub_name:
                        target_cat = "Hazardous"
                    img_entries.append((item, target_cat))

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


def collect_dev_fixtures() -> Dict[str, List[Path]]:
    """Collect the 9 repo fixture images for dev_fixtures_test ONLY (dev fixtures, n=9)."""
    dev_fixtures: Dict[str, List[Path]] = defaultdict(list)
    fixtures_dir = BACKEND_DIR / "tests" / "fixtures" / "images"
    for fname, cat in FIXTURE_MAP.items():
        p = fixtures_dir / fname
        if p.exists():
            dev_fixtures[cat].append(p)
    return dev_fixtures


def collect_real_photos() -> Dict[str, List[Path]]:
    """Collect user phone photos from eval/custom_photos/<Category>/ for frozen real_photos_test ONLY."""
    real_photos: Dict[str, List[Path]] = defaultdict(list)
    if CUSTOM_PHOTOS_DIR.exists():
        for cat in CATEGORIES:
            cdir = CUSTOM_PHOTOS_DIR / cat
            if not cdir.exists():
                continue
            for img in sorted(cdir.iterdir()):
                if img.suffix.lower() in IMAGE_EXTS:
                    real_photos[cat].append(img)
    return real_photos


def build_splits(
    public_by_cat: Dict[str, List[Path]],
    dev_fixtures_by_cat: Dict[str, List[Path]],
    real_photos_by_cat: Dict[str, List[Path]],
    output_dir: Path,
    seed: int = 42,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
) -> Dict:
    rng = random.Random(seed)
    for split in ("train", "val", "test", "dev_fixtures_test", "real_photos_test"):
        split_dir = output_dir / split
        if split_dir.exists():
            shutil.rmtree(split_dir)
        for cat in CATEGORIES:
            (split_dir / cat).mkdir(parents=True, exist_ok=True)

    # Deduplicate public images first
    cleaned_public, dedup_stats = deduplicate_images(public_by_cat)

    # Track hashes of dev_fixtures_test and real_photos_test so no public image duplicates them
    protected_hashes: Set[int] = set()
    protected_shas: Set[str] = set()
    dev_counts: Dict[str, int] = {}
    rp_counts: Dict[str, int] = {}
    dev_manifest: List[Dict[str, str]] = []
    rp_manifest: List[Dict[str, str]] = []

    for cat in CATEGORIES:
        cnt = 0
        for src in dev_fixtures_by_cat.get(cat, []):
            sha = hashlib.sha256(src.read_bytes()).hexdigest()
            dh = compute_dhash(src)
            if sha in protected_shas:
                continue
            protected_shas.add(sha)
            protected_hashes.add(dh)
            dst = output_dir / "dev_fixtures_test" / cat / f"fixture_{src.name}"
            shutil.copy2(src, dst)
            cnt += 1
            dev_manifest.append({"category": cat, "origin": "dev_fixture", "file": str(dst.relative_to(output_dir))})
        dev_counts[cat] = cnt

        rp_cnt = 0
        for src in real_photos_by_cat.get(cat, []):
            sha = hashlib.sha256(src.read_bytes()).hexdigest()
            dh = compute_dhash(src)
            if sha in protected_shas:
                continue
            protected_shas.add(sha)
            protected_hashes.add(dh)
            dst = output_dir / "real_photos_test" / cat / f"phone_{src.name}"
            shutil.copy2(src, dst)
            rp_cnt += 1
            rp_manifest.append({"category": cat, "origin": "custom_phone", "file": str(dst.relative_to(output_dir))})
        rp_counts[cat] = rp_cnt

    stats: Dict[str, Dict[str, int]] = {
        "train": {},
        "val": {},
        "test": {},
        "dev_fixtures_test": dev_counts,
        "real_photos_test": rp_counts,
    }
    manifest: List[Dict[str, str]] = []

    for cat in CATEGORIES:
        files = []
        for f in cleaned_public.get(cat, []):
            if f.name.startswith("fixture_") or f.name.startswith("custom_"):
                continue
            sha = hashlib.sha256(f.read_bytes()).hexdigest()
            dh = compute_dhash(f)
            if sha in protected_shas or any(hamming_distance(dh, rwh) <= 4 for rwh in protected_hashes):
                dedup_stats["near_dups_removed"] += 1
                continue
            files.append(f)

        files = sorted(set(files))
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
            manifest.append({"split": sp, "category": cat, "origin": "public", "file": str(dst.relative_to(output_dir))})
        for sp in ("train", "val", "test"):
            stats[sp][cat] = counts[sp]

    (output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "deduplication": dedup_stats,
                "stats": stats,
                "public_samples": manifest,
                "dev_fixtures_test_samples": dev_manifest,
                "real_photos_test_samples": rp_manifest,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"stats": stats, "dedup": dedup_stats}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare deduplicated eval_data splits + dev_fixtures_test + real_photos_test")
    parser.add_argument("--trashbox-per-folder", type=int, default=30)
    parser.add_argument("--food-limit", type=int, default=35)
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    cache_dir = EVAL_DIR / "_raw_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    public_by_cat: Dict[str, List[Path]] = defaultdict(list)
    if not args.skip_download:
        print("Fetching TrashBox & Food-101 subsets...")
        for src_fn in (
            lambda: collect_trashbox(cache_dir, per_folder_limit=args.trashbox_per_folder),
            lambda: collect_food101(cache_dir, food_limit=args.food_limit),
        ):
            dl = src_fn()
            for k, v in dl.items():
                public_by_cat[k].extend(v)
    else:
        for cat in CATEGORIES:
            cdir = cache_dir / cat
            if cdir.exists():
                for img in sorted(cdir.iterdir()):
                    if img.suffix.lower() in IMAGE_EXTS and not img.name.startswith(("fixture_", "custom_")):
                        public_by_cat[cat].append(img)

    dev_fixtures = collect_dev_fixtures()
    real_photos = collect_real_photos()
    res = build_splits(public_by_cat, dev_fixtures, real_photos, EVAL_DATA_DIR)
    print("Deduplication summary:", res["dedup"])
    print("Dataset split summary:")
    for sp in ("train", "val", "test", "dev_fixtures_test", "real_photos_test"):
        total = sum(res["stats"][sp].values())
        print(f"  {sp:<18} ({total:>3} total): {res['stats'][sp]}")


if __name__ == "__main__":
    main()
