"""Dataset download, mask-to-bounding-box conversion, and patient-grouped splitting for LUNA16."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config import (
    IMAGE_TARGET_SIZE,
    PROCESSED_DATA_DIR,
    PROJECT_INFO,
    RAW_DATA_DIR,
    SAMPLES_DIR,
    TRAINING_CONFIG,
)
from utils.image_processing import extract_bboxes_from_mask, resize_image_and_boxes


def download_luna16_hf_dataset(raw_dir: Path = RAW_DATA_DIR) -> Path:
    """Download the CC-BY-4.0 LUNA16 2D slice dataset from Hugging Face Hub."""
    from huggingface_hub import snapshot_download

    raw_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=PROJECT_INFO["dataset_repo"],
        repo_type="dataset",
        local_dir=str(raw_dir),
    )
    return raw_dir


def _build_records_from_hf_luna16(
    raw_dir: Path,
    min_box_size: int,
    box_pad_px: int,
    target_size: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Parse metadata.jsonl and convert nodule segmentation masks into bounding boxes."""
    meta_path = raw_dir / "metadata.jsonl"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Expected metadata.jsonl in '{raw_dir}'. Run dataset download first."
        )

    records: list[dict[str, Any]] = []
    stats = {"total_rows": 0, "skipped_missing": 0, "skipped_empty_mask": 0, "total_boxes": 0}

    with meta_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            stats["total_rows"] += 1
            entry = json.loads(line)

            ct_rel = entry.get("ct_file_name") or entry.get("ct_path")
            mask_rel = entry.get("mask_file_name") or entry.get("mask_path")
            if not ct_rel or not mask_rel:
                stats["skipped_missing"] += 1
                continue

            ct_path = raw_dir / ct_rel
            mask_path = raw_dir / mask_rel
            if not ct_path.exists() or not mask_path.exists():
                stats["skipped_missing"] += 1
                continue

            img_bgr = cv2.imread(str(ct_path), cv2.IMREAD_UNCHANGED)
            mask_arr = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if img_bgr is None or mask_arr is None:
                stats["skipped_missing"] += 1
                continue

            if img_bgr.ndim == 2:
                img_rgb = np.stack([img_bgr] * 3, axis=-1)
            else:
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            boxes = extract_bboxes_from_mask(
                mask_arr, min_box_size=min_box_size, pad_px=box_pad_px
            )
            if not boxes:
                stats["skipped_empty_mask"] += 1
                continue

            orig_h, orig_w = img_rgb.shape[:2]
            if orig_h != target_size or orig_w != target_size:
                _, boxes = resize_image_and_boxes(img_rgb, boxes, target_size=target_size)
                if not boxes:
                    stats["skipped_empty_mask"] += 1
                    continue

            records.append(
                {
                    "id": str(entry.get("index", stats["total_rows"] - 1)),
                    "series_uid": str(entry.get("series_uid", f"series_{stats['total_rows']}")),
                    "center_irc": entry.get("center_irc", []),
                    "image_path": str(ct_path.resolve()),
                    "mask_path": str(mask_path.resolve()),
                    "orig_width": int(orig_w),
                    "orig_height": int(orig_h),
                    "target_size": int(target_size),
                    "boxes": boxes,
                    "labels": [1] * len(boxes),
                }
            )
            stats["total_boxes"] += len(boxes)

    return records, stats


def _split_by_series_uid(
    records: list[dict[str, Any]],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    """Split records by series_uid so slices from the same CT scan never leak across splits."""
    by_series: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_series[rec["series_uid"]].append(rec)

    series_keys = sorted(by_series.keys())
    rng = random.Random(seed)
    rng.shuffle(series_keys)

    n_series = len(series_keys)
    n_train = max(1, int(round(n_series * train_ratio)))
    n_val = max(1, int(round(n_series * val_ratio)))
    if n_train + n_val >= n_series:
        n_val = max(1, n_series - n_train - 1)

    train_uids = set(series_keys[:n_train])
    val_uids = set(series_keys[n_train : n_train + n_val])

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for uid, items in by_series.items():
        if uid in train_uids:
            splits["train"].extend(items)
        elif uid in val_uids:
            splits["val"].extend(items)
        else:
            splits["test"].extend(items)

    return splits


def _export_sample_test_scans(test_records: list[dict[str, Any]], max_samples: int = 6) -> list[str]:
    """Copy held-out test CT slices into data/samples for live Streamlit demonstration."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    for existing in SAMPLES_DIR.glob("luna16_test_*.png"):
        existing.unlink()

    if not test_records:
        return []

    # Pick diverse nodule sizes (small, medium, large) from held-out test records
    def _max_area(rec: dict[str, Any]) -> float:
        return max(((b[2] - b[0]) * (b[3] - b[1]) for b in rec["boxes"]), default=0.0)

    ordered = sorted(test_records, key=_max_area)
    step = max(1, len(ordered) // max_samples)
    chosen = ordered[::step][:max_samples]

    exported: list[str] = []
    for idx, rec in enumerate(chosen, start=1):
        src = Path(rec["image_path"])
        dst = SAMPLES_DIR / f"luna16_test_{idx:02d}_id{rec['id']}.png"
        shutil.copy2(src, dst)
        exported.append(dst.name)
    return exported


def prepare_dataset(
    raw_dir: Path = RAW_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    download: bool = True,
    seed: int = TRAINING_CONFIG["seed"],
) -> dict[str, Any]:
    """Download (if needed), convert masks to boxes, split by patient series, and save manifest."""
    if download or not (raw_dir / "metadata.jsonl").exists():
        download_luna16_hf_dataset(raw_dir)

    records, parse_stats = _build_records_from_hf_luna16(
        raw_dir=raw_dir,
        min_box_size=TRAINING_CONFIG["min_box_size_px"],
        box_pad_px=TRAINING_CONFIG["box_pad_px"],
        target_size=IMAGE_TARGET_SIZE,
    )
    if not records:
        raise RuntimeError("No valid annotated CT records were extracted from the dataset.")

    splits = _split_by_series_uid(
        records=records,
        train_ratio=TRAINING_CONFIG["train_ratio"],
        val_ratio=TRAINING_CONFIG["val_ratio"],
        seed=seed,
    )
    sample_files = _export_sample_test_scans(splits["test"], max_samples=6)

    box_widths = [b[2] - b[0] for r in records for b in r["boxes"]]
    box_heights = [b[3] - b[1] for r in records for b in r["boxes"]]

    manifest = {
        "dataset_name": PROJECT_INFO["dataset_name"],
        "dataset_repo": PROJECT_INFO["dataset_repo"],
        "dataset_license": PROJECT_INFO["dataset_license"],
        "seed": seed,
        "target_size": IMAGE_TARGET_SIZE,
        "unique_series_count": len({r["series_uid"] for r in records}),
        "total_images": len(records),
        "total_boxes": sum(len(r["boxes"]) for r in records),
        "parse_stats": parse_stats,
        "box_stats_px": {
            "min_width": round(float(min(box_widths)), 2),
            "max_width": round(float(max(box_widths)), 2),
            "mean_width": round(float(np.mean(box_widths)), 2),
            "min_height": round(float(min(box_heights)), 2),
            "max_height": round(float(max(box_heights)), 2),
            "mean_height": round(float(np.mean(box_heights)), 2),
        },
        "split_counts": {
            name: {
                "images": len(items),
                "series": len({r["series_uid"] for r in items}),
                "boxes": sum(len(r["boxes"]) for r in items),
            }
            for name, items in splits.items()
        },
        "sample_test_files": sample_files,
        "splits": splits,
    }

    processed_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = processed_dir / "annotations.json"
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare LUNA16 2D CT dataset for Faster R-CNN.")
    parser.add_argument("--no-download", action="store_true", help="Use already downloaded raw files.")
    parser.add_argument("--seed", type=int, default=TRAINING_CONFIG["seed"], help="Random split seed.")
    args = parser.parse_args()

    manifest = prepare_dataset(download=not args.no_download, seed=args.seed)
    print(f"Prepared dataset: {manifest['dataset_name']}")
    print(f"Unique CT series: {manifest['unique_series_count']}, Total images: {manifest['total_images']}")
    print(f"Total nodule bounding boxes: {manifest['total_boxes']}")
    print("Split breakdown:", json.dumps(manifest["split_counts"], indent=2))
    print(f"Exported held-out test samples: {manifest['sample_test_files']}")


if __name__ == "__main__":
    main()
