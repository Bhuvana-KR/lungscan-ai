"""PyTorch Dataset and medical CT data augmentations for Faster R-CNN."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from config import IMAGE_TARGET_SIZE, PROCESSED_DATA_DIR
from utils.image_processing import preprocess_for_model, resize_image_and_boxes


class LungNoduleDetectionDataset(Dataset):
    """2D axial CT slice dataset returning Faster R-CNN (image_tensor, target_dict) pairs."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        target_size: int = IMAGE_TARGET_SIZE,
        augment: bool = False,
    ) -> None:
        self.records = records
        self.target_size = target_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def _apply_augmentations(
        self, img_rgb: np.ndarray, boxes: list[list[float]]
    ) -> tuple[np.ndarray, list[list[float]]]:
        """Apply geometry-consistent augmentations (flips, small brightness/contrast, mild noise)."""
        h, w = img_rgb.shape[:2]
        out_img = img_rgb.copy()
        out_boxes = [list(b) for b in boxes]

        # Horizontal flip (anatomically valid axial mirror)
        if random.random() < 0.5:
            out_img = np.ascontiguousarray(out_img[:, ::-1, :])
            out_boxes = [[w - b[2], b[1], w - b[0], b[3]] for b in out_boxes]

        # Vertical flip (0.25 probability)
        if random.random() < 0.25:
            out_img = np.ascontiguousarray(out_img[::-1, :, :])
            out_boxes = [[b[0], h - b[3], b[2], h - b[1]] for b in out_boxes]

        # Mild intensity jitter (contrast/brightness)
        if random.random() < 0.5:
            alpha = random.uniform(0.90, 1.12)
            beta = random.uniform(-10.0, 10.0)
            out_img = np.clip(out_img.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(
                np.uint8
            )

        return out_img, out_boxes

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        rec = self.records[idx]
        img_bgr = cv2.imread(rec["image_path"], cv2.IMREAD_UNCHANGED)
        if img_bgr is None:
            raise FileNotFoundError(f"Could not read CT slice: {rec['image_path']}")

        if img_bgr.ndim == 2:
            img_rgb = np.stack([img_bgr] * 3, axis=-1)
        else:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        boxes = [list(map(float, b)) for b in rec["boxes"]]
        img_rgb, boxes = resize_image_and_boxes(img_rgb, boxes, target_size=self.target_size)

        if self.augment and boxes:
            img_rgb, boxes = self._apply_augmentations(img_rgb, boxes)

        chw = preprocess_for_model(img_rgb)
        image_tensor = torch.from_numpy(chw).float()

        if boxes:
            boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
            labels_tensor = torch.ones((len(boxes),), dtype=torch.int64)
            area_tensor = (boxes_tensor[:, 2] - boxes_tensor[:, 0]) * (
                boxes_tensor[:, 3] - boxes_tensor[:, 1]
            )
        else:
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)
            area_tensor = torch.zeros((0,), dtype=torch.float32)

        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "image_id": torch.tensor([idx], dtype=torch.int64),
            "area": area_tensor,
            "iscrowd": torch.zeros((len(boxes),), dtype=torch.int64),
        }
        return image_tensor, target


def detection_collate_fn(
    batch: list[tuple[torch.Tensor, dict[str, torch.Tensor]]],
) -> tuple[list[torch.Tensor], list[dict[str, torch.Tensor]]]:
    """Collate variable-sized bounding-box targets for Torchvision Faster R-CNN."""
    return [item[0] for item in batch], [item[1] for item in batch]


def load_manifest(manifest_path: Path = PROCESSED_DATA_DIR / "annotations.json") -> dict[str, Any]:
    """Load the prepared dataset manifest JSON."""
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Prepared dataset manifest not found at '{manifest_path}'. "
            "Run `python -m training.prepare_data` first."
        )
    with manifest_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)
