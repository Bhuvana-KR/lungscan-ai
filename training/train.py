"""Reproducible Faster R-CNN training pipeline with mixed-precision GPU support."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import (
    ARTIFACTS_DIR,
    DEFAULT_CHECKPOINT_PATH,
    EVALUATION_RESULTS_PATH,
    IMAGE_TARGET_SIZE,
    NUM_CLASSES,
    PROJECT_INFO,
    TRAINING_CONFIG,
    TRAINING_HISTORY_PATH,
)
from models.faster_rcnn import build_faster_rcnn_model, get_compute_device
from training.dataset import LungNoduleDetectionDataset, detection_collate_fn, load_manifest
from training.evaluate import evaluate_model_on_split


def set_reproducible_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None,
) -> dict[str, float]:
    """Run one training epoch and return total + component Faster R-CNN losses."""
    model.train()
    totals = {
        "loss": 0.0,
        "loss_classifier": 0.0,
        "loss_box_reg": 0.0,
        "loss_objectness": 0.0,
        "loss_rpn_box_reg": 0.0,
    }
    batches = 0
    use_amp = scaler is not None and device.type == "cuda"

    for images, targets in loader:
        images_dev = [img.to(device) for img in images]
        targets_dev = [{k: v.to(device) for k, v in t.items()} for t in targets]

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            loss_dict = model(images_dev, targets_dev)
            losses = sum(loss for loss in loss_dict.values())

        if not torch.isfinite(losses):
            continue

        if use_amp and scaler is not None:
            scaler.scale(losses).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            losses.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        totals["loss"] += float(losses.item())
        for key in ("loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg"):
            if key in loss_dict:
                totals[key] += float(loss_dict[key].item())
        batches += 1

    denom = max(batches, 1)
    return {k: round(v / denom, 5) for k, v in totals.items()}


@torch.no_grad()
def _compute_validation_loss(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    """Compute validation loss (model stays in train mode with no_grad for loss dict)."""
    was_training = model.training
    model.train()
    total_loss = 0.0
    batches = 0
    use_amp = device.type == "cuda"

    for images, targets in loader:
        images_dev = [img.to(device) for img in images]
        targets_dev = [{k: v.to(device) for k, v in t.items()} for t in targets]
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            loss_dict = model(images_dev, targets_dev)
            losses = sum(loss for loss in loss_dict.values())
        if torch.isfinite(losses):
            total_loss += float(losses.item())
            batches += 1

    if not was_training:
        model.eval()
    return round(total_loss / max(batches, 1), 5)


def train_and_evaluate(
    epochs: int = TRAINING_CONFIG["epochs"],
    batch_size: int = TRAINING_CONFIG["batch_size"],
    learning_rate: float = TRAINING_CONFIG["learning_rate"],
    weight_decay: float = TRAINING_CONFIG["weight_decay"],
    seed: int = TRAINING_CONFIG["seed"],
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
) -> dict[str, Any]:
    """Train Faster R-CNN on LUNA16 train split, select best checkpoint via val mAP@0.5, and test."""
    set_reproducible_seed(seed)
    device = get_compute_device(prefer_gpu=True)
    print(f"Using compute device: {device}")

    manifest = load_manifest()
    train_records = manifest["splits"]["train"]
    val_records = manifest["splits"]["val"]
    test_records = manifest["splits"]["test"]

    train_ds = LungNoduleDetectionDataset(train_records, target_size=IMAGE_TARGET_SIZE, augment=True)
    val_ds = LungNoduleDetectionDataset(val_records, target_size=IMAGE_TARGET_SIZE, augment=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=detection_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=detection_collate_fn,
    )

    model = build_faster_rcnn_model(
        num_classes=NUM_CLASSES,
        pretrained=True,
        trainable_backbone_layers=TRAINING_CONFIG["trainable_backbone_layers"],
    )
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=learning_rate * 0.05
    )
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    history: list[dict[str, Any]] = []
    best_score = -1.0
    best_epoch = 0
    best_val_loss = float("inf")
    start_time = time.time()

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        train_losses = _train_one_epoch(model, train_loader, optimizer, device, scaler)
        val_loss = _compute_validation_loss(model, val_loader, device)
        val_metrics = evaluate_model_on_split(
            model=model,
            records=val_records,
            device=device,
            iou_threshold=TRAINING_CONFIG["eval_iou_threshold"],
            score_threshold=TRAINING_CONFIG["eval_score_threshold"],
            save_visuals=False,
        )
        scheduler.step()

        current_lr = float(optimizer.param_groups[0]["lr"])
        ep_time = round(time.time() - ep_start, 2)
        val_map = float(val_metrics["mAP_50"])
        val_f1 = float(val_metrics["f1_score"])

        # Composite selection score: prioritize mAP@0.50, tie-break by F1 and lower val_loss
        selection_score = val_map + 0.15 * val_f1 - 0.01 * val_loss
        is_best = selection_score > best_score
        if is_best:
            best_score = selection_score
            best_epoch = epoch
            best_val_loss = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "num_classes": NUM_CLASSES,
                    "architecture": PROJECT_INFO["model_architecture"],
                    "dataset": PROJECT_INFO["dataset_name"],
                    "epoch": epoch,
                    "best_val_map_50": val_map,
                    "best_val_loss": val_loss,
                    "seed": seed,
                    "target_size": IMAGE_TARGET_SIZE,
                },
                checkpoint_path,
            )

        row = {
            "epoch": epoch,
            "train_loss": train_losses["loss"],
            "train_cls_loss": train_losses["loss_classifier"],
            "train_box_loss": train_losses["loss_box_reg"],
            "train_rpn_obj_loss": train_losses["loss_objectness"],
            "val_loss": val_loss,
            "val_map_50": val_map,
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_f1,
            "lr": round(current_lr, 7),
            "epoch_time_sec": ep_time,
            "is_best": is_best,
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | train_loss={train_losses['loss']:.4f} "
            f"| val_loss={val_loss:.4f} | val_mAP@0.5={val_map:.4f} "
            f"| val_P={val_metrics['precision']:.3f} R={val_metrics['recall']:.3f} "
            f"| {ep_time:.1f}s {'[BEST]' if is_best else ''}"
        )

    total_time = round(time.time() - start_time, 2)

    training_summary = {
        "architecture": PROJECT_INFO["model_architecture"],
        "dataset_name": PROJECT_INFO["dataset_name"],
        "device_trained": str(device),
        "seed": seed,
        "epochs_completed": epochs,
        "batch_size": batch_size,
        "initial_learning_rate": learning_rate,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "total_training_time_sec": total_time,
        "split_counts": manifest["split_counts"],
        "history": history,
    }
    with TRAINING_HISTORY_PATH.open("w", encoding="utf-8") as fh:
        json.dump(training_summary, fh, indent=2)

    # Load best checkpoint and evaluate once on the held-out test split
    best_ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    test_results = evaluate_model_on_split(
        model=model,
        records=test_records,
        device=device,
        iou_threshold=TRAINING_CONFIG["eval_iou_threshold"],
        score_threshold=TRAINING_CONFIG["eval_score_threshold"],
        save_visuals=True,
    )
    with EVALUATION_RESULTS_PATH.open("w", encoding="utf-8") as fh:
        json.dump(test_results, fh, indent=2)

    print("\n=== Held-Out Test Set Evaluation (IoU >= 0.50) ===")
    print(
        f"mAP@0.50={test_results['mAP_50']:.4f} | mAP@0.50:0.95={test_results['mAP_50_95']:.4f} "
        f"| Precision={test_results['precision']:.4f} | Recall={test_results['recall']:.4f} "
        f"| F1={test_results['f1_score']:.4f} | Mean IoU={test_results['mean_iou']:.4f}"
    )
    return {"training": training_summary, "evaluation": test_results}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Faster R-CNN for Lung Nodule Detection.")
    parser.add_argument("--epochs", type=int, default=TRAINING_CONFIG["epochs"])
    parser.add_argument("--batch-size", type=int, default=TRAINING_CONFIG["batch_size"])
    parser.add_argument("--lr", type=float, default=TRAINING_CONFIG["learning_rate"])
    parser.add_argument("--seed", type=int, default=TRAINING_CONFIG["seed"])
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    args = parser.parse_args()

    train_and_evaluate(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
        checkpoint_path=args.checkpoint,
    )


if __name__ == "__main__":
    main()
