"""Genuine object-detection evaluation on the held-out test split (Precision, Recall, F1, mAP, IoU)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.ops import box_iou, nms

from config import (
    DEFAULT_CHECKPOINT_PATH,
    EVALUATION_RESULTS_PATH,
    IMAGE_TARGET_SIZE,
    INFERENCE_CONFIG,
    TEST_PREDICTIONS_DIR,
    TRAINING_CONFIG,
)
from models.faster_rcnn import get_compute_device, load_trained_model
from training.dataset import LungNoduleDetectionDataset, detection_collate_fn, load_manifest


def _compute_ap_from_pr(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute VOC/COCO all-point interpolated Average Precision from sorted recall/precision."""
    if recalls.size == 0 or precisions.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_predictions_at_iou(
    predictions: list[dict[str, np.ndarray]],
    ground_truths: list[dict[str, np.ndarray]],
    iou_threshold: float = 0.50,
    score_threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute AP, Precision, Recall, F1, Mean IoU, and TP/FP/FN counts at a given IoU threshold."""
    all_dets: list[tuple[int, float, np.ndarray]] = []
    total_gt = 0
    for img_idx, (pred, gt) in enumerate(zip(predictions, ground_truths)):
        total_gt += len(gt["boxes"])
        for box, score in zip(pred["boxes"], pred["scores"]):
            all_dets.append((img_idx, float(score), box))

    # Sort all detections by confidence descending for AP calculation
    all_dets.sort(key=lambda item: item[1], reverse=True)
    matched_gt: dict[int, set[int]] = {i: set() for i in range(len(ground_truths))}

    tp_flags = np.zeros(len(all_dets), dtype=np.float32)
    fp_flags = np.zeros(len(all_dets), dtype=np.float32)
    det_scores = np.zeros(len(all_dets), dtype=np.float32)
    det_ious = np.zeros(len(all_dets), dtype=np.float32)

    for det_idx, (img_idx, score, box) in enumerate(all_dets):
        det_scores[det_idx] = score
        gt_boxes = ground_truths[img_idx]["boxes"]
        if len(gt_boxes) == 0:
            fp_flags[det_idx] = 1.0
            continue

        ious = box_iou(
            torch.tensor(box[None, :], dtype=torch.float32),
            torch.tensor(gt_boxes, dtype=torch.float32),
        )[0].numpy()

        best_gt_idx = int(np.argmax(ious))
        best_iou = float(ious[best_gt_idx])
        det_ious[det_idx] = best_iou

        if best_iou >= iou_threshold and best_gt_idx not in matched_gt[img_idx]:
            tp_flags[det_idx] = 1.0
            matched_gt[img_idx].add(best_gt_idx)
        else:
            fp_flags[det_idx] = 1.0

    cum_tp = np.cumsum(tp_flags)
    cum_fp = np.cumsum(fp_flags)
    recalls = cum_tp / max(total_gt, 1)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-8)
    ap = _compute_ap_from_pr(recalls, precisions)

    # Operating-point metrics at score_threshold
    op_mask = det_scores >= score_threshold
    # Re-run greedy matching strictly on detections >= score_threshold for exact operating TP/FP/FN
    op_matched_gt: dict[int, set[int]] = {i: set() for i in range(len(ground_truths))}
    op_tp = 0
    op_fp = 0
    matched_ious: list[float] = []

    for img_idx, score, box in all_dets:
        if score < score_threshold:
            continue
        gt_boxes = ground_truths[img_idx]["boxes"]
        if len(gt_boxes) == 0:
            op_fp += 1
            continue
        ious = box_iou(
            torch.tensor(box[None, :], dtype=torch.float32),
            torch.tensor(gt_boxes, dtype=torch.float32),
        )[0].numpy()
        best_gt_idx = int(np.argmax(ious))
        best_iou = float(ious[best_gt_idx])
        if best_iou >= iou_threshold and best_gt_idx not in op_matched_gt[img_idx]:
            op_tp += 1
            op_matched_gt[img_idx].add(best_gt_idx)
            matched_ious.append(best_iou)
        else:
            op_fp += 1

    op_fn = max(0, total_gt - op_tp)
    precision = op_tp / max(op_tp + op_fp, 1) if (op_tp + op_fp) > 0 else 0.0
    recall = op_tp / max(total_gt, 1) if total_gt > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0

    # Sample up to 25 PR curve points for clean interactive plotting
    pr_curve: list[dict[str, float]] = []
    if det_scores.size > 0:
        for thresh in np.linspace(0.05, 0.95, 19):
            sub_idx = np.where(det_scores >= thresh)[0]
            if sub_idx.size == 0:
                pr_curve.append({"threshold": round(float(thresh), 2), "precision": 1.0, "recall": 0.0})
            else:
                last = int(sub_idx[-1])
                pr_curve.append(
                    {
                        "threshold": round(float(thresh), 2),
                        "precision": round(float(precisions[last]), 4),
                        "recall": round(float(recalls[last]), 4),
                    }
                )

    return {
        "iou_threshold": round(float(iou_threshold), 2),
        "score_threshold": round(float(score_threshold), 2),
        "ap": round(float(ap), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "mean_iou": round(float(mean_iou), 4),
        "tp": int(op_tp),
        "fp": int(op_fp),
        "fn": int(op_fn),
        "total_gt": int(total_gt),
        "total_predictions_at_threshold": int(np.sum(op_mask)),
        "pr_curve": pr_curve,
    }


def _save_test_example_visuals(
    test_records: list[dict[str, Any]],
    predictions: list[dict[str, np.ndarray]],
    ground_truths: list[dict[str, np.ndarray]],
    score_threshold: float,
    output_dir: Path = TEST_PREDICTIONS_DIR,
    max_examples: int = 6,
) -> list[dict[str, Any]]:
    """Render side-by-side ground-truth vs prediction visuals on held-out test images."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for old_file in output_dir.glob("test_example_*.png"):
        old_file.unlink()

    examples_meta: list[dict[str, Any]] = []
    # Prioritize images with detections and varied sizes
    ranked_indices = sorted(
        range(len(test_records)),
        key=lambda i: (
            len(predictions[i]["scores"][predictions[i]["scores"] >= score_threshold]) > 0,
            float(np.max(predictions[i]["scores"])) if len(predictions[i]["scores"]) > 0 else 0.0,
        ),
        reverse=True,
    )
    chosen = ranked_indices[:max_examples]

    for idx_out, rec_idx in enumerate(chosen, start=1):
        rec = test_records[rec_idx]
        img = cv2.imread(rec["image_path"], cv2.IMREAD_COLOR)
        if img is None:
            continue
        img = cv2.resize(img, (IMAGE_TARGET_SIZE, IMAGE_TARGET_SIZE))

        # Draw Ground Truth in Emerald Green
        for b in ground_truths[rec_idx]["boxes"]:
            x1, y1, x2, y2 = [int(round(v)) for v in b]
            cv2.rectangle(img, (x1, y1), (x2, y2), (110, 231, 183), 2)
            cv2.putText(
                img,
                "GT",
                (x1, max(14, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (110, 231, 183),
                1,
                cv2.LINE_AA,
            )

        # Draw Predictions in Cyan-Blue
        pred_boxes = predictions[rec_idx]["boxes"]
        pred_scores = predictions[rec_idx]["scores"]
        kept = 0
        max_score = 0.0
        for b, s in zip(pred_boxes, pred_scores):
            if s < score_threshold:
                continue
            kept += 1
            max_score = max(max_score, float(s))
            x1, y1, x2, y2 = [int(round(v)) for v in b]
            cv2.rectangle(img, (x1, y1), (x2, y2), (248, 189, 56), 2)  # BGR for #38bdf8
            cv2.putText(
                img,
                f"Pred {s:.2f}",
                (x1, min(IMAGE_TARGET_SIZE - 6, y2 + 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (248, 189, 56),
                1,
                cv2.LINE_AA,
            )

        out_path = output_dir / f"test_example_{idx_out:02d}.png"
        cv2.imwrite(str(out_path), img)
        examples_meta.append(
            {
                "filename": out_path.name,
                "path": str(out_path),
                "source_id": rec["id"],
                "series_uid": rec["series_uid"],
                "gt_count": int(len(ground_truths[rec_idx]["boxes"])),
                "pred_count": int(kept),
                "top_score": round(max_score, 4),
            }
        )

    return examples_meta


@torch.no_grad()
def evaluate_model_on_split(
    model: torch.nn.Module,
    records: list[dict[str, Any]],
    device: torch.device,
    iou_threshold: float = TRAINING_CONFIG["eval_iou_threshold"],
    score_threshold: float = TRAINING_CONFIG["eval_score_threshold"],
    nms_iou_threshold: float = INFERENCE_CONFIG["nms_iou_threshold"],
    save_visuals: bool = True,
) -> dict[str, Any]:
    """Run Faster R-CNN on the held-out dataset split and compute authentic detection metrics."""
    dataset = LungNoduleDetectionDataset(records, target_size=IMAGE_TARGET_SIZE, augment=False)
    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0,
        collate_fn=detection_collate_fn,
    )

    model.eval()
    predictions: list[dict[str, np.ndarray]] = []
    ground_truths: list[dict[str, np.ndarray]] = []

    for images, targets in loader:
        images_dev = [img.to(device) for img in images]
        outputs = model(images_dev)
        for out, tgt in zip(outputs, targets):
            boxes = out["boxes"].detach().cpu()
            scores = out["scores"].detach().cpu()
            if len(boxes) > 0:
                keep_idx = nms(boxes, scores, nms_iou_threshold)
                boxes = boxes[keep_idx]
                scores = scores[keep_idx]
            predictions.append({"boxes": boxes.numpy(), "scores": scores.numpy()})
            ground_truths.append({"boxes": tgt["boxes"].cpu().numpy()})

    # Primary IoU=0.50 metrics
    primary_metrics = evaluate_predictions_at_iou(
        predictions=predictions,
        ground_truths=ground_truths,
        iou_threshold=iou_threshold,
        score_threshold=score_threshold,
    )

    # Multi-IoU COCO-style mAP@[0.50:0.95] and mAP@0.25 / mAP@0.50 / mAP@0.75
    iou_sweep_thresholds = [round(0.50 + 0.05 * i, 2) for i in range(10)]
    iou_sweep_aps: dict[str, float] = {}
    for thr in iou_sweep_thresholds:
        res_thr = evaluate_predictions_at_iou(
            predictions=predictions,
            ground_truths=ground_truths,
            iou_threshold=thr,
            score_threshold=score_threshold,
        )
        iou_sweep_aps[f"{thr:.2f}"] = res_thr["ap"]

    ap_025 = evaluate_predictions_at_iou(
        predictions=predictions,
        ground_truths=ground_truths,
        iou_threshold=0.25,
        score_threshold=score_threshold,
    )["ap"]

    coco_map = round(float(np.mean(list(iou_sweep_aps.values()))), 4)
    examples_meta = (
        _save_test_example_visuals(
            test_records=records,
            predictions=predictions,
            ground_truths=ground_truths,
            score_threshold=score_threshold,
        )
        if save_visuals
        else []
    )

    return {
        "num_test_images": len(records),
        "iou_threshold_primary": float(iou_threshold),
        "score_threshold": float(score_threshold),
        "nms_iou_threshold": float(nms_iou_threshold),
        "precision": primary_metrics["precision"],
        "recall": primary_metrics["recall"],
        "f1_score": primary_metrics["f1_score"],
        "mAP_50": primary_metrics["ap"],
        "mAP_25": round(float(ap_025), 4),
        "mAP_50_95": coco_map,
        "mean_iou": primary_metrics["mean_iou"],
        "confusion_counts": {
            "true_positives": primary_metrics["tp"],
            "false_positives": primary_metrics["fp"],
            "false_negatives": primary_metrics["fn"],
            "total_ground_truth_nodules": primary_metrics["total_gt"],
        },
        "iou_sweep_aps": iou_sweep_aps,
        "pr_curve": primary_metrics["pr_curve"],
        "test_examples": examples_meta,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained Faster R-CNN on held-out test set.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--iou", type=float, default=TRAINING_CONFIG["eval_iou_threshold"])
    parser.add_argument("--score", type=float, default=TRAINING_CONFIG["eval_score_threshold"])
    args = parser.parse_args()

    manifest = load_manifest()
    test_records = manifest["splits"]["test"]
    device = get_compute_device(prefer_gpu=True)
    model, _, resolved_device = load_trained_model(args.checkpoint, device=device)

    results = evaluate_model_on_split(
        model=model,
        records=test_records,
        device=resolved_device,
        iou_threshold=args.iou,
        score_threshold=args.score,
        save_visuals=True,
    )

    EVALUATION_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with EVALUATION_RESULTS_PATH.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print("Held-out Test Evaluation Results:")
    print(json.dumps({k: v for k, v in results.items() if k != "test_examples"}, indent=2))


if __name__ == "__main__":
    main()
