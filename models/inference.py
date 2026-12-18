"""Faster R-CNN inference pipeline with configurable threshold and NMS filtering."""

from __future__ import annotations

import io
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision.ops import nms

from config import IMAGE_TARGET_SIZE, INFERENCE_CONFIG, LABEL_DISPLAY_NAME
from utils.image_processing import (
    LoadedCTImage,
    preprocess_for_model,
    resize_image_and_boxes,
)
from utils.visualization import draw_detections_on_image


@dataclass
class DetectedRegion:
    """Single detected suspicious lung region."""

    region_id: int
    label: str
    confidence: float
    bbox_xyxy: list[float]  # [x1, y1, x2, y2] in original image pixel coordinates
    width_px: float
    height_px: float
    area_px: float
    center_xy: tuple[float, float]


@dataclass
class InferenceOutput:
    """Complete output of Faster R-CNN inference on a single CT scan."""

    detections: list[DetectedRegion] = field(default_factory=list)
    annotated_rgb: np.ndarray | None = None
    annotated_png_bytes: bytes = b""
    original_png_bytes: bytes = b""
    confidence_threshold: float = INFERENCE_CONFIG["default_confidence_threshold"]
    nms_iou_threshold: float = INFERENCE_CONFIG["nms_iou_threshold"]
    processing_time_ms: float = 0.0
    device_used: str = "cpu"
    image_size: tuple[int, int] = (0, 0)  # (width, height)

    @property
    def num_detections(self) -> int:
        return len(self.detections)

    @property
    def highest_confidence(self) -> float:
        if not self.detections:
            return 0.0
        return max(d.confidence for d in self.detections)


def _rgb_to_png_bytes(rgb_uint8: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb_uint8, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


@torch.no_grad()
def run_ct_inference(
    model: torch.nn.Module,
    loaded_image: LoadedCTImage,
    device: torch.device,
    confidence_threshold: float = INFERENCE_CONFIG["default_confidence_threshold"],
    nms_iou_threshold: float = INFERENCE_CONFIG["nms_iou_threshold"],
    max_detections: int = INFERENCE_CONFIG["max_detections"],
) -> InferenceOutput:
    """Preprocess CT slice, run Faster R-CNN inference, apply threshold + NMS, and annotate."""
    t_start = time.perf_counter()

    orig_rgb = loaded_image.rgb_uint8
    orig_w, orig_h = loaded_image.original_size

    # Match training input resolution (512x512) and rescale boxes back to original dimensions
    resized_rgb, _ = resize_image_and_boxes(orig_rgb, [], target_size=IMAGE_TARGET_SIZE)
    chw = preprocess_for_model(resized_rgb)
    tensor_img = torch.from_numpy(chw).float().to(device)

    model.eval()
    raw_outputs: list[dict[str, torch.Tensor]] = model([tensor_img])
    out = raw_outputs[0]

    boxes = out["boxes"].detach().cpu()
    scores = out["scores"].detach().cpu()

    # Confidence threshold filtering
    keep_conf = scores >= float(confidence_threshold)
    boxes = boxes[keep_conf]
    scores = scores[keep_conf]

    # Non-Maximum Suppression filtering
    if len(boxes) > 0:
        keep_nms = nms(boxes, scores, float(nms_iou_threshold))
        keep_nms = keep_nms[:max_detections]
        boxes = boxes[keep_nms]
        scores = scores[keep_nms]

    sx = orig_w / float(IMAGE_TARGET_SIZE)
    sy = orig_h / float(IMAGE_TARGET_SIZE)

    detections: list[DetectedRegion] = []
    for idx, (box_t, score_t) in enumerate(zip(boxes, scores), start=1):
        x1 = max(0.0, min(float(orig_w), float(box_t[0].item()) * sx))
        y1 = max(0.0, min(float(orig_h), float(box_t[1].item()) * sy))
        x2 = max(0.0, min(float(orig_w), float(box_t[2].item()) * sx))
        y2 = max(0.0, min(float(orig_h), float(box_t[3].item()) * sy))
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        if bw < 1.0 or bh < 1.0:
            continue
        detections.append(
            DetectedRegion(
                region_id=idx,
                label=LABEL_DISPLAY_NAME,
                confidence=round(float(score_t.item()), 4),
                bbox_xyxy=[round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                width_px=round(bw, 1),
                height_px=round(bh, 1),
                area_px=round(bw * bh, 1),
                center_xy=(round((x1 + x2) / 2.0, 1), round((y1 + y2) / 2.0, 1)),
            )
        )

    annotated_rgb = draw_detections_on_image(orig_rgb, detections)
    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

    return InferenceOutput(
        detections=detections,
        annotated_rgb=annotated_rgb,
        annotated_png_bytes=_rgb_to_png_bytes(annotated_rgb),
        original_png_bytes=_rgb_to_png_bytes(orig_rgb),
        confidence_threshold=float(confidence_threshold),
        nms_iou_threshold=float(nms_iou_threshold),
        processing_time_ms=elapsed_ms,
        device_used=str(device),
        image_size=(orig_w, orig_h),
    )
