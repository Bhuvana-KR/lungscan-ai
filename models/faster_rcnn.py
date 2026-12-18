"""Faster R-CNN (ResNet-50 + FPN) model builder and checkpoint management."""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import Any

import torch
from torchvision.models import ResNet50_Weights
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from config import (
    DEFAULT_CHECKPOINT_PATH,
    INFERENCE_CONFIG,
    NUM_CLASSES,
    REMOTE_HF_FILENAME_ENV,
    REMOTE_HF_REPO_ENV,
    REMOTE_MODEL_URL_ENV,
    TRAINING_CONFIG,
)


class ModelLoadError(RuntimeError):
    """Raised when the trained Faster R-CNN checkpoint is missing or fails to load."""


def get_compute_device(prefer_gpu: bool = True) -> torch.device:
    """Select CUDA GPU if available and requested, otherwise CPU."""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_faster_rcnn_model(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    trainable_backbone_layers: int = TRAINING_CONFIG["trainable_backbone_layers"],
    min_size: int = 512,
    max_size: int = 800,
    box_score_thresh: float = 0.05,
    box_nms_thresh: float = INFERENCE_CONFIG["nms_iou_threshold"],
    box_detections_per_img: int = INFERENCE_CONFIG["max_detections"],
):
    """Initialize Faster R-CNN with ResNet-50 FPN backbone and nodule-adapted anchors."""
    if pretrained:
        model = fasterrcnn_resnet50_fpn(
            weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT,
            trainable_backbone_layers=trainable_backbone_layers,
            min_size=min_size,
            max_size=max_size,
            box_score_thresh=box_score_thresh,
            box_nms_thresh=box_nms_thresh,
            box_detections_per_img=box_detections_per_img,
        )
    else:
        model = fasterrcnn_resnet50_fpn(
            weights=None,
            weights_backbone=ResNet50_Weights.DEFAULT if False else None,
            trainable_backbone_layers=trainable_backbone_layers,
            min_size=min_size,
            max_size=max_size,
            box_score_thresh=box_score_thresh,
            box_nms_thresh=box_nms_thresh,
            box_detections_per_img=box_detections_per_img,
        )

    # Adapt RPN anchor sizes for small-to-medium pulmonary nodules (3 anchors per location)
    anchor_generator = AnchorGenerator(
        sizes=((16,), (32,), (64,), (128,), (256,)),
        aspect_ratios=((0.5, 1.0, 2.0),) * 5,
    )
    model.rpn.anchor_generator = anchor_generator

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def _get_setting(key: str, default: str = "") -> str:
    """Read a deployment setting from environment variables or Streamlit secrets."""
    val = os.getenv(key, "").strip()
    if val:
        return val
    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return default


def _try_download_remote_checkpoint(target_path: Path) -> bool:
    """Optionally download a trained checkpoint from Hugging Face Hub or direct URL."""
    hf_repo = _get_setting(REMOTE_HF_REPO_ENV)
    hf_filename = _get_setting(REMOTE_HF_FILENAME_ENV, "trained_model.pth")
    direct_url = _get_setting(REMOTE_MODEL_URL_ENV)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    if hf_repo:
        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(
                repo_id=hf_repo,
                filename=hf_filename,
                local_dir=str(target_path.parent),
            )
            downloaded_path = Path(downloaded)
            if downloaded_path.resolve() != target_path.resolve():
                downloaded_path.replace(target_path)
            return target_path.exists()
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to download model checkpoint from Hugging Face '{hf_repo}': {exc}"
            ) from exc

    if direct_url:
        try:
            urllib.request.urlretrieve(direct_url, str(target_path))
            return target_path.exists()
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to download model checkpoint from URL '{direct_url}': {exc}"
            ) from exc

    return False


def load_trained_model(
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    device: torch.device | None = None,
) -> tuple[torch.nn.Module, dict[str, Any], torch.device]:
    """Load trained Faster R-CNN checkpoint into evaluation mode on CPU or GPU."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        _try_download_remote_checkpoint(ckpt_path)

    if not ckpt_path.exists():
        raise ModelLoadError(
            f"Trained model checkpoint not found at '{ckpt_path}'. "
            "Run `python -m training.prepare_data` and `python -m training.train` first "
            "to train and save the Faster R-CNN weights."
        )

    resolved_device = device or get_compute_device(prefer_gpu=True)
    try:
        checkpoint = torch.load(ckpt_path, map_location=resolved_device, weights_only=False)
    except Exception as exc:
        raise ModelLoadError(f"Failed to load checkpoint '{ckpt_path}': {exc}") from exc

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        metadata = {k: v for k, v in checkpoint.items() if k != "model_state_dict"}
    elif isinstance(checkpoint, dict):
        state_dict = checkpoint
        metadata = {}
    else:
        raise ModelLoadError("Checkpoint file has an unrecognized format.")

    num_classes = int(metadata.get("num_classes", NUM_CLASSES))
    model = build_faster_rcnn_model(num_classes=num_classes, pretrained=False)
    try:
        model.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        raise ModelLoadError(f"Checkpoint weights do not match Faster R-CNN architecture: {exc}") from exc

    model.to(resolved_device)
    model.eval()
    return model, metadata, resolved_device
