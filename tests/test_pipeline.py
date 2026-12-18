"""End-to-end automated verification tests for LungScan AI."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from config import DEFAULT_CHECKPOINT_PATH, EVALUATION_RESULTS_PATH, TRAINING_HISTORY_PATH
from models.faster_rcnn import build_faster_rcnn_model, load_trained_model
from models.inference import run_ct_inference
from training.evaluate import evaluate_predictions_at_iou
from utils.history_manager import HistoryManager
from utils.image_processing import (
    ImageLoadError,
    apply_ct_lung_window,
    extract_bboxes_from_mask,
    load_ct_image_from_bytes,
)
from utils.report_generator import generate_json_report, generate_pdf_report


def test_lung_windowing_and_mask_bbox_extraction() -> None:
    hu = np.array([[-1500.0, -600.0, 150.0, 800.0]], dtype=np.float32)
    win = apply_ct_lung_window(hu)
    assert win.dtype == np.uint8
    assert win[0, 0] == 0
    assert win[0, 2] == 255
    assert win[0, 3] == 255

    mask = np.zeros((128, 128), dtype=np.uint8)
    mask[30:50, 40:64] = 255
    boxes = extract_bboxes_from_mask(mask, min_box_size=4, pad_px=2)
    assert len(boxes) == 1
    assert boxes[0] == [38.0, 28.0, 66.0, 52.0]


def test_image_loading_and_error_handling() -> None:
    with pytest.raises(ImageLoadError):
        load_ct_image_from_bytes(b"", "empty.png")

    with pytest.raises(ImageLoadError):
        load_ct_image_from_bytes(b"not-an-image", "corrupt.png")

    with pytest.raises(ImageLoadError):
        load_ct_image_from_bytes(b"abc", "unsupported.exe")

    arr = np.full((256, 256), 120, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    loaded = load_ct_image_from_bytes(buf.getvalue(), "slice.png")
    assert loaded.rgb_uint8.shape == (256, 256, 3)
    assert loaded.original_size == (256, 256)
    assert loaded.source_format == "PNG"


def test_faster_rcnn_forward_shape_cpu() -> None:
    model = build_faster_rcnn_model(pretrained=False)
    model.eval()
    x = [torch.rand(3, 256, 256)]
    with torch.no_grad():
        out = model(x)
    assert len(out) == 1
    assert "boxes" in out[0] and "scores" in out[0] and "labels" in out[0]


def test_evaluation_ap_math_exactness() -> None:
    preds = [{"boxes": np.array([[10.0, 10.0, 50.0, 50.0]]), "scores": np.array([0.92])}]
    gts = [{"boxes": np.array([[10.0, 10.0, 50.0, 50.0]])}]
    res = evaluate_predictions_at_iou(preds, gts, iou_threshold=0.5, score_threshold=0.5)
    assert res["ap"] == 1.0
    assert res["precision"] == 1.0
    assert res["recall"] == 1.0
    assert res["mean_iou"] == 1.0


def test_trained_checkpoint_inference_history_and_reports(tmp_path: Path) -> None:
    if not DEFAULT_CHECKPOINT_PATH.exists():
        pytest.skip("Trained model checkpoint not present yet.")

    model, meta, device = load_trained_model(DEFAULT_CHECKPOINT_PATH)
    assert "epoch" in meta

    # Run inference on a real sample scan if available, else synthetic 512x512 CT slice
    sample_pngs = sorted((Path(__file__).resolve().parent.parent / "data" / "samples").glob("*.png"))
    if sample_pngs:
        loaded = load_ct_image_from_bytes(sample_pngs[0].read_bytes(), sample_pngs[0].name)
    else:
        arr = np.zeros((512, 512, 3), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        loaded = load_ct_image_from_bytes(buf.getvalue(), "synthetic.png")

    out_low = run_ct_inference(model, loaded, device, confidence_threshold=0.25)
    out_high = run_ct_inference(model, loaded, device, confidence_threshold=0.95)
    assert out_low.annotated_rgb is not None
    assert len(out_low.annotated_png_bytes) > 0
    assert out_low.num_detections >= out_high.num_detections

    hist = HistoryManager(db_path=tmp_path / "hist.db")
    rec = hist.save_record(filename="test_ct.png", source_format="PNG", inference_output=out_low)
    assert rec["scan_id"].startswith("SCN-")
    stats = hist.get_summary_stats()
    assert stats["total_scans"] == 1

    pdf_path = generate_pdf_report(rec, output_dir=tmp_path / "reports")
    assert pdf_path.exists() and pdf_path.stat().st_size > 500

    json_str = generate_json_report(rec)
    parsed = json.loads(json_str)
    assert parsed["scan_report"]["scan_id"] == rec["scan_id"]


def test_training_and_evaluation_artifacts_present() -> None:
    if not DEFAULT_CHECKPOINT_PATH.exists():
        pytest.skip("Training not yet executed.")
    assert TRAINING_HISTORY_PATH.exists()
    assert EVALUATION_RESULTS_PATH.exists()
