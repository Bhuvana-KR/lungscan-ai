"""Bounding-box rendering and Plotly dark-navy medical dashboard charts."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import plotly.graph_objects as go

if TYPE_CHECKING:
    from models.inference import DetectedRegion

_PLOTLY_BG = "rgba(15, 23, 42, 0.0)"
_PLOTLY_GRID = "rgba(148, 163, 184, 0.14)"
_PLOTLY_TEXT = "#cbd5e1"


def draw_detections_on_image(
    rgb_uint8: np.ndarray,
    detections: list[DetectedRegion],
) -> np.ndarray:
    """Draw clean medical-AI bounding boxes, corner brackets, and confidence badges."""
    canvas = rgb_uint8.copy()
    if not detections:
        return canvas

    overlay = canvas.copy()
    h, w = canvas.shape[:2]
    scale = max(min(h, w) / 512.0, 0.75)

    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox_xyxy]
        conf = det.confidence
        # High confidence >= 0.75: vivid coral/amber; >= 0.50: electric cyan; < 0.50: soft sky
        if conf >= 0.75:
            color = (251, 113, 133)  # RGB rose/coral #fb7185
        elif conf >= 0.50:
            color = (34, 211, 238)  # RGB cyan #22d3ee
        else:
            color = (167, 139, 250)  # RGB violet #a78bfa

        # Subtle translucent ROI highlight
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)

    canvas = cv2.addWeighted(overlay, 0.14, canvas, 0.86, 0)

    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox_xyxy]
        conf = det.confidence
        if conf >= 0.75:
            color = (251, 113, 133)
        elif conf >= 0.50:
            color = (34, 211, 238)
        else:
            color = (167, 139, 250)

        thickness = max(2, int(round(2 * scale)))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness, lineType=cv2.LINE_AA)

        # Corner brackets for radiology HUD clarity
        corner_len = max(6, min(14, (x2 - x1) // 3, (y2 - y1) // 3))
        ct = thickness + 1
        for (cx, cy, dx, dy) in (
            (x1, y1, 1, 1),
            (x2, y1, -1, 1),
            (x1, y2, 1, -1),
            (x2, y2, -1, -1),
        ):
            cv2.line(canvas, (cx, cy), (cx + dx * corner_len, cy), color, ct, lineType=cv2.LINE_AA)
            cv2.line(canvas, (cx, cy), (cx, cy + dy * corner_len), color, ct, lineType=cv2.LINE_AA)

        # Label pill positioned inside frame bounds
        label_txt = f"#{det.region_id} {conf * 100:.1f}%"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.48 * scale
        (tw, th), baseline = cv2.getTextSize(label_txt, font, font_scale, 1)
        pad_x, pad_y = 6, 4
        pill_w = tw + 2 * pad_x
        pill_h = th + baseline + 2 * pad_y

        px1 = max(0, min(w - pill_w, x1))
        py1 = y1 - pill_h - 3 if y1 - pill_h - 3 >= 0 else min(h - pill_h, y2 + 3)
        px2 = min(w, px1 + pill_w)
        py2 = min(h, py1 + pill_h)

        cv2.rectangle(canvas, (px1, py1), (px2, py2), (10, 15, 30), -1)
        cv2.rectangle(canvas, (px1, py1), (px2, py2), color, 1, lineType=cv2.LINE_AA)
        cv2.putText(
            canvas,
            label_txt,
            (px1 + pad_x, py2 - pad_y - baseline + 1),
            font,
            font_scale,
            (248, 250, 252),
            1,
            cv2.LINE_AA,
        )

    return canvas


def _base_layout(title: str, xaxis_title: str, yaxis_title: str, height: int = 340) -> dict[str, Any]:
    return {
        "title": {"text": title, "font": {"color": "#f8fafc", "size": 15}},
        "paper_bgcolor": _PLOTLY_BG,
        "plot_bgcolor": "rgba(5, 8, 22, 0.45)",
        "height": height,
        "margin": {"l": 50, "r": 24, "t": 48, "b": 46},
        "font": {"color": _PLOTLY_TEXT, "family": "Plus Jakarta Sans, sans-serif"},
        "xaxis": {
            "title": xaxis_title,
            "gridcolor": _PLOTLY_GRID,
            "zerolinecolor": _PLOTLY_GRID,
        },
        "yaxis": {
            "title": yaxis_title,
            "gridcolor": _PLOTLY_GRID,
            "zerolinecolor": _PLOTLY_GRID,
        },
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "font": {"size": 11},
        },
    }


def plot_loss_curves(history: list[dict[str, Any]]) -> go.Figure:
    """Plot Training Loss and Validation Loss curves across epochs."""
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=train_loss,
            mode="lines+markers",
            name="Training Loss",
            line={"color": "#22d3ee", "width": 3},
            marker={"size": 7},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=val_loss,
            mode="lines+markers",
            name="Validation Loss",
            line={"color": "#a78bfa", "width": 3},
            marker={"size": 7},
        )
    )
    fig.update_layout(**_base_layout("Training vs Validation Loss", "Epoch", "Total Faster R-CNN Loss"))
    return fig


def plot_validation_metrics_curves(history: list[dict[str, Any]]) -> go.Figure:
    """Plot Validation Precision, Recall, and mAP@0.50 across epochs."""
    epochs = [h["epoch"] for h in history]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=[h["val_map_50"] * 100 for h in history],
            mode="lines+markers",
            name="mAP@0.50 (%)",
            line={"color": "#38bdf8", "width": 3},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=[h["val_precision"] * 100 for h in history],
            mode="lines+markers",
            name="Precision (%)",
            line={"color": "#34d399", "width": 2.5},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=[h["val_recall"] * 100 for h in history],
            mode="lines+markers",
            name="Recall (%)",
            line={"color": "#fbbf24", "width": 2.5},
        )
    )
    layout = _base_layout("Validation Metrics Progression", "Epoch", "Score (%)")
    layout["yaxis"]["range"] = [0, 105]
    fig.update_layout(**layout)
    return fig


def plot_precision_recall_curve(eval_results: dict[str, Any]) -> go.Figure:
    """Plot Precision & Recall across confidence thresholds from held-out test set."""
    pr_pts = eval_results.get("pr_curve", [])
    thresholds = [p["threshold"] for p in pr_pts]
    precisions = [p["precision"] * 100 for p in pr_pts]
    recalls = [p["recall"] * 100 for p in pr_pts]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=thresholds,
            y=precisions,
            mode="lines+markers",
            name="Precision (%)",
            line={"color": "#22d3ee", "width": 3},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=thresholds,
            y=recalls,
            mode="lines+markers",
            name="Recall (%)",
            line={"color": "#a78bfa", "width": 3},
        )
    )
    layout = _base_layout(
        f"Test Precision & Recall vs Confidence Threshold (IoU ≥ {eval_results.get('iou_threshold_primary', 0.5):.2f})",
        "Confidence Threshold",
        "Percentage (%)",
    )
    layout["yaxis"]["range"] = [0, 105]
    fig.update_layout(**layout)
    return fig


def plot_map_iou_sweep(eval_results: dict[str, Any]) -> go.Figure:
    """Plot Average Precision across IoU thresholds (0.50 to 0.95) plus mAP@0.25."""
    sweep = eval_results.get("iou_sweep_aps", {})
    labels = ["0.25"] + list(sweep.keys())
    values = [eval_results.get("mAP_25", 0.0) * 100] + [v * 100 for v in sweep.values()]

    colors = ["#34d399" if lbl == "0.50" else "#38bdf8" for lbl in labels]
    fig = go.Figure(
        go.Bar(
            x=[f"IoU {l}" for l in labels],
            y=values,
            marker_color=colors,
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
            textfont={"color": "#e2e8f0", "size": 11},
        )
    )
    layout = _base_layout("mAP Across IoU Overlap Thresholds", "IoU Threshold", "Average Precision (%)")
    layout["yaxis"]["range"] = [0, 112]
    layout["showlegend"] = False
    fig.update_layout(**layout)
    return fig


def plot_detection_confusion_matrix(confusion_counts: dict[str, int]) -> go.Figure:
    """Render an object-detection outcome matrix (TP, FP, FN) on held-out test nodules."""
    tp = int(confusion_counts.get("true_positives", 0))
    fp = int(confusion_counts.get("false_positives", 0))
    fn = int(confusion_counts.get("false_negatives", 0))

    z = [[tp, fn], [fp, 0]]
    text = [
        [f"True Positive<br><b>{tp}</b>", f"False Negative<br><b>{fn}</b>"],
        [f"False Positive<br><b>{fp}</b>", "Background<br><i>N/A (OD)</i>"],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted: Nodule", "Predicted: Background"],
            y=["Actual: Nodule", "Actual: Background"],
            text=text,
            texttemplate="%{text}",
            textfont={"size": 13, "color": "#f8fafc"},
            colorscale=[
                [0.0, "#0f172a"],
                [0.5, "#0369a1"],
                [1.0, "#06b6d4"],
            ],
            showscale=False,
        )
    )
    layout = _base_layout(
        "Object-Detection Confusion Matrix (IoU ≥ 0.50)",
        "Model Prediction",
        "Ground Truth Annotation",
        height=320,
    )
    layout["yaxis"]["autorange"] = "reversed"
    fig.update_layout(**layout)
    return fig
