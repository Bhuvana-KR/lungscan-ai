"""Downloadable PDF and JSON analysis report generator for LungScan AI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from config import MEDICAL_DISCLAIMER, PROJECT_INFO, REPORTS_DIR


def _sanitize_pdf_text(text: str) -> str:
    """Keep text strictly Latin-1 compatible for standard FPDF core fonts."""
    return (
        str(text)
        .replace("–", "-")
        .replace("—", "-")
        .replace("≥", ">=")
        .replace("≤", "<=")
        .encode("latin-1", errors="replace")
        .decode("latin-1")
    )


def generate_pdf_report(record: dict[str, Any], output_dir: Path = REPORTS_DIR) -> Path:
    """Generate a structured PDF radiology-research report with embedded scan comparison."""
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos

    output_dir.mkdir(parents=True, exist_ok=True)
    scan_id = record["scan_id"]
    pdf_path = output_dir / f"{scan_id}_report.pdf"

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header Banner
    pdf.set_fill_color(10, 18, 40)
    pdf.rect(0, 0, 210, 32, style="F")
    pdf.set_xy(14, 8)
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(56, 189, 248)
    pdf.cell(
        0,
        8,
        _sanitize_pdf_text(f"{PROJECT_INFO['app_name']} - CT Nodule Detection Report"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.set_x(14)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(203, 213, 225)
    pdf.cell(
        0,
        6,
        _sanitize_pdf_text(
            f"{PROJECT_INFO['project_title']} | {PROJECT_INFO['institution']} ({PROJECT_INFO['academic_year']})"
        ),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    pdf.set_y(38)
    pdf.set_text_color(15, 23, 42)

    # Scan Metadata Grid
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 7, "1. Scan & Model Metadata", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    meta_rows = [
        ("Report / Scan ID", scan_id),
        ("Filename", record["filename"]),
        ("Source Format & Resolution", f"{record['source_format']} ({record['image_width']} x {record['image_height']} px)"),
        ("Analysis Timestamp", record["analyzed_at"]),
        ("Model Architecture", PROJECT_INFO["model_architecture"]),
        ("Confidence Threshold", f"{record['confidence_threshold'] * 100:.0f}%"),
        ("Processing Time & Device", f"{record['processing_time_ms']:.1f} ms ({record['device_used'].upper()})"),
        ("Detection Status", record["status"]),
        ("Suspicious Regions Found", str(record["num_detections"])),
        (
            "Highest Confidence",
            f"{record['highest_confidence'] * 100:.2f}%" if record["num_detections"] > 0 else "N/A",
        ),
    ]
    for label, val in meta_rows:
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(58, 6, _sanitize_pdf_text(label + ":"), border=0)
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(0, 6, _sanitize_pdf_text(val), border=0, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.ln(4)

    # Side-by-side Images
    orig_path = Path(record.get("original_image_path", ""))
    ann_path = Path(record.get("annotated_image_path", ""))
    if orig_path.exists() and ann_path.exists():
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(
            0,
            7,
            "2. Visual Comparison (Original vs Faster R-CNN Output)",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        y_img = pdf.get_y() + 2
        pdf.set_font("Helvetica", "B", 9)
        pdf.text(14, y_img, "Original CT Scan")
        pdf.text(110, y_img, "AI Detection Output")
        pdf.image(str(orig_path), x=14, y=y_img + 2, w=86)
        pdf.image(str(ann_path), x=110, y=y_img + 2, w=86)
        pdf.set_y(y_img + 92)

    # Detections Table
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 7, "3. Region-Level Detection Summary", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    detections = record.get("detections", [])
    if detections:
        pdf.set_fill_color(226, 232, 240)
        pdf.set_font("Helvetica", "B", 9)
        headers = ["ID", "Finding Label", "Confidence", "BBox [x1, y1, x2, y2]", "Size (px)"]
        widths = [12, 54, 26, 62, 28]
        for h_txt, w_mm in zip(headers, widths):
            pdf.cell(w_mm, 7, h_txt, border=1, fill=True)
        pdf.ln()

        pdf.set_font("Helvetica", "", 9)
        for det in detections:
            x1, y1, x2, y2 = det["bbox_xyxy"]
            pdf.cell(12, 6, f"#{det['region_id']}", border=1)
            pdf.cell(54, 6, _sanitize_pdf_text(det["label"]), border=1)
            pdf.cell(26, 6, f"{det['confidence'] * 100:.2f}%", border=1)
            pdf.cell(62, 6, f"[{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}]", border=1)
            pdf.cell(
                28,
                6,
                f"{det['width_px']:.0f} x {det['height_px']:.0f}",
                border=1,
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
            )
    else:
        pdf.set_font("Helvetica", "I", 10)
        pdf.multi_cell(
            0,
            6,
            _sanitize_pdf_text(
                f"No suspicious regions were detected above the selected confidence threshold "
                f"({record['confidence_threshold'] * 100:.0f}%). This result does NOT rule out "
                "pulmonary pathology or confirm a cancer-free scan."
            ),
        )

    pdf.ln(5)

    # Academic Attribution & Medical Disclaimer
    pdf.set_fill_color(254, 243, 199)
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(
        0,
        6,
        "Medical & Academic Disclaimer",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
        fill=True,
    )
    pdf.set_font("Helvetica", "", 8)
    pdf.multi_cell(0, 5, _sanitize_pdf_text(MEDICAL_DISCLAIMER), border=1)
    pdf.ln(2)
    pdf.set_font("Helvetica", "", 8)
    pdf.set_text_color(100, 116, 139)
    pdf.cell(
        0,
        5,
        _sanitize_pdf_text(
            f"Prepared by {PROJECT_INFO['student_name']} (USN: {PROJECT_INFO['usn']}) | "
            f"{PROJECT_INFO['department']}, {PROJECT_INFO['institution']}"
        ),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    pdf.output(str(pdf_path))
    return pdf_path


def generate_json_report(record: dict[str, Any]) -> str:
    """Return a clean JSON string report for download."""
    payload = {
        "project": PROJECT_INFO,
        "disclaimer": MEDICAL_DISCLAIMER,
        "scan_report": {
            "scan_id": record["scan_id"],
            "filename": record["filename"],
            "source_format": record["source_format"],
            "resolution": [record["image_width"], record["image_height"]],
            "analyzed_at": record["analyzed_at"],
            "confidence_threshold": record["confidence_threshold"],
            "processing_time_ms": record["processing_time_ms"],
            "device_used": record["device_used"],
            "status": record["status"],
            "num_detections": record["num_detections"],
            "highest_confidence": record["highest_confidence"],
            "detections": record.get("detections", []),
        },
    }
    return json.dumps(payload, indent=2)
