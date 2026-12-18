"""LungScan AI — Intelligent Lung Nodule Detection System Powered by Faster R-CNN."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import streamlit as st
from PIL import Image

from config import (
    ASSETS_DIR,
    DEFAULT_CHECKPOINT_PATH,
    EVALUATION_RESULTS_PATH,
    INFERENCE_CONFIG,
    MEDICAL_DISCLAIMER,
    PROCESSED_DATA_DIR,
    PROJECT_INFO,
    SAMPLES_DIR,
    TRAINING_HISTORY_PATH,
)
from models.faster_rcnn import ModelLoadError, load_trained_model
from models.inference import InferenceOutput, run_ct_inference
from utils.history_manager import HistoryManager
from utils.image_processing import ImageLoadError, load_ct_image_from_bytes, load_ct_image_from_path
from utils.report_generator import generate_json_report, generate_pdf_report
from utils.visualization import (
    plot_detection_confusion_matrix,
    plot_loss_curves,
    plot_map_iou_sweep,
    plot_precision_recall_curve,
    plot_validation_metrics_curves,
)

# ---------------------------------------------------------------------------
# Page Config (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=f"{PROJECT_INFO['app_name']} · Lung Nodule Detection",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ---------------------------------------------------------------------------
# Custom Dark-Navy Glassmorphic Medical AI Theme CSS
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        :root {
            --bg-canvas: #050816;
            --bg-card: rgba(15, 23, 42, 0.72);
            --bg-card-strong: rgba(15, 23, 42, 0.88);
            --border-subtle: rgba(148, 163, 184, 0.18);
            --border-glow: rgba(56, 189, 248, 0.35);
            --text-primary: #f8fafc;
            --text-secondary: #cbd5e1;
            --text-muted: #94a3b8;
            --accent-cyan: #22d3ee;
            --accent-sky: #38bdf8;
            --accent-violet: #a78bfa;
            --accent-emerald: #10b981;
            --accent-amber: #f59e0b;
            --accent-rose: #fb7185;
        }

        /* Hide default Streamlit chrome while keeping responsiveness */
        #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {
            display: none !important;
        }
        header[data-testid="stHeader"] {
            background: transparent !important;
            height: 0.5rem !important;
        }

        html, body, [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(circle at 12% 8%, rgba(34, 211, 238, 0.16) 0%, transparent 38%),
                radial-gradient(circle at 88% 12%, rgba(139, 92, 246, 0.14) 0%, transparent 36%),
                radial-gradient(circle at 50% 95%, rgba(16, 185, 129, 0.10) 0%, transparent 40%),
                #050816 !important;
            color: var(--text-primary) !important;
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        }

        .block-container {
            max-width: 1320px !important;
            padding-top: 1.4rem !important;
            padding-bottom: 2.5rem !important;
        }

        h1, h2, h3, h4, p, span, label, div {
            font-family: 'Plus Jakarta Sans', sans-serif;
        }
        .mono {
            font-family: 'JetBrains Mono', monospace !important;
        }

        /* Hero Banner */
        .hero-wrap {
            position: relative;
            overflow: hidden;
            border-radius: 24px;
            padding: 1.75rem 2rem;
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.92) 0%, rgba(12, 20, 44, 0.86) 60%, rgba(23, 18, 52, 0.88) 100%);
            border: 1px solid rgba(56, 189, 248, 0.24);
            box-shadow: 0 20px 50px rgba(2, 6, 23, 0.65), inset 0 1px 0 rgba(255, 255, 255, 0.06);
            margin-bottom: 1.25rem;
        }
        .hero-orb-1 {
            position: absolute; top: -60px; right: -40px; width: 220px; height: 220px;
            background: radial-gradient(circle, rgba(34, 211, 238, 0.22), transparent 70%);
            filter: blur(18px); pointer-events: none;
        }
        .hero-orb-2 {
            position: absolute; bottom: -80px; left: 25%; width: 260px; height: 260px;
            background: radial-gradient(circle, rgba(139, 92, 246, 0.18), transparent 70%);
            filter: blur(22px); pointer-events: none;
        }
        .status-pill {
            display: inline-flex; align-items: center; gap: 8px;
            padding: 5px 14px; border-radius: 999px;
            font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.35);
            color: #6ee7b7;
            margin-bottom: 0.75rem;
        }
        .status-pill.warn {
            background: rgba(245, 158, 11, 0.12);
            border-color: rgba(245, 158, 11, 0.38);
            color: #fcd34d;
        }
        .pulse-dot {
            width: 8px; height: 8px; border-radius: 50%;
            background: #10b981;
            box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7);
            animation: pulseGlow 2s infinite;
        }
        .status-pill.warn .pulse-dot {
            background: #f59e0b;
            animation: none;
        }
        @keyframes pulseGlow {
            0% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }
            70% { box-shadow: 0 0 0 8px rgba(16, 185, 129, 0); }
            100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
        }
        .hero-title {
            font-size: 2.25rem; font-weight: 800; line-height: 1.15; margin: 0.15rem 0 0.35rem 0;
            background: linear-gradient(95deg, #f8fafc 0%, #38bdf8 48%, #a78bfa 100%);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        }
        .hero-subtitle {
            color: #cbd5e1; font-size: 1.0rem; margin-bottom: 1rem; max-width: 780px;
        }
        .arch-pills {
            display: flex; flex-wrap: wrap; gap: 8px;
        }
        .arch-pill {
            padding: 5px 12px; border-radius: 999px; font-size: 0.78rem; font-weight: 600;
            background: rgba(30, 41, 59, 0.75);
            border: 1px solid rgba(148, 163, 184, 0.22);
            color: #7dd3fc;
        }

        /* Glass Cards & KPI Strip */
        .glass-card {
            background: var(--bg-card);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid var(--border-subtle);
            border-radius: 18px;
            padding: 1.25rem 1.35rem;
            box-shadow: 0 12px 32px rgba(2, 6, 23, 0.45);
            transition: border-color 0.25s ease, transform 0.25s ease;
        }
        .glass-card:hover {
            border-color: rgba(56, 189, 248, 0.36);
        }
        .kpi-card {
            background: linear-gradient(180deg, rgba(15, 23, 42, 0.84) 0%, rgba(15, 23, 42, 0.64) 100%);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 18px;
            padding: 1.05rem 1.2rem;
            box-shadow: 0 10px 26px rgba(2, 6, 23, 0.4);
            transition: all 0.2s ease;
            height: 100%;
        }
        .kpi-card:hover {
            border-color: rgba(56, 189, 248, 0.42);
            transform: translateY(-2px);
        }
        .kpi-label {
            font-size: 0.74rem; font-weight: 700; letter-spacing: 0.08em;
            text-transform: uppercase; color: #94a3b8; margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 1.75rem; font-weight: 700; color: #38bdf8; line-height: 1.15;
        }
        .kpi-sub {
            font-size: 0.78rem; color: #94a3b8; margin-top: 0.3rem;
        }

        /* Section headers */
        .section-heading {
            font-size: 0.82rem; font-weight: 700; letter-spacing: 0.1em;
            text-transform: uppercase; color: #7dd3fc; margin: 0.4rem 0 0.75rem 0;
        }

        /* Pre-analysis Waiting Radar */
        .waiting-shell {
            border: 1px dashed rgba(56, 189, 248, 0.35);
            border-radius: 20px;
            background: rgba(15, 23, 42, 0.55);
            padding: 2.5rem 1.5rem;
            text-align: center;
        }
        .radar-core {
            width: 78px; height: 78px; margin: 0 auto 1.1rem auto; border-radius: 50%;
            background: radial-gradient(circle, rgba(34, 211, 238, 0.28), rgba(59, 130, 246, 0.12));
            border: 1px solid rgba(56, 189, 248, 0.5);
            display: flex; align-items: center; justify-content: center;
            font-size: 2rem;
            box-shadow: 0 0 30px rgba(34, 211, 238, 0.22);
        }
        .step-chips {
            display: flex; flex-wrap: wrap; justify-content: center; gap: 8px; margin-top: 1.2rem;
        }
        .step-chip {
            padding: 5px 11px; border-radius: 999px; font-size: 0.76rem;
            background: rgba(30, 41, 59, 0.8); border: 1px solid rgba(148, 163, 184, 0.2);
            color: #cbd5e1;
        }

        /* Result Verdict Banner */
        .verdict-shell {
            border-radius: 18px;
            padding: 1.15rem 1.3rem;
            margin-bottom: 1rem;
            border: 1px solid rgba(148, 163, 184, 0.2);
            background: rgba(15, 23, 42, 0.82);
        }
        .verdict-shell.detected {
            border-color: rgba(251, 113, 133, 0.45);
            box-shadow: 0 0 32px rgba(244, 63, 94, 0.12);
        }
        .verdict-shell.clear {
            border-color: rgba(16, 185, 129, 0.45);
            box-shadow: 0 0 32px rgba(16, 185, 129, 0.10);
        }
        .badge-pill {
            display: inline-flex; align-items: center; gap: 6px;
            padding: 4px 12px; border-radius: 999px; font-size: 0.78rem; font-weight: 700;
        }
        .badge-detected {
            background: rgba(244, 63, 94, 0.16); border: 1px solid rgba(251, 113, 133, 0.45); color: #fda4af;
        }
        .badge-clear {
            background: rgba(16, 185, 129, 0.16); border: 1px solid rgba(52, 211, 153, 0.45); color: #6ee7b7;
        }

        /* Disclaimer Box */
        .disclaimer-box {
            border-radius: 16px;
            padding: 1rem 1.25rem;
            background: rgba(245, 158, 11, 0.08);
            border: 1px solid rgba(245, 158, 11, 0.30);
            color: #fde68a;
            font-size: 0.84rem;
            line-height: 1.5;
            margin-top: 1.5rem;
        }

        /* Primary Button & Navigation Polish */
        div.stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #06b6d4 0%, #3b82f6 55%, #8b5cf6 100%) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 12px !important;
            font-weight: 700 !important;
            letter-spacing: 0.02em !important;
            box-shadow: 0 8px 24px rgba(59, 130, 246, 0.35) !important;
            transition: transform 0.15s ease, box-shadow 0.15s ease !important;
        }
        div.stButton > button[kind="primary"]:hover {
            transform: translateY(-1px) !important;
            box-shadow: 0 10px 28px rgba(34, 211, 238, 0.45) !important;
        }
        div.stButton > button[kind="secondary"], div.stDownloadButton > button {
            background: rgba(30, 41, 59, 0.78) !important;
            color: #e2e8f0 !important;
            border: 1px solid rgba(148, 163, 184, 0.24) !important;
            border-radius: 12px !important;
            font-weight: 600 !important;
        }
        div.stButton > button[kind="secondary"]:hover, div.stDownloadButton > button:hover {
            border-color: rgba(56, 189, 248, 0.55) !important;
            color: #7dd3fc !important;
        }

        /* Navigation Pill Bar */
        div[data-testid="stRadio"] > div[role="radiogroup"] {
            display: flex !important;
            flex-direction: row !important;
            flex-wrap: wrap !important;
            gap: 8px !important;
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 16px;
            padding: 6px;
            margin-bottom: 1.2rem;
        }
        div[data-testid="stRadio"] > div[role="radiogroup"] > label {
            background: transparent;
            border-radius: 11px;
            padding: 8px 16px !important;
            margin: 0 !important;
            border: 1px solid transparent;
            transition: all 0.2s ease;
        }
        div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) {
            background: linear-gradient(90deg, rgba(6, 182, 212, 0.22), rgba(59, 130, 246, 0.22)) !important;
            border: 1px solid rgba(56, 189, 248, 0.45) !important;
            color: #f8fafc !important;
        }
        div[data-testid="stRadio"] > div[role="radiogroup"] > label > div:first-child {
            display: none !important;
        }

        /* File uploader styling */
        [data-testid="stFileUploaderDropzone"] {
            background: rgba(15, 23, 42, 0.65) !important;
            border: 1px dashed rgba(56, 189, 248, 0.42) !important;
            border-radius: 16px !important;
        }

        /* Compact metrics so values never truncate in narrow columns */
        [data-testid="stMetric"] {
            background: rgba(15, 23, 42, 0.65);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 14px;
            padding: 0.7rem 0.85rem;
        }
        [data-testid="stMetricLabel"] p {
            font-size: 0.74rem !important;
            color: #94a3b8 !important;
            white-space: nowrap !important;
        }
        [data-testid="stMetricValue"] {
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 1.35rem !important;
            color: #38bdf8 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Cached Loaders & Artifact Helpers (never fabricate metrics)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_cached_model():
    """Load trained Faster R-CNN model once per server lifecycle."""
    return load_trained_model(DEFAULT_CHECKPOINT_PATH)


@st.cache_resource(show_spinner=False)
def get_history_manager() -> HistoryManager:
    return HistoryManager()


def load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def _build_confidence_gauge_svg(score_pct: float, has_detections: bool) -> str:
    """Render an SVG circular confidence gauge without leading Markdown code-block indentation."""
    radius = 42
    circumference = 2 * 3.1415926 * radius
    clamped = max(0.0, min(100.0, score_pct))
    dash_offset = circumference * (1.0 - clamped / 100.0)
    stroke_color = "#fb7185" if (has_detections and clamped >= 75) else ("#22d3ee" if has_detections else "#10b981")
    label = "Peak Conf." if has_detections else "Below Thr."
    headline = "Suspicious Region(s) Flagged" if has_detections else "No Region Flagged"
    subline = "Requires radiologist correlation" if has_detections else "No bounding boxes exceeded threshold"

    return (
        f'<div style="display:flex;align-items:center;gap:16px;">'
        f'<svg width="106" height="106" viewBox="0 0 106 106">'
        f'<circle cx="53" cy="53" r="{radius}" fill="none" stroke="rgba(148,163,184,0.18)" stroke-width="9"/>'
        f'<circle cx="53" cy="53" r="{radius}" fill="none" stroke="{stroke_color}" stroke-width="9" '
        f'stroke-linecap="round" stroke-dasharray="{circumference:.2f}" '
        f'stroke-dashoffset="{dash_offset:.2f}" transform="rotate(-90 53 53)"/>'
        f'<text x="53" y="51" text-anchor="middle" fill="#f8fafc" font-family="JetBrains Mono, monospace" font-size="17" font-weight="700">{clamped:.1f}%</text>'
        f'<text x="53" y="68" text-anchor="middle" fill="#94a3b8" font-family="Plus Jakarta Sans, sans-serif" font-size="10">{label}</text>'
        f'</svg>'
        f'<div>'
        f'<div style="font-size:0.78rem;color:#94a3b8;text-transform:uppercase;letter-spacing:0.06em;">Detection Confidence</div>'
        f'<div style="font-size:1.05rem;font-weight:700;color:#f8fafc;margin-top:2px;">{headline}</div>'
        f'<div style="font-size:0.82rem;color:#cbd5e1;margin-top:3px;">{subline}</div>'
        f'</div>'
        f'</div>'
    )


def render_hero_header(model_ready: bool, eval_data: dict[str, Any] | None) -> None:
    """Render top medical AI hero header with live model readiness and architecture tags."""
    status_cls = "status-pill" if model_ready else "status-pill warn"
    status_txt = (
        "FASTER R-CNN RESNET-50 FPN · ENGINE ONLINE"
        if model_ready
        else "MODEL CHECKPOINT NOT FOUND · SETUP REQUIRED"
    )
    map_tag = (
        f"Test mAP@0.50: {eval_data['mAP_50'] * 100:.1f}%"
        if eval_data
        else "Held-out Evaluation Pending"
    )

    logo_b64_html = ""
    logo_path = ASSETS_DIR / "logo.png"
    if logo_path.exists():
        b64 = base64.b64encode(logo_path.read_bytes()).decode("ascii")
        logo_b64_html = (
            f'<img src="data:image/png;base64,{b64}" alt="LungScan AI" '
            f'style="width:52px;height:52px;border-radius:14px;border:1px solid rgba(56,189,248,0.35);object-fit:cover;" />'
        )

    st.markdown(
        f"""
        <div class="hero-wrap">
          <div class="hero-orb-1"></div>
          <div class="hero-orb-2"></div>
          <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px;">
            <div>
              <div class="{status_cls}">
                <span class="pulse-dot"></span>
                <span>{status_txt}</span>
              </div>
              <div style="display:flex;align-items:center;gap:14px;">
                {logo_b64_html}
                <div>
                  <h1 class="hero-title">{PROJECT_INFO['app_name']}</h1>
                </div>
              </div>
              <p class="hero-subtitle">{PROJECT_INFO['subtitle']}</p>
            </div>
          </div>
          <div class="arch-pills">
            <span class="arch-pill">PyTorch · Torchvision</span>
            <span class="arch-pill">{PROJECT_INFO['model_architecture']}</span>
            <span class="arch-pill">LUNA16 Annotated CT Dataset</span>
            <span class="arch-pill">{map_tag}</span>
            <span class="arch-pill">Academic Project · PESCE Mandya</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer() -> None:
    st.markdown(
        f"""
        <div class="disclaimer-box">
          <strong>⚕️ Clinical & Academic Disclaimer:</strong> {MEDICAL_DISCLAIMER}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# PAGE 1: HOME DASHBOARD
# ---------------------------------------------------------------------------
def page_dashboard(
    model_ready: bool,
    model_meta: dict[str, Any],
    eval_data: dict[str, Any] | None,
    manifest: dict[str, Any] | None,
    history_mgr: HistoryManager,
) -> None:
    stats = history_mgr.get_summary_stats()

    # 4-Column KPI Strip (strictly actual recorded & evaluated values)
    st.markdown('<div class="section-heading">📊 Live Platform & Model Indicators</div>', unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)

    with k1:
        st.markdown(
            f"""
            <div class="kpi-card">
              <div class="kpi-label">Images Processed</div>
              <div class="kpi-value">{stats['total_scans']}</div>
              <div class="kpi-sub">Recorded in persistent history DB</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card">
              <div class="kpi-label">Total Detected Regions</div>
              <div class="kpi-value">{stats['total_regions']}</div>
              <div class="kpi-sub">Across {stats['scans_with_findings']} flagged scan(s)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        map_val = f"{eval_data['mAP_50'] * 100:.2f}%" if eval_data else "N/A"
        map_sub = (
            f"Held-out test ({eval_data['num_test_images']} scans, IoU ≥ {eval_data['iou_threshold_primary']:.2f})"
            if eval_data
            else "Run training/evaluation to compute"
        )
        st.markdown(
            f"""
            <div class="kpi-card">
              <div class="kpi-label">Test mAP @ IoU 0.50</div>
              <div class="kpi-value">{map_val}</div>
              <div class="kpi-sub">{map_sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        pr_val = (
            f"{eval_data['precision'] * 100:.1f}% / {eval_data['recall'] * 100:.1f}%"
            if eval_data
            else "N/A"
        )
        f1_sub = (
            f"F1-Score: {eval_data['f1_score'] * 100:.2f}% · Mean IoU: {eval_data['mean_iou'] * 100:.1f}%"
            if eval_data
            else "Awaiting trained checkpoint"
        )
        st.markdown(
            f"""
            <div class="kpi-card">
              <div class="kpi-label">Precision / Recall</div>
              <div class="kpi-value" style="font-size:1.45rem;">{pr_val}</div>
              <div class="kpi-sub">{f1_sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

    # Project Introduction, Objectives, Architecture & Dataset Cards
    left_col, right_col = st.columns([1.15, 1.0], gap="large")
    with left_col:
        st.markdown(
            f"""
            <div class="glass-card">
              <div class="section-heading" style="margin-top:0;">🫁 Project Overview & Objectives</div>
              <p style="color:#e2e8f0;font-size:0.95rem;line-height:1.6;">
                <strong>{PROJECT_INFO['project_title']}</strong> is an experimental deep learning object-detection
                platform built to assist researchers in localizing suspicious pulmonary nodules on 2D axial chest CT slices.
              </p>
              <p style="color:#94a3b8;font-size:0.88rem;margin-top:0.5rem;">
                <strong>Problem Statement:</strong> {PROJECT_INFO['problem_statement']}
              </p>
              <ul style="color:#cbd5e1;font-size:0.88rem;line-height:1.65;padding-left:1.2rem;margin-top:0.6rem;">
                <li>Preprocess axial lung CT scans (PNG, JPG/JPEG, and DICOM with HU lung windowing).</li>
                <li>Apply two-stage <strong>Faster R-CNN (ResNet-50 FPN)</strong> with nodule-adapted RPN anchors.</li>
                <li>Localize multiple suspicious lung regions per slice with bounding boxes & confidence scores.</li>
                <li>Evaluate rigorously on patient-grouped held-out LUNA16 scans using Precision, Recall, IoU & mAP.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        def _navigate_to(target_page: str) -> None:
            st.session_state["nav_page"] = target_page

        st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)
        c_btn1, c_btn2 = st.columns(2)
        with c_btn1:
            st.button(
                "🔬 Launch CT Scan Analysis",
                type="primary",
                width="stretch",
                on_click=_navigate_to,
                args=("CT Scan Analysis",),
            )
        with c_btn2:
            st.button(
                "📈 View Model Performance",
                type="secondary",
                width="stretch",
                on_click=_navigate_to,
                args=("Model Performance",),
            )

    with right_col:
        ds_total = manifest["total_images"] if manifest else "Not prepared"
        ds_series = manifest["unique_series_count"] if manifest else "N/A"
        ds_boxes = manifest["total_boxes"] if manifest else "N/A"
        splits_txt = (
            f"Train: {manifest['split_counts']['train']['images']} · "
            f"Val: {manifest['split_counts']['val']['images']} · "
            f"Test: {manifest['split_counts']['test']['images']}"
            if manifest
            else "Run training/prepare_data.py"
        )
        best_ep = model_meta.get("epoch", "N/A") if model_ready else "N/A"

        st.markdown(
            f"""
            <div class="glass-card">
              <div class="section-heading" style="margin-top:0;">🧠 Architecture & Dataset Summary</div>
              <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:0.8rem;">
                <div style="padding:10px;border-radius:12px;background:rgba(30,41,59,0.55);border:1px solid rgba(148,163,184,0.14);">
                  <div style="font-size:0.72rem;color:#94a3b8;text-transform:uppercase;">Backbone + Neck</div>
                  <div style="font-size:0.9rem;font-weight:700;color:#7dd3fc;">ResNet-50 + FPN</div>
                </div>
                <div style="padding:10px;border-radius:12px;background:rgba(30,41,59,0.55);border:1px solid rgba(148,163,184,0.14);">
                  <div style="font-size:0.72rem;color:#94a3b8;text-transform:uppercase;">RPN Anchors</div>
                  <div style="font-size:0.9rem;font-weight:700;color:#7dd3fc;">16–256 px (3 Ratios)</div>
                </div>
                <div style="padding:10px;border-radius:12px;background:rgba(30,41,59,0.55);border:1px solid rgba(148,163,184,0.14);">
                  <div style="font-size:0.72rem;color:#94a3b8;text-transform:uppercase;">LUNA16 Slices / Scans</div>
                  <div style="font-size:0.9rem;font-weight:700;color:#e2e8f0;">{ds_total} slices / {ds_series} CT series</div>
                </div>
                <div style="padding:10px;border-radius:12px;background:rgba(30,41,59,0.55);border:1px solid rgba(148,163,184,0.14);">
                  <div style="font-size:0.72rem;color:#94a3b8;text-transform:uppercase;">Annotated Nodules</div>
                  <div style="font-size:0.9rem;font-weight:700;color:#e2e8f0;">{ds_boxes} boxes (Best Ep {best_ep})</div>
                </div>
              </div>
              <div style="font-size:0.82rem;color:#cbd5e1;line-height:1.5;">
                <strong>Patient-Grouped Splits:</strong> {splits_txt}<br/>
                <strong>Source & License:</strong> {PROJECT_INFO['dataset_name']} ({PROJECT_INFO['dataset_license']})<br/>
                <strong>Student:</strong> {PROJECT_INFO['student_name']} ({PROJECT_INFO['usn']}) · {PROJECT_INFO['institution']}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# PAGE 2 & 3: CT SCAN ANALYSIS & DETECTION RESULTS
# ---------------------------------------------------------------------------
def _render_detection_results_panel(
    result: InferenceOutput,
    record: dict[str, Any],
    loaded_format: str,
) -> None:
    """Render Page 3 Detection Results inside the right-hand workspace column."""
    has_det = result.num_detections > 0
    verdict_cls = "verdict-shell detected" if has_det else "verdict-shell clear"
    badge_cls = "badge-pill badge-detected" if has_det else "badge-pill badge-clear"
    badge_text = (
        f"⚠️ {result.num_detections} SUSPICIOUS REGION(S) DETECTED"
        if has_det
        else "✓ NO REGION DETECTED ABOVE THRESHOLD"
    )

    gauge_html = _build_confidence_gauge_svg(result.highest_confidence * 100.0, has_det)
    verdict_html = (
        f'<div class="{verdict_cls}">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:0.75rem;">'
        f'<span class="mono" style="font-size:0.78rem;color:#94a3b8;">{record.get("scan_id", "")} · {record.get("analyzed_at", "")}</span>'
        f'<span class="{badge_cls}">{badge_text}</span>'
        f'</div>'
        f'{gauge_html}'
        f'</div>'
    )
    st.markdown(verdict_html, unsafe_allow_html=True)

    # Summary Metrics Row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Regions", str(result.num_detections))
    m2.metric(
        "Peak Conf.",
        f"{result.highest_confidence * 100:.1f}%" if has_det else "0.0%",
    )
    m3.metric("Threshold", f"{result.confidence_threshold * 100:.0f}%")
    m4.metric("Time", f"{result.processing_time_ms:.0f} ms")

    # Side-by-side Original vs AI Detection Output
    st.markdown('<div class="section-heading">🔬 Side-by-Side CT Comparison</div>', unsafe_allow_html=True)
    c_orig, c_ann = st.columns(2, gap="medium")
    with c_orig:
        st.image(result.original_png_bytes, caption=f"Original CT Scan ({loaded_format})", width="stretch")
    with c_ann:
        st.image(
            result.annotated_png_bytes,
            caption=f"AI Detection Output ({result.num_detections} box(es))",
            width="stretch",
        )

    # Individual Detections Table or Explicit Zero-Detection Message
    st.markdown('<div class="section-heading">📋 Region-Level Detection Table</div>', unsafe_allow_html=True)
    if has_det:
        import pandas as pd

        rows = []
        for d in result.detections:
            x1, y1, x2, y2 = d.bbox_xyxy
            rows.append(
                {
                    "Region #": f"#{d.region_id}",
                    "Finding": d.label,
                    "Confidence": f"{d.confidence * 100:.2f}%",
                    "BBox [x1, y1, x2, y2]": f"[{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}]",
                    "Width × Height (px)": f"{d.width_px:.0f} × {d.height_px:.0f}",
                    "Area (px²)": f"{d.area_px:.0f}",
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        st.info(
            f"No suspicious lung regions were detected above the selected confidence threshold "
            f"({result.confidence_threshold * 100:.0f}%). **Important:** A negative detection output "
            "does not prove the scan is cancer-free; adjust the confidence threshold or consult a radiologist."
        )

    # Download Controls (Annotated Image + PDF Report + JSON Report)
    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            "⬇ Annotated PNG",
            data=result.annotated_png_bytes,
            file_name=f"{record.get('scan_id', 'scan')}_annotated.png",
            mime="image/png",
            width="stretch",
        )
    with d2:
        pdf_path_str = record.get("report_path", "")
        if pdf_path_str and Path(pdf_path_str).exists():
            st.download_button(
                "📄 PDF Report",
                data=Path(pdf_path_str).read_bytes(),
                file_name=Path(pdf_path_str).name,
                mime="application/pdf",
                width="stretch",
            )
    with d3:
        st.download_button(
            "🧾 JSON Report",
            data=generate_json_report(record),
            file_name=f"{record.get('scan_id', 'scan')}_report.json",
            mime="application/json",
            width="stretch",
        )


def page_ct_scan_analysis(
    model_ready: bool,
    model_error: str,
    model: Any,
    device: Any,
    history_mgr: HistoryManager,
) -> None:
    if not model_ready:
        st.error(
            f"**Faster R-CNN Model Unavailable:** {model_error}\n\n"
            "Run `python -m training.prepare_data` followed by `python -m training.train` "
            "to generate `models/trained_model.pth` before running live CT analysis."
        )
        return

    # Quick held-out LUNA16 sample selector strip (inspired by reference Quick Presets)
    sample_files = sorted(SAMPLES_DIR.glob("*.png"))
    if sample_files:
        st.markdown('<div class="section-heading">⚡ Quick Held-Out LUNA16 Test Scan Presets</div>', unsafe_allow_html=True)
        btn_cols = st.columns(min(len(sample_files), 4) + 1)
        for i, sample_path in enumerate(sample_files[:4]):
            with btn_cols[i]:
                if st.button(f"🫁 Sample {i + 1}", key=f"sample_btn_{i}", width="stretch"):
                    st.session_state["active_input_source"] = ("sample", str(sample_path))
                    st.session_state["uploader_key_idx"] = st.session_state.get("uploader_key_idx", 0) + 1
                    st.session_state.pop("last_analysis", None)
                    st.rerun()
        with btn_cols[-1]:
            if st.button("🗑 Clear Scan", key="clear_scan_top", width="stretch"):
                st.session_state.pop("active_input_source", None)
                st.session_state.pop("last_analysis", None)
                st.session_state["uploader_key_idx"] = st.session_state.get("uploader_key_idx", 0) + 1
                st.rerun()

    left_col, right_col = st.columns([0.95, 1.35], gap="large")

    with left_col:
        st.markdown('<div class="section-heading" style="margin-top:0;">📤 CT Scan Input & Parameters</div>', unsafe_allow_html=True)
        uploader_key = f"ct_uploader_{st.session_state.get('uploader_key_idx', 0)}"
        uploaded = st.file_uploader(
            "Upload 2D Axial Chest CT Slice (PNG, JPG/JPEG, or DICOM .dcm)",
            type=["png", "jpg", "jpeg", "dcm", "dicom"],
            key=uploader_key,
            help="Expects a 2D axial cross-sectional lung CT slice (like LUNA16 Sample 1–4), not coronal/3D diagrams.",
        )
        if uploaded is not None:
            st.session_state["active_input_source"] = ("upload", uploaded.name, uploaded.getvalue())

        conf_threshold = st.slider(
            "Confidence Threshold",
            min_value=float(INFERENCE_CONFIG["min_confidence_threshold"]),
            max_value=float(INFERENCE_CONFIG["max_confidence_threshold"]),
            value=float(INFERENCE_CONFIG["default_confidence_threshold"]),
            step=0.05,
            help="Detections below this probability are filtered out before display.",
        )
        nms_iou = st.slider(
            "NMS Overlap Threshold (IoU)",
            min_value=0.10,
            max_value=0.75,
            value=float(INFERENCE_CONFIG["nms_iou_threshold"]),
            step=0.05,
            help="Suppresses duplicate overlapping boxes around the same nodule.",
        )

        # Load and preview currently selected scan
        active_src = st.session_state.get("active_input_source")
        loaded_ct = None
        active_filename = ""
        load_err = ""

        if active_src is not None:
            try:
                if active_src[0] == "upload":
                    active_filename = active_src[1]
                    loaded_ct = load_ct_image_from_bytes(active_src[2], filename=active_filename)
                elif active_src[0] == "sample":
                    sample_p = Path(active_src[1])
                    active_filename = sample_p.name
                    loaded_ct = load_ct_image_from_path(sample_p)
            except ImageLoadError as exc:
                load_err = str(exc)

        if load_err:
            st.error(load_err)
        elif loaded_ct is not None:
            st.image(
                loaded_ct.rgb_uint8,
                caption=f"Preview: {active_filename} · {loaded_ct.original_size[0]}×{loaded_ct.original_size[1]} ({loaded_ct.source_format})",
                width="stretch",
            )
            if "note" in loaded_ct.metadata:
                st.caption(loaded_ct.metadata["note"])

        b1, b2 = st.columns([1.6, 1.0])
        with b1:
            analyze_clicked = st.button(
                "⚡ ANALYZE SCAN",
                type="primary",
                disabled=(loaded_ct is None),
                width="stretch",
            )
        with b2:
            if st.button("🗑 Remove", type="secondary", width="stretch"):
                st.session_state.pop("active_input_source", None)
                st.session_state.pop("last_analysis", None)
                st.session_state["uploader_key_idx"] = st.session_state.get("uploader_key_idx", 0) + 1
                st.rerun()

    with right_col:
        if analyze_clicked and loaded_ct is not None:
            with st.status("Running Faster R-CNN CT Analysis...", expanded=True) as status_box:
                st.write("1/4 · Validating & preprocessing CT slice...")
                st.write(f"2/4 · Running Faster R-CNN (ResNet-50 FPN) on `{str(device).upper()}`...")
                inference_out = run_ct_inference(
                    model=model,
                    loaded_image=loaded_ct,
                    device=device,
                    confidence_threshold=conf_threshold,
                    nms_iou_threshold=nms_iou,
                )
                st.write("3/4 · Applying NMS & rendering bounding-box overlay...")
                record = history_mgr.save_record(
                    filename=active_filename,
                    source_format=loaded_ct.source_format,
                    inference_output=inference_out,
                )
                st.write("4/4 · Generating downloadable PDF & JSON reports...")
                pdf_path = generate_pdf_report(record)
                history_mgr.update_report_path(record["scan_id"], pdf_path)
                record["report_path"] = str(pdf_path)

                st.session_state["last_analysis"] = {
                    "output": inference_out,
                    "record": record,
                    "format": loaded_ct.source_format,
                    "filename": active_filename,
                    "threshold": conf_threshold,
                    "nms_iou": nms_iou,
                }
                status_box.update(
                    label=f"Analysis complete — {inference_out.num_detections} region(s) flagged ({inference_out.processing_time_ms:.0f} ms)",
                    state="complete",
                    expanded=False,
                )

        last = st.session_state.get("last_analysis")
        if last is not None:
            # Warn if user changed threshold/file after previous run
            if (
                loaded_ct is not None
                and (
                    last["filename"] != active_filename
                    or abs(last["threshold"] - conf_threshold) > 1e-4
                    or abs(last["nms_iou"] - nms_iou) > 1e-4
                )
            ):
                st.warning(
                    "⚠️ Scan or threshold parameters changed since the last analysis. "
                    "Click **ANALYZE SCAN** to refresh detections."
                )
            _render_detection_results_panel(last["output"], last["record"], last["format"])
        else:
            st.markdown(
                """
                <div class="waiting-shell">
                  <div class="radar-core">🫁</div>
                  <h3 style="color:#f8fafc;margin-bottom:0.4rem;">Ready to Analyze CT Scan</h3>
                  <p style="color:#94a3b8;font-size:0.92rem;max-width:460px;margin:0 auto;">
                    Upload an axial lung CT slice (PNG, JPG, or DICOM) or choose a held-out LUNA16
                    sample scan on the left, adjust the confidence threshold, and click
                    <strong>ANALYZE CT SCAN</strong>.
                  </p>
                  <div class="step-chips">
                    <span class="step-chip">1. CT Window & Resize</span>
                    <span class="step-chip">2. ResNet-50 FPN</span>
                    <span class="step-chip">3. RPN + RoI Align</span>
                    <span class="step-chip">4. NMS Filtering</span>
                    <span class="step-chip">5. BBox & PDF Report</span>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# PAGE 4: MODEL PERFORMANCE
# ---------------------------------------------------------------------------
def page_model_performance(
    eval_data: dict[str, Any] | None,
    train_data: dict[str, Any] | None,
) -> None:
    if not eval_data or not train_data:
        st.warning(
            "No actual evaluation or training artifacts found yet. "
            "Run `python -m training.train` to generate genuine metrics from the held-out test split."
        )
        return

    history = train_data.get("history", [])
    final_train_loss = history[-1]["train_loss"] if history else 0.0
    final_val_loss = history[-1]["val_loss"] if history else 0.0
    best_val_loss = train_data.get("best_val_loss", final_val_loss)

    st.markdown(
        f'<div class="section-heading">📈 Held-Out Test Set Evaluation (IoU ≥ {eval_data["iou_threshold_primary"]:.2f}, Confidence ≥ {eval_data["score_threshold"]:.2f})</div>',
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Precision", f"{eval_data['precision'] * 100:.2f}%")
    k2.metric("Recall", f"{eval_data['recall'] * 100:.2f}%")
    k3.metric("F1-Score", f"{eval_data['f1_score'] * 100:.2f}%")
    k4.metric("mAP @ 0.50", f"{eval_data['mAP_50'] * 100:.2f}%")
    k5.metric("Mean IoU", f"{eval_data['mean_iou'] * 100:.2f}%")
    k6.metric("Best Val Loss", f"{best_val_loss:.4f}")

    st.caption(
        f"Evaluated on {eval_data['num_test_images']} unseen LUNA16 CT scans "
        f"({eval_data['confusion_counts']['total_ground_truth_nodules']} ground-truth nodules) · "
        f"mAP@[0.50:0.95]: {eval_data['mAP_50_95'] * 100:.2f}% · mAP@0.25: {eval_data['mAP_25'] * 100:.2f}% · "
        f"Final Train Loss: {final_train_loss:.4f} · Trained on {train_data.get('device_trained', 'GPU').upper()} "
        f"for {train_data.get('epochs_completed', 0)} epochs (Best Epoch: {train_data.get('best_epoch', '-')})."
    )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.plotly_chart(plot_loss_curves(history), width="stretch")
    with c2:
        st.plotly_chart(plot_validation_metrics_curves(history), width="stretch")

    c3, c4 = st.columns(2, gap="medium")
    with c3:
        st.plotly_chart(plot_precision_recall_curve(eval_data), width="stretch")
    with c4:
        st.plotly_chart(plot_map_iou_sweep(eval_data), width="stretch")

    c5, c6 = st.columns([1.0, 1.2], gap="medium")
    with c5:
        st.plotly_chart(
            plot_detection_confusion_matrix(eval_data["confusion_counts"]),
            width="stretch",
        )
        st.caption(
            "Object-detection matrix at IoU ≥ 0.50: True Positives = matched nodules, "
            "False Positives = unmatched predictions, False Negatives = missed nodules."
        )
    with c6:
        splits = train_data.get("split_counts", {})
        config_html = (
            '<div class="glass-card">'
            '<div class="section-heading" style="margin-top:0;">⚙️ Reproducible Training Configuration</div>'
            '<ul style="color:#cbd5e1;font-size:0.88rem;line-height:1.75;padding-left:1.2rem;margin:0;">'
            f'<li><strong>Architecture:</strong> {train_data.get("architecture")}</li>'
            f'<li><strong>Dataset:</strong> {train_data.get("dataset_name")}</li>'
            f'<li><strong>Random Seed:</strong> <span class="mono">{train_data.get("seed")}</span> · '
            f'<strong>Batch Size:</strong> <span class="mono">{train_data.get("batch_size")}</span> · '
            f'<strong>LR:</strong> <span class="mono">{train_data.get("initial_learning_rate")}</span></li>'
            f'<li><strong>Training Split:</strong> {splits.get("train", {}).get("images", "-")} slices ({splits.get("train", {}).get("series", "-")} CT series)</li>'
            f'<li><strong>Validation Split:</strong> {splits.get("val", {}).get("images", "-")} slices ({splits.get("val", {}).get("series", "-")} CT series)</li>'
            f'<li><strong>Held-Out Test Split:</strong> {splits.get("test", {}).get("images", "-")} slices ({splits.get("test", {}).get("series", "-")} CT series)</li>'
            f'<li><strong>Total Training Duration:</strong> {train_data.get("total_training_time_sec", 0):.1f}s</li>'
            '</ul>'
            '</div>'
        )
        st.markdown(config_html, unsafe_allow_html=True)

    # Actual Held-Out Test Detection Visuals
    examples = eval_data.get("test_examples", [])
    if examples:
        st.markdown(
            '<div class="section-heading">🧪 Held-Out Test Detection Examples (Green = Ground Truth · Blue = Faster R-CNN)</div>',
            unsafe_allow_html=True,
        )
        cols = st.columns(3, gap="medium")
        for idx, ex in enumerate(examples[:6]):
            ex_path = Path(ex["path"])
            if not ex_path.exists():
                continue
            with cols[idx % 3]:
                st.image(
                    str(ex_path),
                    caption=(
                        f"Slice #{ex['source_id']} · GT: {ex['gt_count']} · "
                        f"Pred: {ex['pred_count']} (Top: {ex['top_score'] * 100:.1f}%)"
                    ),
                    width="stretch",
                )


# ---------------------------------------------------------------------------
# PAGE 5: DETECTION HISTORY
# ---------------------------------------------------------------------------
def page_detection_history(history_mgr: HistoryManager) -> None:
    import pandas as pd

    records = history_mgr.list_records(limit=100)
    st.markdown('<div class="section-heading">🗂️ Persistent CT Detection History</div>', unsafe_allow_html=True)

    if not records:
        st.info(
            "No scans have been analyzed yet. Run an analysis in **CT Scan Analysis** to record results here."
        )
        return

    table_rows = [
        {
            "Scan ID": r["scan_id"],
            "Filename": r["filename"],
            "Analyzed At": r["analyzed_at"],
            "Detected Regions": r["num_detections"],
            "Highest Confidence": (
                f"{r['highest_confidence'] * 100:.2f}%" if r["num_detections"] > 0 else "—"
            ),
            "Threshold": f"{r['confidence_threshold'] * 100:.0f}%",
            "Status": r["status"],
        }
        for r in records
    ]
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
    scan_options = [f"{r['scan_id']} — {r['filename']} ({r['analyzed_at']})" for r in records]
    selected_label = st.selectbox("Inspect Saved Scan & Download Reports", options=scan_options)
    selected_idx = scan_options.index(selected_label)
    rec = records[selected_idx]

    c1, c2, c3 = st.columns([1.0, 1.0, 1.0], gap="medium")
    orig_p = Path(rec.get("original_image_path", ""))
    ann_p = Path(rec.get("annotated_image_path", ""))

    with c1:
        if orig_p.exists():
            st.image(str(orig_p), caption="Original CT Scan", width="stretch")
    with c2:
        if ann_p.exists():
            st.image(str(ann_p), caption="Annotated AI Output", width="stretch")
    with c3:
        st.markdown(
            f"""
            <div class="glass-card">
              <div class="section-heading" style="margin-top:0;">Report Details</div>
              <p style="font-size:0.88rem;color:#cbd5e1;line-height:1.6;">
                <strong>Scan ID:</strong> <span class="mono">{rec['scan_id']}</span><br/>
                <strong>File:</strong> {rec['filename']}<br/>
                <strong>Format:</strong> {rec['source_format']} ({rec['image_width']}×{rec['image_height']})<br/>
                <strong>Regions Found:</strong> {rec['num_detections']}<br/>
                <strong>Peak Confidence:</strong> {rec['highest_confidence'] * 100:.2f}%<br/>
                <strong>Time:</strong> {rec['processing_time_ms']:.1f} ms ({rec['device_used'].upper()})
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
        if ann_p.exists():
            st.download_button(
                "⬇ Annotated PNG",
                data=ann_p.read_bytes(),
                file_name=f"{rec['scan_id']}_annotated.png",
                mime="image/png",
                width="stretch",
            )
        pdf_p = Path(rec.get("report_path", ""))
        if not pdf_p.exists():
            pdf_p = generate_pdf_report(rec)
            history_mgr.update_report_path(rec["scan_id"], pdf_p)
        st.download_button(
            "📄 Download PDF Report",
            data=pdf_p.read_bytes(),
            file_name=pdf_p.name,
            mime="application/pdf",
            width="stretch",
        )
        st.download_button(
            "🧾 Download JSON Report",
            data=generate_json_report(rec),
            file_name=f"{rec['scan_id']}_report.json",
            mime="application/json",
            width="stretch",
        )
        if st.button("🗑 Delete Entry", key=f"del_{rec['scan_id']}", width="stretch"):
            history_mgr.delete_record(rec["scan_id"])
            st.rerun()


# ---------------------------------------------------------------------------
# PAGE 6: ABOUT PROJECT
# ---------------------------------------------------------------------------
def page_about_project() -> None:
    c1, c2 = st.columns([1.0, 1.2], gap="large")
    with c1:
        st.markdown(
            f"""
            <div class="glass-card">
              <div class="section-heading" style="margin-top:0;">🎓 Academic Project Attribution</div>
              <p style="font-size:1.05rem;font-weight:700;color:#f8fafc;margin-bottom:0.6rem;">
                {PROJECT_INFO['project_title']}
              </p>
              <table style="width:100%;font-size:0.9rem;color:#cbd5e1;border-collapse:collapse;">
                <tr><td style="padding:6px 0;color:#94a3b8;">Student Name</td><td style="font-weight:600;">{PROJECT_INFO['student_name']}</td></tr>
                <tr><td style="padding:6px 0;color:#94a3b8;">USN</td><td class="mono" style="font-weight:600;color:#7dd3fc;">{PROJECT_INFO['usn']}</td></tr>
                <tr><td style="padding:6px 0;color:#94a3b8;">Department</td><td>{PROJECT_INFO['department']}</td></tr>
                <tr><td style="padding:6px 0;color:#94a3b8;">Institution</td><td>{PROJECT_INFO['institution']}</td></tr>
                <tr><td style="padding:6px 0;color:#94a3b8;">Academic Year</td><td>{PROJECT_INFO['academic_year']}</td></tr>
                <tr><td style="padding:6px 0;color:#94a3b8;">Dataset</td><td>{PROJECT_INFO['dataset_name']}</td></tr>
              </table>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class="glass-card">
              <div class="section-heading" style="margin-top:0;">🛠️ Technology Stack</div>
              <ul style="color:#cbd5e1;font-size:0.88rem;line-height:1.7;padding-left:1.2rem;">
                <li><strong>Deep Learning:</strong> PyTorch, Torchvision, Faster R-CNN (ResNet-50 + FPN)</li>
                <li><strong>Medical & Image Processing:</strong> OpenCV, Pillow, NumPy, pydicom, SimpleITK</li>
                <li><strong>Evaluation & Analytics:</strong> Scikit-learn, Pandas, Plotly, Matplotlib</li>
                <li><strong>Web Platform & Persistence:</strong> Streamlit, Custom Glassmorphic CSS, SQLite, FPDF2</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            """
            <div class="glass-card">
              <div class="section-heading" style="margin-top:0;">🔬 Methodology & Architecture</div>
              <h4 style="color:#7dd3fc;margin-bottom:0.25rem;">Why Chest CT Scans?</h4>
              <p style="color:#cbd5e1;font-size:0.89rem;line-height:1.6;">
                Low-dose Computed Tomography (CT) captures thin cross-sectional axial slices of the thoracic cavity
                using Hounsfield Unit (HU) attenuation, allowing visualization of small pulmonary nodules (≥ 3 mm)
                that may be obscured in standard 2D chest X-rays.
              </p>
              <h4 style="color:#7dd3fc;margin-top:0.9rem;margin-bottom:0.25rem;">How Faster R-CNN Works</h4>
              <p style="color:#cbd5e1;font-size:0.89rem;line-height:1.6;">
                Faster R-CNN is a two-stage object detector:
                (1) A <strong>ResNet-50 Feature Pyramid Network (FPN)</strong> extracts multi-scale spatial feature maps;
                (2) The <strong>Region Proposal Network (RPN)</strong> slides nodule-adapted anchors (16–256 px) to propose candidate ROIs;
                (3) <strong>RoIAlign</strong> pools fixed-size features per proposal; and
                (4) Dual <strong>Classification & Bounding-Box Regression heads</strong> refine each suspicious region's coordinates and confidence score, followed by Non-Maximum Suppression (NMS).
              </p>
              <h4 style="color:#fcd34d;margin-top:0.9rem;margin-bottom:0.25rem;">Key Project Limitations</h4>
              <ul style="color:#cbd5e1;font-size:0.87rem;line-height:1.6;padding-left:1.2rem;">
                <li>Operates on <strong>2D axial CT slices</strong> independently rather than full 3D volumetric temporal context.</li>
                <li>Trained on LUNA16 nodule annotations; detects suspicious nodule-like regions, <strong>not</strong> histopathologic malignancy or cancer staging.</li>
                <li>Performance depends on CT windowing quality, slice resolution, and scan protocol similarity to LUNA16.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Application Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    inject_custom_css()

    history_mgr = get_history_manager()
    eval_data = load_json_if_exists(EVALUATION_RESULTS_PATH)
    train_data = load_json_if_exists(TRAINING_HISTORY_PATH)
    manifest = load_json_if_exists(PROCESSED_DATA_DIR / "annotations.json")

    model_ready = False
    model_error = ""
    model = None
    model_meta: dict[str, Any] = {}
    device = None
    try:
        model, model_meta, device = get_cached_model()
        model_ready = True
    except ModelLoadError as exc:
        model_error = str(exc)
    except Exception as exc:
        model_error = f"Unexpected error initializing model: {exc}"

    render_hero_header(model_ready=model_ready, eval_data=eval_data)

    pages = [
        "Dashboard",
        "CT Scan Analysis",
        "Detection History",
        "Model Performance",
        "About Project",
    ]
    if "nav_page" not in st.session_state or st.session_state["nav_page"] not in pages:
        st.session_state["nav_page"] = "Dashboard"

    selected_page = st.radio(
        "Navigation",
        options=pages,
        key="nav_page",
        horizontal=True,
        label_visibility="collapsed",
    )

    if selected_page == "Dashboard":
        page_dashboard(model_ready, model_meta, eval_data, manifest, history_mgr)
    elif selected_page == "CT Scan Analysis":
        page_ct_scan_analysis(model_ready, model_error, model, device, history_mgr)
    elif selected_page == "Detection History":
        page_detection_history(history_mgr)
    elif selected_page == "Model Performance":
        page_model_performance(eval_data, train_data)
    elif selected_page == "About Project":
        page_about_project()

    render_disclaimer()


if __name__ == "__main__":
    main()
