# LungScan AI — Lung Cancer Detection Using Faster R-CNN

**Intelligent Lung Nodule Detection System Powered by Faster R-CNN (ResNet-50 FPN)**

> **Academic Project Information**
> - **Project Title:** Lung Cancer Detection Using Faster R-CNN
> - **Student Name:** Bhuvana K R
> - **USN:** 4PS24CI006
> - **Department:** Computer Science and Engineering (AI&ML)
> - **Institution:** PES College of Engineering, Mandya
> - **Academic Year:** 2026–2027

---

## Overview

**LungScan AI** is an end-to-end medical imaging research platform built with **PyTorch**, **Torchvision**, and **Streamlit** to localize suspicious pulmonary nodules in 2D axial chest CT scan slices using a genuine two-stage **Faster R-CNN (ResNet-50 + Feature Pyramid Network)** object detector.

### Key Capabilities
- **End-to-End LUNA16 Training Pipeline:** Downloads CC-BY-4.0 LUNA16 axial CT slices and radiologist segmentation masks (`H-Huang/LUNA16_segmentation_data`), converts nodule masks into tight `[x1, y1, x2, y2]` bounding boxes, splits data strictly by patient CT `series_uid` (zero slice leakage across Train / Val / Test), and trains Faster R-CNN with mixed precision.
- **Medical CT Image Handling:** Supports **PNG**, **JPG/JPEG**, and **DICOM (`.dcm`)** uploads with Hounsfield Unit (HU) lung windowing (`WL = -600`, `WW = 1500`).
- **Interactive Detection Studio:** Configurable confidence threshold and Non-Maximum Suppression (NMS) IoU slider, side-by-side Original vs. Annotated CT comparison, circular confidence gauge, and region-level bounding-box table.
- **Held-Out Test Evaluation Dashboard:** Genuine Precision, Recall, F1-Score, IoU, `mAP@0.50`, `mAP@[0.50:0.95]`, training/validation loss curves, Precision-Recall curve, confusion matrix, and real test-slice prediction overlays.
- **Persistent History & Reports:** SQLite-backed detection history (`outputs/detection_history.db`) with downloadable **Annotated PNG**, **PDF Reports** (with embedded side-by-side scans), and **JSON Reports**.

---

## Held-Out Test Evaluation Results (LUNA16)

Evaluated on **76 unseen LUNA16 axial CT slices** from **50 unseen CT series** (patient-grouped split, IoU ≥ 0.50, Confidence ≥ 0.50, NMS IoU = 0.35):

| Metric | Value |
| --- | --- |
| **mAP @ IoU 0.50** | **91.56%** |
| **mAP @ [0.50 : 0.95]** | **69.81%** |
| **mAP @ IoU 0.25** | **92.77%** |
| **Precision** | **83.95%** |
| **Recall** | **89.47%** |
| **F1-Score** | **86.62%** |
| **Mean Matched IoU** | **88.03%** |
| **Detection Counts (TP / FP / FN)** | **68 / 13 / 8** (out of 76 nodules) |

---

## Project Structure

```text
DL_LCD/
├── .streamlit/
│   └── config.toml              # Dark-navy Streamlit theme & upload settings
├── app.py                       # LungScan AI Streamlit multi-page studio
├── config.py                    # Central paths, hyperparameters, metadata, disclaimer
├── requirements.txt             # Python dependencies
├── packages.txt                 # System packages (libgl1, libglib2.0-0) for cloud Linux
├── README.md
├── assets/
│   └── logo.png                 # Application emblem
├── models/
│   ├── faster_rcnn.py           # ResNet-50 FPN Faster R-CNN builder & checkpoint loader
│   ├── inference.py             # Preprocessing, inference, NMS, and box rescaling
│   └── trained_model.pth        # Saved trained Faster R-CNN weights (or remote URL)
├── training/
│   ├── prepare_data.py          # Dataset download, mask-to-bbox conversion, series split
│   ├── preprocess.py            # CT windowing & LUNA16 .mhd/coordinate utilities
│   ├── dataset.py               # PyTorch Dataset & geometry-consistent augmentations
│   ├── train.py                 # Reproducible training & best-checkpoint selection
│   └── evaluate.py              # Held-out test mAP, Precision, Recall, F1, IoU evaluation
├── utils/
│   ├── image_processing.py      # PNG/JPEG/DICOM loader, HU windowing, mask-to-bbox
│   ├── visualization.py         # Bounding-box drawing & Plotly performance charts
│   ├── history_manager.py       # Persistent SQLite detection history manager
│   └── report_generator.py      # PDF & JSON analysis report generator
├── artifacts/                   # Saved training_history.json, evaluation_results.json, visuals
├── data/
│   └── samples/                 # Exported held-out LUNA16 test CT slices for demo
├── outputs/                     # Persistent SQLite DB & saved original/annotated images
├── reports/                     # Generated PDF reports
└── tests/
    └── test_pipeline.py         # Automated verification test suite
```

---

## Local Setup & Running

### 1. Create and Activate Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(For NVIDIA GPU acceleration, install `torch` and `torchvision` from the appropriate PyTorch CUDA wheel index.)*

### 2. Prepare Dataset & Train Faster R-CNN
```powershell
# Step 1: Download LUNA16 slices, convert masks to bounding boxes, split by series_uid
python -m training.prepare_data

# Step 2: Train Faster R-CNN (ResNet-50 FPN) and evaluate on held-out test set
python -m training.train
```
This saves:
- `models/trained_model.pth` (best validation checkpoint)
- `artifacts/training_history.json`
- `artifacts/evaluation_results.json`
- `artifacts/test_predictions/test_example_*.png`

### 3. Launch the Web Application
```powershell
streamlit run app.py
```

### 4. Run Automated Tests
```powershell
pytest -v
```

---

## Deployment Guide (Streamlit Community Cloud / Hugging Face Spaces)

### Model Checkpoint Management
Because Faster R-CNN (ResNet-50 FPN) weights are ~160 MB (exceeding GitHub's 100 MB standard file limit), use one of these deployment-ready options:
1. **Hugging Face Model Hub (Recommended):** Upload `models/trained_model.pth` to a Hugging Face model repository and set environment variables / Streamlit Secrets:
   ```toml
   LUNGSCAN_HF_REPO = "your-username/lungscan-faster-rcnn"
   LUNGSCAN_HF_FILENAME = "trained_model.pth"
   ```
2. **Direct URL / GitHub Release Asset:** Upload `trained_model.pth` to a GitHub Release or cloud bucket and set:
   ```toml
   LUNGSCAN_MODEL_URL = "https://github.com/your-username/your-repo/releases/download/v1.0/trained_model.pth"
   ```
   `models/faster_rcnn.py` automatically downloads and caches the checkpoint on startup when `models/trained_model.pth` is not present locally.
3. **Git LFS / Hugging Face Spaces:** Hugging Face Spaces supports Git LFS natively if pushing `models/trained_model.pth` directly.

### Deploying to Streamlit Community Cloud
1. Push this repository to GitHub (ensure `artifacts/` and `data/samples/` are committed so Model Performance charts and quick demo scans work immediately).
2. Go to [share.streamlit.io](https://share.streamlit.io/), select your repository, branch, and main file `app.py`.
3. Add `LUNGSCAN_HF_REPO` (or `LUNGSCAN_MODEL_URL`) under **App Settings → Secrets**.
4. Deploy. CPU inference runs cleanly out of the box via `map_location=cpu`.

### Hosting & Resource Limitations (Honest Disclosure)
- **Sleep / Cold Starts:** Free tiers on Streamlit Community Cloud (~1 GB RAM) and Hugging Face Spaces CPU Basic sleep after periods of inactivity and require ~15–45 seconds to wake up and load PyTorch weights.
- **Memory Constraints:** On 1 GB RAM free tiers, occasional out-of-memory restarts can occur if multiple large CT volumes are uploaded concurrently; Hugging Face Spaces Free CPU Basic (16 GB RAM, 2 vCPU) provides much more headroom for PyTorch Faster R-CNN inference.
- **Uptime:** Free community hosting does not provide a 24/7 SLA.

---

## Medical Disclaimer

> This application is developed for academic and research purposes only. It identifies suspicious regions in lung CT images using an experimental deep learning model. It is not a clinically validated diagnostic system and must not be used to diagnose, rule out, or make treatment decisions about lung cancer. All findings require evaluation by qualified medical professionals.
